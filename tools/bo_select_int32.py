"""Bo cum LESS + ADD + SELECT_V2 (int32) khoi model TextCNN de chay duoc tren TFLite Micro.

Vi sao: kernel SELECT_V2 cua TFLM chi ho tro float32/int8/int16, nen Invoke() bao loi voi int32.
Cum nay do Keras Embedding sinh ra:  ids2 = where(ids < 0, ids + SO_TU, ids).
Ma cau hoi (tokenize_v9b) khong bao gio am, nen ids2 == ids -> noi thang GATHER vao ids; ket qua khong doi.

Dung:  python tools/bo_select_int32.py <vao.tflite> <ra.tflite>
"""
import struct
import sys

LESS, ADD, GATHER, SELECT_V2, INT32 = 58, 0, 36, 123, 2


def u(b, o, f):
    return struct.unpack_from(f, b, o)[0]


def field(b, t, i):
    vt = t - u(b, t, '<i')
    if 4 + 2 * i >= u(b, vt, '<H'):
        return 0
    o = u(b, vt + 4 + 2 * i, '<H')
    return t + o if o else 0


def ref(b, o):
    return o + u(b, o, '<I')


def vec(b, o):
    v = ref(b, o)
    return [v + 4 + 4 * k for k in range(u(b, v, '<I'))]


def patch(data):
    b = bytearray(data)
    assert b[4:8] == b'TFL3'
    model = ref(b, 0)
    codes = []
    for e in vec(b, field(b, model, 1)):
        t = ref(b, e)
        old, new = field(b, t, 0), field(b, t, 3)
        codes.append(max(u(b, old, '<b') if old else 0, u(b, new, '<i') if new else 0))
    graphs = vec(b, field(b, model, 2))
    assert len(graphs) == 1
    sg = ref(b, graphs[0])
    tensors = vec(b, field(b, sg, 0))
    buffers = vec(b, field(b, model, 4))
    ops_field = field(b, sg, 3)
    ops = [ref(b, e) for e in vec(b, ops_field)]

    def code(op):
        o = field(b, op, 0)
        return codes[u(b, o, '<I') if o else 0]

    def io(op, k):                      # vi tri cac phan tu trong vector inputs (k=1) / outputs (k=2)
        return vec(b, field(b, op, k))

    def vals(op, k):
        return [u(b, p, '<i') for p in io(op, k)]

    def ttype(i):
        f = field(b, ref(b, tensors[i]), 1)
        return u(b, f, '<b') if f else 0

    def const_values(i):
        f = field(b, ref(b, tensors[i]), 2)
        buf = ref(b, buffers[u(b, f, '<I')])
        d = field(b, buf, 0)
        assert d, 'can tensor hang so'
        v = ref(b, d)
        raw = bytes(b[v + 4:v + 4 + u(b, v, '<I')])
        return list(struct.unpack(f'<{len(raw) // 4}i', raw))

    producer = {t: op for op in ops for t in vals(op, 2)}
    users = {}
    for op in ops:
        for t in vals(op, 1):
            users.setdefault(t, []).append(op)
    outputs = [u(b, p, '<i') for p in vec(b, field(b, sg, 2))]

    drop, rewire = set(), {}
    for sel in ops:
        if code(sel) != SELECT_V2:
            continue
        cond, added, x = vals(sel, 1)
        out = vals(sel, 2)[0]
        if ttype(out) != INT32:
            continue
        less, add = producer[cond], producer[added]
        assert code(less) == LESS and vals(less, 1)[0] == x and const_values(vals(less, 1)[1]) == [0]
        assert code(add) == ADD and vals(add, 1)[0] == x and const_values(vals(add, 1)[1])[0] > 0
        assert len(users[cond]) == 1 and len(users[added]) == 1 and out not in outputs
        assert all(code(g) == GATHER for g in users[out])
        rewire[out] = x
        drop |= {less, add, sel}
    assert drop, 'khong thay SELECT_V2 int32 nao (model da duoc sua?)'

    for op in ops:
        if op in drop:
            continue
        for p in io(op, 1):
            t = u(b, p, '<i')
            if t in rewire:
                struct.pack_into('<i', b, p, rewire[t])
    keep = [op for op in ops if op not in drop]
    start = ref(b, ops_field)
    struct.pack_into('<I', b, start, len(keep))
    for k, op in enumerate(keep):
        pos = start + 4 + 4 * k
        assert op > pos
        struct.pack_into('<I', b, pos, op - pos)
    return bytes(b), len(ops), len(keep)


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    out, before, after = patch(open(src, 'rb').read())
    open(dst, 'wb').write(out)
    print(f'{src} -> {dst}: {before} op -> {after} op, {len(out)} byte')
