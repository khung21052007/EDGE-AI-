/* xem README */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "logic.h"

#define H 15
#define W 20
#define C (5 + NUM_CLASSES)

static void put(float *g, int y, int x, int cls, float obj)
{
    float *v = g + (y * W + x) * C;
    v[0] = obj; v[1] = v[2] = 0; v[3] = v[4] = 0;    /* offset 0.5, w=h=0.5 */
    v[5 + cls] = 10;
}

int main(void)
{
    static float g[H * W * C];
    for (int i = 0; i < H * W; i++) g[i * C] = -10;   /* obj ~ 0 */
    put(g, 7, 2, 1, 5);          /* cup ben trai */
    put(g, 7, 3, 1, 4);          /* cup chong len cai tren -> NMS bo */
    put(g, 7, 17, 1, 5);         /* cup ben phai */
    put(g, 2, 10, 3, 5);         /* book giua */
    det_t d[64];
    int n = decode_grid(g, H, W, 0.3f, 0.5f, d, 64);
    assert(n == 3);
    assert(d[0].score >= d[1].score && d[1].score >= d[2].score);

    const char *vocab[] = {"bao", "co", "coc", "nhieu"};
    char q[] = "Co bao nhieu COC xyz?";   /* web da bo dau truoc khi gui */
    normalize_text(q);
    int32_t ids[SEQ_LEN];
    tokenize(q, vocab, 4, ids);
    assert(ids[0] == 3 && ids[1] == 2 && ids[2] == 5 && ids[3] == 4 && ids[4] == 1 && ids[5] == 0);

    char a[256];
#define HOI(intent, q, nbox, want) do { char s_[] = q; make_answer(intent, s_, d, nbox, a, sizeof a); \
        printf("%-28s -> %s\n", s_, a); assert(!strcmp(a, want)); } while (0)
    HOI(0, "co bao nhieu coc", n, "2");
    HOI(0, "co bao nhieu chai", n, "0");
    HOI(1, "co dien thoai khong", n, "Khong");
    HOI(1, "co cuon sach khong", n, "Co");
    HOI(2, "trong anh co gi", n, "2 cup, 1 book");
    HOI(2, "trong anh co gi", 0, "Khong co");
    HOI(3, "sach nam o dau", n, "o giua");
    HOI(3, "chuot o dau", n, "Khong co");
    HOI(4, "hom nay troi co mua khong", n, "OOS");
    /* tu khoa lop: "o to do choi" theo ten trong the le */
    put(g, 12, 2, 6, 5);
    n = decode_grid(g, H, W, 0.3f, 0.5f, d, 64);
    HOI(0, "co bao nhieu o to do choi", n, "1");
    HOI(3, "o to o dau", n, "ben trai");
    puts("OK");
    return 0;
}
