"""Chuyen .tflite -> .cc/.h (mang C) cho TFLite Micro.

Dung: python tools/tflite_to_cc.py <file.tflite> <ten_mang> <thu_muc_ra>
  vd: python tools/tflite_to_cc.py ../detector_J_int8.tflite det_model main/models
      python tools/tflite_to_cc.py ../intent_int8_v5.tflite textcnn_model main/models
"""
import os
import sys

src, name, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
data = open(src, "rb").read()
with open(os.path.join(outdir, f"{name}.h"), "w") as f:
    f.write(f"#pragma once\nextern const unsigned char {name}[];\nextern const unsigned int {name}_len;\n")
with open(os.path.join(outdir, f"{name}.cc"), "w") as f:
    f.write(f'#include "{name}.h"\nalignas(16) const unsigned char {name}[] = {{\n')
    for i in range(0, len(data), 16):
        f.write("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + 16]) + ",\n")
    f.write(f"}};\nconst unsigned int {name}_len = {len(data)};\n")
print("ghi", os.path.join(outdir, name + ".cc"), len(data), "byte")
