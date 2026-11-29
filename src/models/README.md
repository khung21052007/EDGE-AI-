# Trọng số model v9b của đội (mảng C `.cc` + `.h`)

Thư mục này đang chứa model v9b của đội (không còn là baseline):
- `det_model.cc/.h`    ← `detector_K21_int8.tflite` (kiến trúc v9b, int8; train bằng dữ liệu BTC + dữ liệu ngoài
  gồm ảnh đội tự chụp và 21.000 ảnh sinh từ chúng, nên chỉ dùng cho thiết bị / vòng chung kết có khai báo,
  **không** dùng cho vòng loại. Bản vòng loại: `detector_J_int8.tflite`. Bản trước: `detector_N_int8.tflite`)
- `textcnn_model.cc/.h` ← `models_tflite/intent_int8_v6_K21run.tflite` (TextCNN hash, 152 KB; train bằng `intent_train` của BTC + câu
  `LIST` và `OUT_OF_SCOPE` do đội tự soạn, cần khai báo). Bản cũ: `intent_int8_v5.tflite`.
  Bản nạp vào board là `intent_int8_v6_K21run_esp.tflite`: đã bỏ cụm `LESS/ADD/SELECT_V2` vì TFLite Micro không chạy `SELECT_V2` kiểu int32.
- `vocab.cc/.h` của baseline **không còn được dùng** (v9b mã hóa câu hỏi bằng hàm băm trong `main/logic.c`).

Sinh lại từ file `.tflite`:
```
python tools/tflite_to_cc.py models_tflite/detector_K21_int8.tflite det_model src/models
python tools/bo_select_int32.py models_tflite/intent_int8_v6_K21run.tflite models_tflite/intent_int8_v6_K21run_esp.tflite
python tools/tflite_to_cc.py models_tflite/intent_int8_v6_K21run_esp.tflite textcnn_model src/models
```

Định dạng model v9b (khác baseline):
- Detection: input int8 `1x240x320x3`, **pixel 0..255 lượng tử hóa trực tiếp** (scale 1, zp -128, không chia 255).
  2 output int8: heatmap `1x60x80x7` và reg `1x60x80x4` (CenterNet stride 4) → `decode_v9b()` trong `main/logic.c`
  (không lọc đỉnh 3x3, NMS theo lớp IoU 0,55). 7 lớp: `bottle cup phone book mouse box toy_car`.
- TextCNN: input **int32 `[1,120]`** = 96 mã ký tự + 24 mã băm từ (FNV-1a % 2048 + 1) → `tokenize_v9b()`;
  output 5 intent `COUNT EXIST LIST LOCATION OUT_OF_SCOPE` (float32).

Kiểm tra trên máy (không cần board): xem `test/ref_v9b.py` (đối chiếu C với Python của notebook).
Arena, ngưỡng, danh sách op: `main/model_config.h`.
