# Cài đặt và chạy ứng dụng

## 1. Chuẩn bị môi trường

Giải nén gói nộp rồi mở terminal trong thư mục `CNTT-KLCN155_HuynhThiChauLan`. Gói đã có năm checkpoint trong `artifacts/`. Dùng Python 3.12 64-bit.

Trên Windows PowerShell, chạy các lệnh sau từ thư mục dự án.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu máy Windows có GPU NVIDIA hỗ trợ CUDA 12.1, dùng `https://download.pytorch.org/whl/cu121` ở bước cài PyTorch. Để cài theo các phiên bản thư viện đã dùng trên Windows, dùng `-r requirements.lock` ở lệnh cuối.

Trên Linux hoặc macOS, tạo môi trường bằng `python3.12 -m venv .venv`, kích hoạt bằng `source .venv/bin/activate`, rồi chạy `python -m pip install -r requirements.txt`. Nếu chạy PyQt5 trên Linux, máy cần phiên đồ họa và thư viện hệ thống Qt/X11.

## 2. Giao diện Web

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Mở `http://localhost:8501`. Ứng dụng đọc ảnh JPEG, PNG, WebP và BMP.

- Trong tab **Phân loại đơn vật thể**, tải ảnh một vật thể để xem tên lớp, xác suất Top 5 và hướng dẫn phân loại.
- Trong tab **Phát hiện đa vật thể**, chọn SSDLite320, YOLOv8n hoặc WBF ở thanh bên. Tải một hay nhiều ảnh rồi bấm **Phát hiện vị trí rác**.
- Ngưỡng tin cậy mặc định là 0,35. **Cắt ô ảnh (SAHI)** dùng ô 640 px, chồng lấp 20%. **Phân loại lại khung bao (Two-Stage)** dùng dự đoán của MobileNetV3 trên từng vùng và nhân xác suất của lớp được chọn với điểm phát hiện.
- Tải ảnh chú thích dạng PNG, bảng tọa độ dạng CSV hoặc một gói ZIP chứa các ảnh chú thích.

Có thể chỉ định thiết bị và checkpoint. Ví dụ sau chạy bản YOLOv8n E1 trên CPU.

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py -- --device cpu --backend yolov8n --detector artifacts/detection_v2/E1_yolov8n_10cls/weights/best.pt
```

Thêm `--thresholds configs/detection_thresholds_calibrated.json` sau dấu `--` để dùng ngưỡng riêng cho từng lớp.

## 3. Desktop và dòng lệnh

Giao diện PyQt5 hỗ trợ chọn ảnh, mở webcam và lưu lịch sử phân loại ảnh vào `outputs/history.sqlite3`.

```powershell
.\.venv\Scripts\python.exe app.py --checkpoint artifacts/official_run/best_model.pt --device auto
```

CLI phân loại một ảnh và in JSON. Thay `anh.jpg` bằng đường dẫn ảnh cần phân loại.

```powershell
.\.venv\Scripts\python.exe -m src.detection.predict --checkpoint artifacts/official_run/best_model.pt --input anh.jpg --device cpu
```

## 4. Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m compileall -q src app.py streamlit_app.py scripts tests
.\.venv\Scripts\python.exe -m pytest -q
```

Các lệnh huấn luyện và đánh giá cần bộ dữ liệu riêng. Xem tùy chọn qua `python -m scripts.prepare_detection_data --help`, `python -m scripts.train_ssdlite --help` và `python -m scripts.evaluate_detection --help`.
