# Nhận diện và phân loại rác thải

Khóa luận CNTT-KLCN155 nhận diện 10 nhóm rác trong ảnh. MobileNetV3-Large phân loại ảnh đơn vật thể. SSDLite320-MobileNetV3 là mô hình phát hiện chính và YOLOv8n là mô hình đối chứng.

## Danh mục rác

| STT | Mã lớp (`class_id`) | Tên tiếng Việt | Nhóm thùng phân loại |
| :--- | :--- | :--- | :--- |
| 1 | `battery` | Pin / Ắc quy | Thùng Đỏ / Cam (Rác nguy hại) |
| 2 | `biological` | Rác hữu cơ / Thực phẩm | Thùng Xanh lá (Rác hữu cơ) |
| 3 | `cardboard` | Bìa carton | Thùng Vàng / Trắng (Rác tái chế) |
| 4 | `clothes` | Quần áo / Vải cũ | Thùng Xám / Tái sử dụng |
| 5 | `glass` | Thủy tinh | Thùng Vàng / Trắng (Rác tái chế) |
| 6 | `metal` | Kim loại / Lon nhôm | Thùng Vàng / Trắng (Rác tái chế) |
| 7 | `paper` | Giấy / Báo cũ | Thùng Vàng / Trắng (Rác tái chế) |
| 8 | `plastic` | Nhựa / Chai túi nilon | Thùng Vàng / Trắng (Rác tái chế) |
| 9 | `shoes` | Giày dép cũ | Thùng Xám / Tái sử dụng |
| 10 | `trash` | Rác vô cơ khác | Thùng Xám (Rác vô cơ khác) |


## Chạy ứng dụng

Giải nén `CNTT-KLCN155_HuynhThiChauLan.zip` và mở terminal trong thư mục đã giải nén. Dùng Python 3.12, tạo môi trường ảo rồi cài thư viện theo [hướng dẫn cài đặt](HUONG_DAN_CAI_DAT.md).

```bash
python -m streamlit run streamlit_app.py
```

- **Phân loại đơn vật thể** hiển thị 5 lớp có xác suất cao nhất và hướng dẫn phân loại tại nguồn.
- **Phát hiện đa vật thể** hỗ trợ SSDLite320, YOLOv8n và WBF. Bật **Cắt ô ảnh (SAHI)** để chạy trên các ô chồng lấp hoặc **Phân loại lại khung bao (Two-Stage)** để đưa từng vùng phát hiện qua MobileNetV3. Kết quả tải được dưới dạng PNG, CSV và ZIP ảnh kết quả.

```bash
python app.py --checkpoint artifacts/official_run/best_model.pt
python -m src.detection.predict --checkpoint artifacts/official_run/best_model.pt --input anh.jpg
```

## Trọng số

| Mô hình | Đường dẫn |
| --- | --- |
| MobileNetV3-Large | `artifacts/official_run/best_model.pt` |
| SSDLite320 E4 | `artifacts/detection_v4_expanded/E4_ssdlite320_10cls/weights/best.pt` |
| YOLOv8n E4 | `artifacts/detection_v4_expanded/E4_yolov8n_10cls/weights/best.pt` |
| SSDLite320 E2 | `artifacts/detection_v2/E2_ssdlite320_10cls/weights/best.pt` |
| YOLOv8n E1 | `artifacts/detection_v2/E1_yolov8n_10cls/weights/best.pt` |

Ứng dụng ưu tiên E4 và dùng E2/E1 khi thiếu checkpoint tương ứng.

## Mã nguồn

- `src/app/` chứa giao diện PyQt5 và logic dùng chung cho ứng dụng.
- `src/data/` chứa danh mục lớp và đọc dữ liệu huấn luyện.
- `src/detection/` chứa các mô hình và các bước hậu xử lý.
- `scripts/` có lệnh chuẩn bị dữ liệu, huấn luyện SSDLite và đánh giá. Xem tùy chọn với `python -m scripts.train_ssdlite --help`.
- `tests/` kiểm tra mô hình, tọa độ, pipeline và giao diện.

```bash
python -m compileall -q src app.py streamlit_app.py scripts tests
python -m pytest -q
```

## Tài liệu thuật toán

- [Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection](https://arxiv.org/abs/2202.06934)
- [Weighted Boxes Fusion](https://arxiv.org/abs/1910.13302)
