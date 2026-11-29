# Quy Ước Gán Nhãn Thực Địa 10 Lớp Rác Thải (`CNTT-KLCN155` — V16 Contract)

Tài liệu này là **luật gán nhãn bắt buộc** cho toàn bộ tập **Gold Validation**, **Gold Test** và **Train V16 (`data/detection_v16_gold`)**. Mọi công cụ gán nhãn bán tự động (`YOLOE`) và kiểm duyệt viên đều phải tuân thủ thống nhất 100% quy ước này để loại bỏ triệt để tình trạng mâu thuẫn nhãn và thiếu nhãn cục bộ (Partial Labeling) từ các bản V1–V15.

---

## 1. Bảng Định Nghĩa 10 Lớp Chuẩn (Giữ Nguyên `class_id` `0..9`)

| ID | Mã lớp (`class_id`) | Tên tiếng Việt | Vật thể BẮT BUỘC gán vào lớp này | Tuyệt đối KHÔNG gán vào lớp này |
|---:|---|---|---|---|
| `0` | `battery` | Pin / Ắc quy | Pin tiểu AA/AAA/9V, pin cúc áo, pin điện thoại/laptop hỏng, bình ắc quy bỏ đi, cục pin sạc rời. | Cục sạc dự phòng còn nguyên trong hộp đóng gói mới ở kệ bán; động cơ xe; bóng đèn flash. |
| `1` | `biological` | Rác hữu cơ / Thực phẩm | Vỏ trái cây, rau củ hỏng, thức ăn thừa, lá/hoa héo bỏ vào rác, vỏ trứng, bã cà phê, xác thực phẩm trong bãi rác. | Cây xanh đang sống, bãi cỏ, thảm lá rụng tự nhiên trong công viên/rừng không phải rác; đồ ăn tươi bày bán trên đĩa/kệ siêu thị. |
| `2` | `cardboard` | Bìa carton | Thùng carton nguyên hoặc đã gấp/đè bẹp (kể cả trong bãi rác đường phố), khay giấy trứng, hộp giao hàng nâu, ống lõi giấy cứng, vỏ hộp sữa giấy cứng. | Ba lô vải; tường bê tông; biển báo; hộp nhựa cứng; thùng rác gỗ/nhựa. |
| `3` | `clothes` | Quần áo / Vải cũ | Quần áo cũ, giẻ lau, chăn màn, tất/vớ, túi vải bỏ đi nằm trên sàn, trong đống rác hoặc thùng thu gom. | **Quần áo người đi đường / người lái xe máy đang mặc**; thú cưng; ba lô đang đeo; rèm cửa đang treo sử dụng bình thường. |
| `4` | `glass` | Thủy tinh | Chai thủy tinh (bia, rượu, nước mắm, nước ngọt), hũ/lọ thủy tinh, ly cốc thủy tinh vứt bỏ, mảnh vỡ thủy tinh. | **Chai nước nhựa PET trong suốt** (nhầm phổ biến nhất ở V15 → phải là `plastic`); đèn pha ô tô/xe tải; cửa kính tòa nhà; thùng rác công cộng in chữ "glass"; cánh tay người. |
| `5` | `metal` | Kim loại / Lon nhôm | Lon bia/nước ngọt nhôm (nguyên hoặc bẹp), hộp đồ hộp thiếc, nắp chai kim loại rời, mảnh sắt vụn, vỏ bình xịt kim loại, giấy bạc vo tròn. | Thùng rác công cộng cố định ngoài phố; xe máy/ô tô; cột điện; nắp cống; dây xích hàng rào; cánh cửa kim loại. |
| `6` | `paper` | Giấy / Báo cũ | Tờ giấy vở, báo cũ, tờ rơi, hóa đơn, giấy gói, ly giấy, khăn giấy/giấy ăn vò nát, túi giấy mỏng. | Kệ sách thư viện; biển quảng cáo/áp phích dán tường; nhãn in chụp cận không phải rác; thùng carton dày (thuộc `cardboard`). |
| `7` | `plastic` | Nhựa / Chai túi nilon | Chai nước PET, can nhựa, hộp nhựa/hộp xốp đồ ăn, ly nhựa, ống hút, **túi nilon (trắng/xanh/đỏ/trong) và bao tải dứa đựng rác** nhìn rõ bề mặt nhựa/nilon. | Chai thủy tinh (`glass`); túi rác đen buộc kín hoàn toàn chứa rác hỗn hợp không rõ (→ `trash`); thùng rác nhựa công cộng cố định. |
| `8` | `shoes` | Giày dép cũ | Giày thể thao, dép lê, sandal, ủng cũ bị vứt bỏ trên đường, bãi biển, sàn hoặc trong đống rác. | **Giày dép người đang mang ở chân**; giày mới trưng bày nguyên tem mác trên kệ shop (trừ nguồn phân loại đơn vật thể đã kiểm duyệt). |
| `9` | `trash` | Rác vô cơ khác / Đống rác hỗn hợp | **Túi rác đen buộc kín chứa rác sinh hoạt hỗn hợp**; **vùng/cụm rác hỗn hợp chồng chất không thể tách từng món**; khẩu trang, tàn thuốc, tã bỉm, bọc snack nhiều lớp bạc-nhựa, mảnh xốp vụn bẩn, phế thải sinh hoạt hỗn tạp. | Mặt đường nhựa sạch, đất đá, vũng nước, bụi cây tự nhiên không có rác. |

---

## 2. Luật Xử Lý Cảnh Bãi Rác Đường Phố Việt Nam (Bắt Buộc)

Đây là quy tắc cốt lõi khắc phục lỗi **Partial Labeling** (bỏ trống đống rác khiến mô hình bị phạt loss ngược) và **Semantic Collapse** của lớp `trash`:

1. **Ưu tiên tách vật thể rõ ở lớp ngoài (Foreground Items):**
   - Mọi vật thể rõ hình dạng có kích thước `>= 20×20 px` (hoặc `>= 1.5%` chiều ngắn ảnh) ở mặt ngoài đống rác đều phải được vẽ khung riêng sát biên:
     - Thùng carton bẹp → `cardboard`
     - Túi nilon trắng/xanh/đỏ, bao tải nhựa, chai nhựa, hộp xốp → `plastic`
     - Lon nhôm, hộp thiếc → `metal`
     - Chai thủy tinh → `glass`
     - Vải/quần áo bỏ đi lộ rõ → `clothes`
     - Giày dép bỏ đi lộ rõ → `shoes`
2. **Luật Exhaustive Labeling cho lõi đống rác hỗn hợp (No Unlabeled Garbage Pile):**
   - **Tuyệt đối không bỏ trống** các cụm rác dày đặc/bị che khuất phía sau hoặc túi rác đen buộc kín làm nền (background).
   - Các túi rác đen buộc kín tách biệt được → mỗi túi 1 box **`trash`**.
   - Phần lõi/đống rác hỗn hợp dính liền nhau không thể tách rời từng món nhỏ → vẽ khung **`trash`** bao trọn vùng rác hỗn hợp đó.
   - Cho phép box vật thể nổi rõ (ví dụ `cardboard`, `plastic`) nằm đè lên rìa/trên bề mặt box `trash` lớn — và trong pipeline hậu xử lý V16, lớp `trash` được **miễn trừ khỏi `suppress_cluster_boxes`**.
3. **Luật Chống Báo Giả (Hard Distractors — Không Gán Nhãn):**
   - Trong ảnh đường phố VN, các đối tượng sau **LUÔN LÀ BACKGROUND (0 box)**:
     - Người đi bộ, người lái xe máy (cùng toàn bộ quần áo, áo mưa, mũ bảo hiểm, giày dép họ đang mặc).
     - Xe máy, ô tô, xe đạp, biển hiệu cửa hàng, cột điện, cây cối, thùng rác công cộng đang đặt cố định (chỉ gán **rác tràn ra ngoài** hoặc **nhìn thấy bên trong miệng thùng**, KHÔNG gán nguyên thân thùng rác công cộng).
4. **Quy chuẩn khung bao (Tight Box):**
   - Khung bao ôm sát biên vật thể, không bao thừa nền quá 5%.
   - Không vẽ khung con trùng lớp (ví dụ không vẽ thêm khung riêng cho nắp chai nhựa khi đã vẽ khung cả chai nhựa).
   - Bỏ qua các mảnh rác quá nhỏ không thể nhận diện bằng mắt thường (`< 12×12 px`).

---

## 3. Tiêu Chuẩn Nghiệm Thu Dữ Liệu (Data Gates)

- **Gold Validation (`250–300` ảnh) & Gold Test (`350–400` ảnh):**
  - `100%` ảnh và khung bao được con người kiểm duyệt & chỉnh sửa (`human_verified = true`).
  - Phân bổ 4 lát cắt: `~35%` bãi rác/túi rác đường phố VN & thùng rác tràn, `~25%` rác ngoài trời rải rác, `~25%` rác phân loại tại nguồn (bàn/sàn), `~15%` Hard Negatives đường phố VN sạch (0 box).
  - Mỗi lớp trong 10 lớp có `>= 25` box ở Gold Val và `>= 35` box ở Gold Test.
  - `0` ảnh trùng `SHA-256` hoặc gần trùng `dHash64 Hamming <= 5` giữa Train / Gold Val / Gold Test / `D:\Hinh_Anh_Rac`.
- **Train V16 (`data/detection_v16_gold`):**
  - Kiểm tra ngẫu nhiên `100` ảnh qua contact sheet trước khi train: tỷ lệ lỗi nhãn `< 3%`, không còn cảnh bãi rác bị bỏ trống nhãn.
