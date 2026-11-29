# Lộ Trình V16 — Bắt Buộc Nhận Diện Chính Xác Rác Thải Thực Tế (10 Lớp)

Tài liệu định hướng chính thức dành cho **cộng tác viên** tham gia nâng cấp mô hình `CNTT-KLCN155-waste-detection`.

> **Mục tiêu tối thượng (Không thương lượng):**
> Hệ thống **BẮT BUỘC nhận diện chính xác rác thải ngoài thực tế** trong phạm vi **đúng 10 lớp khóa luận** (`battery`, `biological`, `cardboard`, `clothes`, `glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`) — bao gồm cả **bãi rác đường phố Việt Nam dày đặc (túi nilon, bao tải, thùng carton, đống rác hỗn hợp chồng chất)**, **rác rải rác ngoài trời**, **rác phân loại tại nguồn**, và **KHÔNG báo giả lên xe máy, người đi đường, vỉa hè sạch**.
> Toàn bộ quá trình huấn luyện phải chạy được **cục bộ trên GPU 4GB VRAM (RTX 2050)** với tốc độ đã tối ưu `3–4×`.

---

## 1. Vì Sao Bản V15 Hiện Tại Thất Bại Ngoài Thực Tế (Cấm Lặp Lại Sai Lầm Cũ)

Trước khi bắt tay làm bất kỳ task nào, mọi cộng tác viên cần nắm 5 nguyên nhân gốc đã kiểm chứng trực tiếp trên mã nguồn & dữ liệu V15:

1. **Dữ liệu nhiễm độc nhãn ở cả Train (`43.2%`), Val 259 (`51.4%`) và Locked Test 363 (`66.9%`)** từ nguồn crawl/auto-label `task8` chưa từng được con người kiểm duyệt (`human_verified = 0`): sai lớp hàng loạt (chai nhựa → `glass`, lính cầm súng → `clothes`, đèn pha xe tải → `glass`, đường nhựa → `biological`) và **Partial Labeling** (bãi rác khổng lồ chỉ gán 2 ô nhỏ → phần còn lại bị phạt làm background).
2. **Lệch miền tuyệt đối với bãi rác đường phố Việt Nam:** Tập train V15 có trung vị chỉ `2.0 box/ảnh`, gần như không có đống túi rác nilon/bao tải chồng chất. Các tập ghép nhân tạo `v15binpack` và `v15dense` cắt dán lỗi gây phản tác dụng → trên ảnh bãi rác thật (`kho_14`, `kho_17`, ảnh bãi rác phố VN), V15 chỉ ra **0–1 box**.
3. **Sụp đổ ngữ nghĩa lớp `trash` (`Recall = 0%` trên Test):** Không có quy ước rõ ràng cho túi rác đen buộc kín và vùng rác hỗn hợp.
4. **WBF V15 & Hậu xử lý bóp nghẹt Recall:** Công thức `weights=(0.62, 0.95, 1.00)`, `score_powers=(1.5, 1.0, 1.0)`, `single_factor=0.78` tự xóa dự đoán đơn lẻ của SSDLite `< 0.70` và YOLO `< 0.36`; `suppress_cluster_boxes` xóa luôn khung bao đống rác; `SAHI` không kích hoạt trên ảnh `≤ 640px`.
5. **Train V15 bị nghẽn CPU (`workers=0`, `cache=false`, `deterministic=true`):** Mỗi epoch tốn `~8.3 phút` (chủ yếu chờ 1 luồng CPU giải mã JPEG), dẫn tới chỉ train 8–16 epochs chưa hội tụ (`val/cls_loss` kẹt ở `2.45`).

> **Nguyên tắc vàng:** **CẤM** tiếp tục fine-tune nối tiếp checkpoint V9→V15 trên dữ liệu cũ hoặc chỉ tinh chỉnh ngưỡng WBF để "cày điểm" trên tập `Val 259` / `Locked Test 363` bẩn.

---

## 2. Kết Quả Bắt Buộc Phải Đạt Được (Acceptance Gates — KPI Cứng)

Không được coi là hoàn thành dự án nếu chưa vượt qua **đồng thời tất cả 4 cổng nghiệm thu** sau:

| Hạng mục / Chỉ số | Hiện trạng (V15) | **Bắt buộc đạt (V16)** | Cách kiểm chứng |
| --- | ---: | ---: | --- |
| **Gate 1 — Gold Benchmark sạch** | `0%` duyệt tay | **100% ảnh Gold Val (`250–300`) & Gold Test (`350–400`) duyệt tay**, ≥35% bãi rác VN, `0` rò rỉ SHA-256/dHash | `python scripts/verify_gold_benchmark.py --strict` |
| **Gate 2 — Tập Train `V16_gold` sạch** | 43% `task8` bẩn + synthetic lỗi | `6,000–9,000` ảnh sạch, `≥ 35,000` boxes, `≥ 1,200` box/lớp, audit 100 ảnh ngẫu nhiên **lỗi nhãn `< 3%`**, ổ `D:` trống `≥ 20 GB` | `python scripts/build_v16_gold_dataset.py` + duyệt contact sheet |
| **Gate 3 — `mAP@0.5` trên Gold Test** | ~23.5% (Test cũ) | **`≥ 75%` (đơn model `≥ 72%`, WBF V16 `≥ 75%`)** | `python scripts/eval_on_gold.py --split test` |
| **Gate 3 — `mAP@0.5:0.95` trên Gold Test** | ~14.9% | **`≥ 55%`** | `python scripts/eval_on_gold.py --split test` |
| **Gate 3 — Recall thấp nhất (mọi lớp 1..10)** | **0.0%** (`trash`) | **`≥ 60%` ở TẤT CẢ 10/10 lớp** (không lớp nào sập/mù) | Bảng `per_class` trong JSON eval |
| **Gate 4 — Báo giả Hard Negative đường phố VN** | 35% – 60% số ảnh | **`< 5%` số ảnh** (0 báo giả lên người đi đường, xe máy, vỉa hè sạch) | `hard_negatives.fp_image_rate < 0.05` |
| **Gate 4 — Stress Test bãi rác thật** | 0 – 1 box | Trên bãi rác đường phố VN (`kho_14`, `kho_17`, `kho_19`, `kho_20`, ảnh bãi rác túi nilon): **bao phủ `≥ 80%` vùng rác/túi rác/thùng carton nổi rõ**, **0 box giả lên xe máy/người** | Ảnh overlay trước/sau trong báo cáo |
| **Gate 4 — Độ trễ & Toàn vẹn hệ thống** | 1,562 ms | **`< 450 ms/ảnh` (Full)** / **`< 1,000 ms` (SAHI)** trên RTX 2050; `pytest` pass **100%**; SHA-256 checkpoint gốc (`official_run`, `E4`) bất biến | `python -m pytest -q` + benchmark latency |

---

## 3. Phân Chia 10 Task Dự Kiến & Luồng Phối Hợp Cộng Tác Viên

Chi tiết từng tiêu chí nghiệm thu được đồng bộ trong [tasks/todo.md](../tasks/todo.md) và **GitHub Issues** của repo.

```text
[Phase 1: Chuẩn hóa & Thước đo thật]
  Task 1 (Luật 10 lớp + YOLOE Pre-labeler) ──► Task 2 (Gold Val 300 + Gold Test 400 duyệt tay 100%)
                                                    │
                                              [Checkpoint 1: Đo Baseline V15 thật trên Gold Test]

[Phase 2: Xây dữ liệu Train V16 sạch — có thể chia 2 người làm song song Task 3 & Task 4]
  Task 3 (Thanh lọc TACO / GC3 / task8, xóa synthetic lỗi) ──┐
  Task 4 (Thu thập & duyệt 1,000–1,500 bãi rác VN + 500–700 HN) ──┴──► Task 5 (Build hardlink detection_v16_gold)
                                                                             │
                                                                       [Checkpoint 2: Audit 100 ảnh lỗi < 3%]

[Phase 3: Train cục bộ tốc độ cao trên RTX 2050 4GB — tối ưu 3–4x]
  Task 6 (YOLO11s V16: 640px 50ep → 800px 15ep, ~2.5–3h)
  Task 7 (Preflight & Train Model #2 khác họ: RT-DETR-L hoặc YOLO11s-P2, ~2.5–3.5h)
  Task 8 (Retrain SSDLite512 đối chứng + MobileNetV3 11 lớp có lớp ẩn background, ~1h)
         │
   [Checkpoint 3: Đơn model mAP@0.5 ≥ 72%, 0 lớp Recall < 55%]

[Phase 4: Sửa Pipeline suy luận & Nghiệm thu thực địa]
  Task 9 (Sửa WBF 2-model, Adaptive SAHI+NMM, miễn trừ trash khỏi cluster guard, Two-Stage chặn FP)
    └──► Task 10 (Nối Web Streamlit, tối ưu tốc độ, chạy full Gold Test + Stress Test bãi rác VN)
               │
         [Checkpoint 4: Đạt 100% KPI Gate 4 → Merge & Bàn giao]
```

### Bảng phân vai & Chạy song song 2 luồng (Owner + Cộng tác viên không giẫm chân nhau)

Để **bạn (Owner — nắm GPU RTX 2050 & mã nguồn lõi)** và **Cộng tác viên (không cần GPU mạnh)** chạy song song đạt hiệu suất tối đa mà **không chờ nhau, không xung đột Git**, chia cứng thành 2 luồng sở hữu độc lập:

| Giai đoạn | **Luồng A — Bạn (Owner / RTX 2050 + Code lõi)** | **Luồng B — Cộng tác viên (Data QA & Thực địa VN — chỉ cần CPU)** | Điểm đồng bộ (Handoff) |
| --- | --- | --- | --- |
| **Ngày 1 (Khởi động & Hiệu chuẩn)** | Chạy `prelabel_yoloe_10cls.py` trên GPU sinh nhãn nháp cho ứng viên Gold Benchmark + up gói ảnh/nhãn lên Drive; **viết sẵn Task 3** (`audit_existing_sources_v16.py`). | Đọc kỹ `ANNOTATION_CONTRACT_10CLS.md`; cài môi trường chạy `review_gold_app.py`; **cùng Owner hiệu chuẩn 20 ảnh mẫu khó nhất** (đạt đồng thuận ≥95% giữa `plastic` vs `trash`). | **Sync 15 phút:** Chốt chuẩn 20 ảnh mẫu → CTV bắt đầu duyệt **Task 2** (`Gold Val/Test`). |
| **Ngày 2–3 (Song song tốc độ cao)** | Trong lúc CTV duyệt **Task 2** & thu thập **Task 4**: bạn chạy xong **Task 3** (lọc TACO/GC3/task8) và **code trước Task 9** (nâng cấp `fusion.py`, `tiling.py`, `two_stage.py` + unit tests trên nhánh riêng). | Hoàn thành duyệt tay 100% **Task 2** (`Gold Val 300` + `Gold Test 400`), chạy `verify_gold_benchmark.py` (CPU) xác nhận PASS; song song thu thập **Task 4** (`1,000–1,500` ảnh bãi rác VN + `500–700` HN đường phố VN). | **Drop 1:** CTV giao `benchmark_gold_v16` → Bạn chạy **Checkpoint 1** (đo baseline V15 thật) & chạy `YOLOE` pre-label cho ảnh Task 4 của CTV (~15 phút trên RTX 2050). |
| **Ngày 4 (Đóng gói & Train nhanh)** | Chạy **Task 5** (build hardlink `detection_v16_gold`) → kiểm tra **Checkpoint 2** → chạy train tối ưu `3–4×` trên RTX 2050 (**Task 6** ~2.5–3h, **Task 7** ~2.5–3.5h, **Task 8** ~1h). | Duyệt nhanh contact sheet lỗi cho gói ảnh bãi rác VN (**Task 4**); audit ngẫu nhiên **100 ảnh Train** (Checkpoint 2 `< 3%` lỗi); chuẩn bị thêm **20 ảnh bãi rác VN mới tinh** để test mù (UAT). | **Drop 2:** Chốt **Checkpoint 2 PASS** trên GitHub Issue → Mở khóa Phase 3 train GPU. |
| **Ngày 5 (Ghép Pipeline & Nghiệm thu)** | Merge nhánh **Task 9**, hiệu chuẩn ngưỡng theo lớp trên Gold Val, nối Web Streamlit (**Task 10**), chạy full `eval_on_gold.py` + `pytest`. | Test thực tế trực tiếp trên Web Streamlit (UAT) với 20 ảnh bãi rác VN mới tinh + kiểm tra báo giả trên xe máy/người đi đường; xác nhận đủ 4 tiêu chí **Gate 4**. | **Sign-off:** Đóng Issue tổng khi đạt đủ 100% KPI thực tế. |

#### 3 Quy tắc chống xung đột & chống làm lại
1. **Hiệu chuẩn 20 ảnh trước khi làm hàng loạt:** Tuyệt đối không để CTV gán 500 ảnh rồi mới phát hiện hiểu nhầm giữa `plastic` (túi nilon) và `trash` (túi rác đen buộc kín/đống rác hỗn hợp). Phải chốt chung 20 ảnh khó trước.
2. **Tách quyền sở hữu file (Zero Merge Conflict):**
   - CTV chủ yếu làm việc trên thư mục dữ liệu ngoài Git (`data/benchmark_gold_v16`, `data/v16_vn_field_pack`) và gửi gói kèm `manifest.json` + báo cáo từ `verify_gold_benchmark.py` lên GitHub Issue. Nếu CTV sửa code/doc thì tách nhánh `feat/v16-task-N-...`.
   - Owner nắm `src/detection/*`, `scripts/train_*`, `streamlit_app.py`.
3. **Giao tiếp đồng bộ qua GitHub Issues:** Mọi kết quả (JSON metrics, ảnh contact sheet, link gói dữ liệu Drive kèm SHA-256) đều comment thẳng vào Issue tương ứng và tick checkbox — không trao đổi rời rạc làm mất dấu vết.

---

## 4. Bộ Công Cụ Đã Sẵn Sàng Trong Repo Để Chạy Ngay

| Công cụ | Đường dẫn | Tác dụng |
| --- | --- | --- |
| Quy ước nhãn 10 lớp thực địa | [docs/ANNOTATION_CONTRACT_10CLS.md](ANNOTATION_CONTRACT_10CLS.md) | Luật cứng phân biệt `plastic` vs `trash`, chống Partial Labeling & chống gán nhầm người/xe máy |
| Pre-label bán tự động `YOLOE` | [scripts/prelabel_yoloe_10cls.py](../scripts/prelabel_yoloe_10cls.py) | Chạy cục bộ trên RTX 2050 tạo nhãn nháp 10 lớp + tự lọc quần áo người đang mặc / kính xe |
| Web duyệt nhãn nhanh cục bộ | [scripts/review_gold_app.py](../scripts/review_gold_app.py) | Chạy `streamlit run scripts/review_gold_app.py --server.port 8502` để duyệt/sửa/đánh dấu `human_verified` cực nhanh |
| Kiểm định Gold Benchmark | [scripts/verify_gold_benchmark.py](../scripts/verify_gold_benchmark.py) | Kiểm tra schema, độ phủ 10 lớp, trạng thái duyệt tay và chống rò rỉ SHA-256 / dHash |
| Chấm điểm chuẩn trên Gold Test | [scripts/eval_on_gold.py](../scripts/eval_on_gold.py) | Đo 101-point COCO `mAP@0.5`, `mAP@0.5:0.95`, Recall từng lớp, tỷ lệ báo giả HN và latency |
| Huấn luyện nhanh RTX 2050 | [scripts/train_v16_local.py](../scripts/train_v16_local.py) | Train tăng tốc `3–4×` (`workers=4`, `cache=disk` NVMe, `deterministic=False`, `AMP`, `nbs=64`, preflight 1 ep) |

---

## 5. Quy Trình Làm Việc GitHub Cho Cộng Tác Viên

1. **Nhận việc trên GitHub Issues:** Vào tab **Issues**, chọn Issue trong Milestone **`V16 — Nhận diện rác thải thực tế (10 lớp)`**, tự assign mình và comment khi bắt đầu.
2. **Tạo nhánh riêng cho từng Task:** `git checkout -b feat/v16-task-<số>-<mô-tả-ngắn>` từ `main`.
3. **Không đưa file nặng lên Git:** Ảnh (`data/`), trọng số thử nghiệm (`artifacts/`), báo cáo nặng (`reports/`) đã được cấu hình trong `.gitignore`. Dữ liệu chia sẻ qua Google Drive / NAS nội bộ kèm file manifest `.json` + mã băm `SHA-256`.
4. **Bắt buộc kiểm chứng trước khi tạo Pull Request:**
   ```bash
   python -m compileall -q src app.py streamlit_app.py scripts tests
   python -m pytest -q
   ```
5. **Mỗi PR phải đính kèm bằng chứng nghiệm thu:** Kết quả JSON metrics + ảnh overlay thực tế (hoặc ảnh contact sheet với task dữ liệu) chứng minh đạt đủ tiêu chí của Issue tương ứng.
