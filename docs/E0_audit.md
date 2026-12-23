# E0: audit protocol và quyền truy cập dữ liệu

Phiếu kiểm cho sheet `E0_Protocol` của `SSM-DAN_Experiment_Plan_and_Result_Templates_v2.xlsx`.
Code được kiểm: commit `51633bf5` (main, 2026-12-22). Dòng code dẫn theo commit này.

Phần này chỉ đọc code. E0.1 và E0.4 cần chạy test trên Kaggle (notebook `E0_tests`, chưa làm);
hai mục đó để ở trạng thái "chờ test".

## Tóm tắt

| ID | Kết quả | Ý chính |
|---|---|---|
| E0.1 Nhãn target | Chờ test | Code không đọc nhãn target ở train/selection/RA/TTA; cần test hoán vị nhãn |
| E0.2 Split/seed | PASS (code) | Bốn tập tách đúng; z-score chỉ fit trên source train; còn thiếu manifest + hash |
| E0.3 RA access | **FAIL (gán nhóm)** | RA mọi biến thể có RA dùng phiên trước của target → `source + IM-TTA` là G3, không phải G2; `per_session_ra` là G4 |
| E0.4 Prefix invariance | Chờ test | Code online chỉ đọc trial ≤ i; cần test thay trial sau i |
| E0.5 Update order | PASS (code), **1 phát hiện** | Dự đoán trước, cập nhật sau; latency online chưa tính bước cập nhật |
| E0.6 Cold-start/reset | PASS (cần ghi vào bài) | Trial 1 dùng thống kê Stage 1; 2b nối phiên 4→5 không reset |
| E0.7 Model selection | PASS (code), chờ tác giả xác nhận 2 điểm | Checkpoint theo source val; tham số Zhou và IM-TTA cần xác nhận không chọn theo target |
| E0.8 Artifacts | PASS có ghi chú, **1 phát hiện** | Lọc zero-phase trên bản ghi liên tục (không nhân quả theo trial); cột "Stage 1" không thuần G1 |

## Nhóm quyền truy cập của các run hiện có

| Run (seed_runs) | Nhóm thật | Lý do |
|---|---|---|
| `ssm_dan-source_only` | G0 | `riemannian_alignment: false`, không DA, không TTA (`configs/methods/ssm_dan.yaml`, variant `source_only`) |
| `ssm_dan` cột `no_tta_acc` ("Stage 1 UDA") | G1 + thống kê AutoDIAL từ toàn phiên eval | xem E0.8 phát hiện 2 |
| `ssm_dan-no_da-online_tta` ("source + IM-TTA") | **G3** | RA reference = phiên trước của target (E0.3) |
| `ssm_dan-online_tta` | G3 | Stage 1 dùng phiên trước + online nhân quả |
| `ssm_dan` cột `test_acc` (offline) | G4 | IM-TTA và BN trên toàn phiên eval |
| `ssm_dan-per_session_ra` | G4 | RA reference tính trên toàn phiên eval |
| `ssm_dan-no_ra`, `ssm_dan-no_ra-no_da` (offline) | G4 | IM-TTA offline trên toàn phiên eval; no_ra-no_da không dùng phiên trước, no_ra dùng qua Stage 1 |
| T-TIME, BFT | G2 | Không dùng phiên trước của target |
| RMETNet | G1 | MMD với phiên trước của target |
| TCFormer, ATCNet, EEGConformer, EEGEncoder, SATrans-Net | G0 | Source-only |

## E0.1 Nhãn target — chờ test

Đọc code:
- RA không dùng nhãn: `ssm_dan/data/alignment.py:1-6` ("Labels are never used"), hàm `align` chỉ nhận X.
- Target adaptation set không nhãn: `ssm_dan/data/base.py` `_build` → `unlabeled_dataset(X_target)`; loader target `UnlabeledDataset`.
- Chọn checkpoint chỉ trên source val: `ssm_dan/pipeline.py:104-105` (`monitor="val_acc"`), `base.py` `val_dataloader` ("Labeled source validation trials only").
- IM-TTA offline/online không đọc nhãn: `ssm_dan/models/ssm_dan.py:429-505` (chỉ lấy `batch[0]`), `509-578`.
- Nhãn target chỉ dùng ở chấm điểm: `pipeline.py` `trainer.test(...)`, `_online_scores`.

Cần test: hoán vị `y_test` và `y_target` (khung nhìn all_sessions) → checkpoint, logits, dự đoán phải giống hệt.

## E0.2 Split và seed — PASS (code), thiếu manifest

| Dataset | Source train | Source val | Target adapt (không nhãn) | Target eval | Code |
|---|---|---|---|---|---|
| BCI IV-2a | T của 8 người | E của 8 người | T của target | E của target | `data/bcic2a.py` |
| BCI IV-2b | S1–3 của 8 người | S4–5 của 8 người | S1–3 của target | S4–5 của target | `data/bcic2b.py` (`CALIBRATION_SESSIONS`, `EVALUATION_SESSIONS`) |
| Zhou2016 | S1–2 của 3 người | S3 của 3 người | S1–2 của target | S3 của target | `data/zhou2016.py` |
| OpenBMI | S1 của 53 người | S2 của 53 người | S1 của target | S2 của target | `data/openbmi.py:61-68` |

- Target không nằm trong source: `source_ids = [s for s in all_subject_ids if s != subject_id]` (mọi module).
- Source val không fit chuẩn hóa: z-score fit trên source train (`base.py` `z_scale`, "fitted on the labeled source training trials").
- Source val không fit RA ở chế độ `calibration`: reference từ phiên train của chính subject source, áp sang phiên val (`openbmi.py:51`, `bcic2a.py` dòng `align(X, X_val)`). Ở `per_session` mỗi phiên val có reference riêng, không nhãn, chỉ dữ liệu source.
- Seed: `utils/seed.py` (Python, NumPy, PyTorch, cuDNN deterministic), gọi mỗi fold (`pipeline.py:98`).

Còn thiếu (làm trong notebook E0): xuất `manifest.csv` (subject/session/số trial mỗi tập) và hash config + split.

## E0.3 RA access — FAIL về gán nhóm

Ở chế độ mặc định `ra_reference: calibration`, **mọi** subject, kể cả target, được làm trắng bằng reference tính trên phiên trước của chính họ, rồi áp nguyên cho phiên eval:
- OpenBMI `data/openbmi.py:45-51` (`X_1, X_2 = alignment.align(X_1, X_2)`).
- 2a `data/bcic2a.py` (`X_target, X_test = alignment.align(X_target, X_test)`), 2b `data/bcic2b.py`, Zhou `data/zhou2016.py` (`X_target, X_test = alignment.align(...)`, "Fitted on the adaptation sessions 1-2").

Bước này chạy theo cờ `riemannian_alignment`, **không** phụ thuộc `domain_adaptation`. Hệ quả:
1. `no_da-online_tta` ("SSM-DAN (source + IM-TTA)") đã dùng phiên trước của target qua RA → **G3**. Bản thảo xếp nó với T-TIME/BFT (G2) là sai nhóm (mục S16).
2. `per_session_ra` tính reference trên toàn phiên eval (`alignment.align(X_2)`) → **G4**, chỉ offline.
3. `source_only` tắt RA → G0 đúng.

Cách xử lý (chọn một):
- Không chạy lại: chuyển `source + IM-TTA` sang G3, bỏ so sánh trực tiếp với T-TIME/BFT, sửa câu chữ.
- Chạy thêm: biến thể G2 thật = `no_ra,no_da,online_tta` (không RA, không DA, TTA online).

## E0.4 Prefix invariance — chờ test

Đọc code `models/ssm_dan.py:550-565`: cửa sổ dự đoán `trials[max(0, i-7) : i+1]`; thống kê AutoDIAL cộng dồn chỉ từ các trial đã thấy (`feature_sum`, `seen`); dự đoán trial i lấy `[-1]`. Về thiết kế, logits của trial i chỉ phụ thuộc trial ≤ i.

Cần test: cùng checkpoint, thay/hoán vị trial sau i (i = 1, 7, 8, 16) → logits 1..i giống hệt; chạy offline cùng điều kiện làm đối chứng (phải khác).

## E0.5 Thứ tự cập nhật — PASS (code), 1 phát hiện

- Dự đoán trial i ở `ssm_dan.py:565`, rồi mới cập nhật gradient ở `567-578`; cập nhật chỉ ảnh hưởng trial sau.
- BN dùng batch statistics của cửa sổ (`momentum = 0`, buffer running không đổi, `534`); không đọc nhãn.
- Optimizer Adam tạo một lần cho cả luồng (`539`), không reset giữa trial.

**Phát hiện (S18):** latency được đo bằng `measure_latency(model, ...)` → chỉ `model(dummy)` ở chế độ eval (`pipeline.py:245`, `utils/latency.py`). Bước cập nhật InfoMax online không được tính, nên latency online (~15 ms OpenBMI) trông thấp hơn bản không TTA. Cần đo riêng: dự đoán và cập nhật, median + p95 (E7).

## E0.6 Cold-start và reset — PASS, cần ghi vào bài

- Trial 1: cửa sổ 1 trial → BN dùng running statistics của Stage 1 (`batch_statistics(window.size(0) > 1)`, `552`).
- Trial 2–7: BN dùng thống kê các trial đã có; chưa cập nhật gradient (`window.size(0) >= window_size`, `567`).
- AutoDIAL target statistics: giữ giá trị Stage 1 (phiên trước của target) đến khi đủ 8 trial, sau đó là moment của các trial eval đã thấy (`560-563`).
- Dropout tắt suốt luồng (`self.eval()`, `526`).
- 2b: phiên 4 và 5 được nối thành một luồng (`bcic2b.py`, `np.concatenate(test_arrays)` theo thứ tự `EVALUATION_SESSIONS = (3, 4)`), **không reset** BN/optimizer ở ranh giới phiên. Cần ghi rõ trong bài.

## E0.7 Model selection — PASS (code), chờ xác nhận

- Checkpoint: epoch có `val_acc` cao nhất trên phiên val của các subject source (`pipeline.py:104-105`, `mode="max"`, `save_top_k=1`). Hòa điểm: Lightning chỉ thay khi tốt hơn hẳn → giữ epoch sớm nhất.
- Không bỏ subject: mọi notebook chạy `SUBJECTS='all'` hoặc dải liên tục; `seed_runs` đủ 9/9/4/54 subject mỗi seed.
- Trọng số loss Stage 1 (0.1 / 1 / 0.5 / 0.1): đặt tay theo vai trò, không tinh chỉnh.
- Tham số chung, một bộ cho mọi dataset: `configs/methods/ssm_dan.yaml` (lr 9e-4, epoch 125, IM-TTA 5 bước, lr 1e-4, cửa sổ online 8).
- Tiền xử lý OpenBMI (4–38 Hz, CAR, 100 Hz, 0–4 s) theo pipeline Ensemble-MI.

Cần tác giả xác nhận (không suy ra được từ code):
1. Zhou2016 dùng `batch_size 32, lr 1e-3, weight_decay 1e-4` (`ssm_dan.yaml`, khối `zhou2016`): được đặt trước hay chỉnh sau khi xem kết quả Zhou?
2. IM-TTA (5 bước, lr 1e-4, diversity 1.0, cửa sổ 8): có từng thử nhiều giá trị và chọn theo accuracy target không?

Nếu cả hai là "đặt trước, không chỉnh" → PASS. Nếu có chỉnh → ghi thật trong bài, hoặc chọn lại trên pseudo-target trong source.

## E0.8 Tiền xử lý — PASS có ghi chú, 1 phát hiện

- z-score: fit trên source train, áp cho mọi tập (`base.py` `_build`, `z_scale`). PASS.
- S&R augmentation: chỉ trong collate của source train (`base.py` `_source_train_dataloader`, `InterAugCollate`); OpenBMI tắt (`interaug: false`). PASS.
- Thứ tự phiên: 2a T→E, 2b `session_0..4`, Zhou `ordered_sessions` theo số trong tên phiên. PASS.
- OpenBMI: chỉ run offline có nhãn, 100 trial/phiên (`data/openbmi_cache.py:3-5`). PASS (mục B.7).
- **Ghi chú (lọc):** band-pass và resample (Braindecode/MNE, zero-phase) chạy trên bản ghi liên tục trước khi cắt trial (`data/loaders.py:50-51`, `openbmi_cache.py:111-117`). Bộ lọc không nhân quả nên mỗi trial có một phần rất nhỏ tín hiệu ngay sau nó. Không dùng nhãn, không đổi thứ tự; là thực hành chuẩn trong MI offline, nhưng với claim "online nhân quả" cần ghi một câu trong bài.
- **Phát hiện 2 (cột "Stage 1 UDA" = `no_tta_acc`):** bản đánh giá không TTA gọi `reference.adapt_to_target(test_loader)` với `im_tta_steps = 0` (`pipeline.py`, khối "same weights without IM-TTA"). Hàm này vẫn **ước lượng lại thống kê AutoDIAL target trên toàn phiên eval** (`ssm_dan.py:397-400`, `_recalibrate_target_statistics`). Vậy cột Stage 1 không thuần G1 như RMETNet: nó dùng moment đặc trưng của toàn phiên eval (không nhãn). Cách xử lý: ghi rõ trong bài (Stage 1 + target feature statistics, transductive) hoặc thêm cờ đánh giá Stage 1 với thống kê AutoDIAL từ phiên trước (đúng G1) — chỉ cần chạy lại phần đánh giá trên checkpoint có sẵn.
  **Đã sửa (code):** mỗi fold SSM-DAN giờ ghi thêm `no_tta_g1_acc` / `no_tta_g1_kappa`: cùng checkpoint, không IM-TTA, thống kê AutoDIAL target giữ nguyên running moments của phiên trước học ở Stage 1 (buffer `target_mean`/`target_var` trong checkpoint), không ước lượng gì trên phiên eval → đúng G1. `no_tta_*` giữ nguyên nghĩa cũ để so với số đã báo. Số cho các run cũ: chạy lại với `stage1_checkpoints=<thư mục checkpoints>` (không train lại).

## Việc tiếp theo

1. Notebook `E0_tests` (Kaggle, ~15–20 phút): E0.1 hoán vị nhãn, E0.4 prefix invariance, manifest + hash (E0.2), latency tách dự đoán/cập nhật (E0.5/S18), và (tùy chọn) `no_tta` với thống kê AutoDIAL từ phiên trước (E0.8 phát hiện 2).
2. Tác giả trả lời 2 câu ở E0.7.
3. Điền sheet `E0_Protocol`: cột Kết quả = PASS/FAIL ở bảng tóm tắt, cột Log = `docs/E0_audit.md#e0x` + file log của notebook.
