# Bảng Theo Dõi Trạng Thái Thuật Toán (24 Paper + 4 Baseline)

Đối chiếu toàn bộ **24 file PDF** trong thư mục `Algorithm/Algorithm-Federated Learning/` với cấu trúc thư mục `algo/`.

## 1. Tổng hợp tiến độ

| Trạng thái | Ký hiệu | Số lượng |
| :--- | :---: | :---: |
| Đã deploy code Flower | ✅ | **3 / 24** |
| Đã scaffold chuẩn + có tài liệu (`README.md`), chưa deploy code | 🚧 | **21 / 24** |
| Thuật toán nền tảng (`algo/Baseline/`) | 🧱 | **4** |

---

## 2. Chi tiết 24 thuật toán từ `Algorithm/Algorithm-Federated Learning/`

### A2 — Label & Data Distribution (`algo/A2_Label_Data_distribution/`)

| # | Thuật toán | Paper PDF | Trạng thái | Ghi chú |
| :---: | :--- | :--- | :---: | :--- |
| 1 | [FedDisco](./algo/A2_Label_Data_distribution/FedDisco/) | `FedDisco.pdf` | ✅ Đã deploy | Hiện triển khai kết hợp `FedDisco + MOON`; có thể tách thêm biến thể FedDisco thuần |
| 2 | [FedEntropy](./algo/A2_Label_Data_distribution/FedEntropy/) | `FedEntropy.pdf` | ✅ Đã deploy | Hiện triển khai `SCAFFOLD + FedEntropy` (MEJ filter + entropy weighting) |
| 3 | [FedImp](./algo/A2_Label_Data_distribution/FedImp/) | `FedImp.pdf` | 🚧 Chưa deploy | Đã có `README.md` + khung `source/` |
| 4 | [FedLA](./algo/A2_Label_Data_distribution/FedLA/) | `FedLA.pdf` | 🚧 Chưa deploy | Đã chuyển từ `Extra/` về `A2`, có `README.md` + khung `source/` |
| 5 | [FedEmerge](./algo/A2_Label_Data_distribution/FedEmerge/) | `FedEmerge.pdf` | 🚧 Chưa deploy | Thư mục mới tạo, đã viết `README.md` + khung `source/` |

### A3 — Local Model Quality (`algo/A3_Local_Model_Quality/`)

| # | Thuật toán | Paper PDF | Trạng thái | Ghi chú |
| :---: | :--- | :--- | :---: | :--- |
| 6 | [FedNolowe](./algo/A3_Local_Model_Quality/FedNolowe/) | `FedNolowe.pdf` | 🚧 Chưa deploy | Đã có `README.md` + khung `source/` |
| 7 | [FedA2W](./algo/A3_Local_Model_Quality/FedA2W/) | `FedA2W.pdf` | 🚧 Chưa deploy | Thư mục mới tạo, đã viết `README.md` + khung `source/` |
| 8 | [FedDAWA](./algo/A3_Local_Model_Quality/FedDAWA/) | `FedDAWA.pdf` | 🚧 Chưa deploy | Đã chuyển từ `Extra/` về `A3`, có `README.md` + khung `source/` |
| 9 | [FedGBE](./algo/A3_Local_Model_Quality/FedGBE/) | `FedGBE.pdf` | 🚧 Chưa deploy | Đã chuyển từ `Extra/` về `A3` (kèm `assets/`), có `README.md` + khung `source/` |
| 10 | [PMC-FL](./algo/A3_Local_Model_Quality/PMC-FL/) | `PMC-FL.pdf` | 🚧 Chưa deploy | Thư mục mới tạo, đã viết `README.md` + khung `source/` |

### A4 — Update, Gradient & Model Conflict (`algo/A4_Update_gradient_model_conflict/`)

| # | Thuật toán | Paper PDF | Trạng thái | Ghi chú |
| :---: | :--- | :--- | :---: | :--- |
| 11 | [FedAdp](./algo/A4_Update_gradient_model_conflict/FedAdp/) | `FedAdp.pdf` | ✅ Đã deploy | Đã tách `FedAdp` strategy sang `source/strategy.py` |
| 12 | [FedAAW](./algo/A4_Update_gradient_model_conflict/FedAAW/) | `FedAAW.pdf` | 🚧 Chưa deploy | Đã có `README.md` + khung `source/` |
| 13 | [FedAWA](./algo/A4_Update_gradient_model_conflict/FedAWA/) | `FedAWA.pdf` | 🚧 Chưa deploy | Đã có `README.md` + khung `source/` |
| 14 | [FedMMD](./algo/A4_Update_gradient_model_conflict/FedMMD/) | `FedMMD.pdf` | 🚧 Chưa deploy | Đã có `README.md` + khung `source/` |
| 15 | [FedAWARE](./algo/A4_Update_gradient_model_conflict/FedAWARE/) | `FedAWARE.pdf` | 🚧 Chưa deploy | Đã chuyển từ `Extra/`, viết `README.md` + khung `source/` |
| 16 | [FedCW](./algo/A4_Update_gradient_model_conflict/FedCW/) | `FedCW.pdf` | 🚧 Chưa deploy | Đã chuyển từ `Extra/FEDCW` về `A4/FedCW`, có `README.md` + khung `source/` |
| 17 | [FedMGDA+](./algo/A4_Update_gradient_model_conflict/FedMGDA+/) | `FedMGDA+.pdf` | 🚧 Chưa deploy | Đã chuyển từ `Extra/`, viết `README.md` + khung `source/` |
| 18 | [FedWAvg](./algo/A4_Update_gradient_model_conflict/FedWAvg/) | `FedWAvg1.pdf` | 🚧 Chưa deploy | Đã cập nhật `README.md` khớp với `FedWAvg1.pdf` (Aldahdooh et al., 2026) |
| 19 | [RegSimAgg](./algo/A4_Update_gradient_model_conflict/RegSimAgg/) | `RegSimAgg.pdf` | 🚧 Chưa deploy | Đã chuyển từ `Extra/` về `A4`, có `README.md` + khung `source/` |
| 20 | [SimProx](./algo/A4_Update_gradient_model_conflict/SimProx/) | `SimProx.pdf` | 🚧 Chưa deploy | Đã chuyển từ `Extra/` về `A4`, có `README.md` + khung `source/` |

### A5 — Contribution, Learned Aggregation & Server Data (`algo/A5_Contribution_Learned_Server_data/`)

| # | Thuật toán | Paper PDF | Trạng thái | Ghi chú |
| :---: | :--- | :--- | :---: | :--- |
| 21 | [FedLaw](./algo/A5_Contribution_Learned_Server_data/FedLaw/) | `FedLaw.pdf` | 🚧 Chưa deploy | Đã có `README.md` + khung `source/` |
| 22 | [pFedMARL](./algo/A5_Contribution_Learned_Server_data/pFedMARL/) | `pFedMARL.pdf` | 🚧 Chưa deploy | Đã có `README.md` + khung `source/` |
| 23 | [ShapFed-WA](./algo/A5_Contribution_Learned_Server_data/ShapFed-WA/) | `ShapFed-WA.pdf` | 🚧 Chưa deploy | Đã có `README.md` + khung `source/` |
| 24 | [FedAvi](./algo/A5_Contribution_Learned_Server_data/FedAvi/) | `FedAvi.pdf` | 🚧 Chưa deploy | Đã chuyển từ `Extra/`, viết `README.md` + khung `source/` |

---

## 3. Nhóm Baseline (`algo/Baseline/`)

| Thuật toán | Các bản triển khai | Trạng thái |
| :--- | :--- | :---: |
| `fedavg` | `Son/` (CNN 6-layer + CIFAR-10 Dirichlet) | ✅ |
| `fedprox` | `Doanh/` (đã chuẩn hóa `source/`), `Son/` | ✅ |
| `MOON` | `Doanh/` (MOON+FedDisco, chuẩn hóa `source/`), `Son/` (FedNova+MOON) | ✅ |
| `SCAFFOLD` | `Doanh/` (SCAFFOLD+FedEntropy, chuẩn hóa `source/`), `Son/` | ✅ |

---

## 4. Các thư mục thừa đã dọn dẹp

Các thư mục có trong repo/local nhưng **không thuộc** danh sách 24 paper trong `Algorithm/` đã được xóa:
- Đã xóa khỏi remote/tracking: `algo/A4_Update_gradient_model_conflict/Fed-LAA/`
- Đã xóa khỏi local (trước đây nằm trong `.gitignore`): `FedCon`, `FedAsl`, `FedLBW`, `FedCDA`, `FedDRL`, `FLTrust`, `B_LLM_Agentic_Aggregation_Orchestration`
- Đã xóa `algo/Baseline/fedavg/Doanh/` (chỉ có `.gitkeep`), `algo/Extra/` (đã phân loại lại về `A2`–`A5`), tất cả `.gitkeep`, file `LICENSE` rỗng và file `*.pyc` từng bị track nhầm.
