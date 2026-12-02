# Bảng Theo Dõi Thuật Toán Được Chọn (12 Selected + 5 Baseline = 17 Thuật Toán)

Danh sách được lọc và phân loại theo **6 không gian tín hiệu (Trục T1–T6)** từ [final-algorithm.html](./final-algorithm.html) (loại bỏ toàn bộ thuật toán dư thừa, hạn chế, dự phòng và RL).

## 1. Tổng hợp tiến độ

| Nhóm | Số thuật toán | Đã deploy code (`✅`) | Chưa deploy (`🚧`) |
| :--- | :---: | :---: | :---: |
| 6 Trục Tín hiệu (`T1`–`T6`, các thuật toán `CHỌN`) | **12** | **12** | **0** |
| Đường cơ sở (`Baseline`: `fedavg`, `FedAdp`, `fedprox`, `SCAFFOLD`, `MOON`) | **5** | **5** | **0** |
| **Tổng toàn repo** | **17** | **17** | **0** |

---

## 2. Chi tiết 12 Thuật Toán Được Chọn theo 6 Trục Tín Hiệu

| Ưu tiên | Trục tín hiệu | Thuật toán | Quyết định | Trạng thái | Tín hiệu chính & Ghi chú |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | `T4_Update_Gradient_Alignment` | [FedAWARE](./algo/T4_Update_Gradient_Alignment/FedAWARE/) | `CHỌN` | ✅ | Moving-averaged local updates $m_i^t$ (Stateful) + Frank-Wolfe min-norm |
| 2 | `T3_Pre_Update_Gradient` | [FedAAW](./algo/T3_Pre_Update_Gradient/FedAAW/) | `CHỌN` | ✅ | Bình phương chuẩn gradient toàn phần trước local SGD tích lũy $R_k^t$ + KKT Softmax |
| 3 | `T4_Update_Gradient_Alignment` | [FedAWA](./algo/T4_Update_Gradient_Alignment/FedAWA/) | `CHỌN` | ✅ | Vectơ cập nhật client $\tau_k^t$ & tối ưu $\lambda$ trực tiếp (Stateless, không proxy) |
| 4 | `T2_Loss_Based` | [FedGBE](./algo/T2_Loss_Based/FedGBE/) | `CHỌN` | ✅ | Moment gốc bậc 2 nội bộ client $(\mathbb{E}_P[L^2], \mathbb{V}_P[L^2])$ $\to$ cận Hellinger $\eta_j^t$ |
| 5 | `T1_Data_Label_Distribution` | [FedDisco](./algo/T1_Data_Label_Distribution/FedDisco/) | `CHỌN` | ✅ | Độ lệch $d_k$ tới đích $T$ + cỡ mẫu $n_k$. *Lưu ý benchmark: tắt `moon-mu = 0.0`* |
| 6 | `T1_Data_Label_Distribution` | [FedImp](./algo/T1_Data_Label_Distribution/FedImp/) | `CHỌN` | ✅ | Shannon Entropy chuẩn hóa $S_i$ + cỡ mẫu qua Softmax nhiệt độ $\tau$ |
| 7 | `T6_Last_Layer_Geometry` | [ShapFed-WA](./algo/T6_Last_Layer_Geometry/ShapFed-WA/) | `CHỌN` | ✅ | Class-Specific Shapley Values (CSSV) từ `fc3.weight` $\to$ trọng số $\tilde{\gamma}_i$ |
| 8 | `T4_Update_Gradient_Alignment` | [FedMGDA+](./algo/T4_Update_Gradient_Alignment/FedMGDA+/) | `CHỌN — CHUYÊN BIỆT` | ✅ | Pseudo-gradient chuẩn hóa đơn vị $\bar{g}_i$ + MOO Pareto QP ràng buộc $\epsilon$ |
| 9 | `T1_Data_Label_Distribution` | [FedLA](./algo/T1_Data_Label_Distribution/FedLA/) | `CHỌN — CHUYÊN BIỆT` | ✅ | Tỷ trọng mẫu trên từng nhãn $W(c_i, l_j) = S(c_i, l_j)/S(l_j)$, bảo vệ lớp hiếm |
| 10 | `T5_Parameter_Cloud` | [RegSimAgg](./algo/T5_Parameter_Cloud/RegSimAgg/) | `CHỌN — CHUYÊN BIỆT` | ✅ | Khoảng cách $L_1$ tới tâm đám mây + cỡ mẫu + điều chuẩn sau vòng 10 (*Consensus*) |
| 11 | `T2_Loss_Based` | [FedA2W](./algo/T2_Loss_Based/FedA2W/) | `CHỌN — CHUYÊN BIỆT` | ✅ | Độ lệch `skewness` phân phối loss liên client & cắt 2 đuôi quanh Mean/Median |
| 12 | `T5_Parameter_Cloud` | [FedCW](./algo/T5_Parameter_Cloud/FedCW/) | `CHỌN — CHUYÊN BIỆT` | ✅ | Khoảng cách Euclid $d_k = \|w - w_k\|_2$ với $n_k e^{+\beta d_k}$ ($\beta > 0$, *Exploration*) |

---

## 3. Nhóm Đường Cơ Sở (`algo/Baseline/`)

| Thuật toán | Vai trò trong thực nghiệm | Trạng thái | Ghi chú kỹ thuật |
| :--- | :--- | :---: | :--- |
| [fedavg](./algo/Baseline/fedavg/) | Đường cơ sở gộp chuẩn ($p_k = n_k / N$) | ✅ | `Son/` |
| [FedAdp](./algo/Baseline/FedAdp/) | Tham chiếu gộp thích nghi (`CHỌN — ĐƯỜNG CƠ SỞ`) | ✅ | Đã vá lỗi dùng bộ đếm vòng tham gia thực tế $c_i$ thay cho `server_round` |
| [fedprox](./algo/Baseline/fedprox/) | Kiểm soát tối ưu cục bộ (Proximal term) | ✅ | `Doanh/` & `Son/` |
| [SCAFFOLD](./algo/Baseline/SCAFFOLD/) | Kiểm soát giảm phương sai (Control variates) | ✅ | `Doanh/` & `Son/` |
| [MOON](./algo/Baseline/MOON/) | Kiểm soát học biểu diễn (Contrastive loss) | ✅ | `Doanh/` & `Son/` |

---

## 4. Thuật toán đã loại bỏ theo [final-algorithm.html](./final-algorithm.html)

- **Bị loại do dư thừa / giá trị hạn chế (5):** `FedEntropy`, `FedEmerge`, `SimProx`, `FedDAWA`, `FedMMD`
- **Thuộc danh sách Dự phòng — chưa đưa vào bộ chạy chính (4):** `FedNolowe`, `PMC-FL`, `FedWAvg`, `FedLaw`
- **Không có trong danh sách chọn / thuộc RL (2):** `pFedMARL` (RL), `FedAvi` (MAB)
