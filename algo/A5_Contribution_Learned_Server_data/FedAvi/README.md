# FedAvi: Adaptive Client Selection & Reward-Based Model Aggregation

> **Trạng thái:** 🚧 Scaffolded (Chưa deploy code) | **Nhóm:** `A5_Contribution_Learned_Server_data` | **Paper PDF:** `Algorithm/Algorithm-Federated Learning/FedAvi.pdf`

> **Nguồn tham khảo:** *Adaptive client selection and model aggregation for heterogeneous federated learning* (Rui Zhai, Haozhe Jin, Wei Gong, Ke Lu, Yanhong Liu, Yalin Song, & Junyang Yu, *Multimedia Systems*, 2024, 30:211).

---

## 1. Ý tưởng cốt lõi & Vấn đề giải quyết

Nhiều phương pháp chọn client chỉ xét yếu tố cục bộ (loss, dung lượng) hoặc chỉ xét tương quan toàn cục giữa các client. Bài báo **FedAvi** đề xuất kết hợp:
1. **Chọn client dựa trên Multi-Armed Bandit (UCB):** Tổng hợp điểm thưởng $R_i$ từ **đóng góp cục bộ ($Con_i$)** và **tương quan gradient giữa các client ($Cor_i$)**.
2. **Tổng hợp mô hình thích ứng theo Reward:** Chuẩn hóa điểm thưởng $R_i$ của các client được chọn để gán trọng số tổng hợp $\lambda_{\text{tune}}^{(i)}$, giảm tác động tiêu cực khi MAB thăm dò (exploration).

---

## 2. Công thức & Các bước thực hiện

1. **Đánh giá tương quan gradient & đóng góp cục bộ:**

$$
Cor_i = \sum_{j \in \mathcal{C} \setminus \{C_i\}} \|\nabla F_i(w_i^{(t)}) - \nabla F_j(w_j^{(t)})\|_2^2
$$

$$
Con_i = \sqrt{|\mathcal{D}_i| \cdot \left|\frac{l_i}{l_{\text{total}}}\right| \sum_{b \in \mathcal{D}_i} \text{loss}(w_i^{(t)}, b)^2}
$$

2. **Tính Reward & Điểm UCB để chọn tập client $S_t$:**

$$
R_i = \alpha \cdot Con_i - \beta \cdot Cor_i \quad (\alpha + \beta = 1), \qquad U_i = \mu_i + \sqrt{\frac{\eta \cdot \log(\sum N_{\text{total}})}{N_i + 1}}
$$

trong đó $\mu_i$ là giá trị $R_i$ được min-max normalize trên toàn bộ tập client $\mathcal{C}$.

3. **Chuẩn hóa trọng số tổng hợp từ Reward của $S_t$:**

$$
\lambda_i = \frac{R_i - \min_{j \in S_t} R_j}{\max_{j \in S_t} R_j - \min_{j \in S_t} R_j}, \qquad \hat{\lambda}_i = \frac{\lambda_i + \text{mean}(\sum \lambda_i)}{\sum(\lambda_i + \text{mean}(\sum \lambda_i))}, \qquad \lambda_{\text{tune}}^{(i)} = \sqrt[n]{\hat{\lambda}_i}
$$

*(Lưu ý chuẩn hóa lại $\lambda_{\text{tune}}^{(i)}$ về tổng = 1 trước khi lấy trung bình có trọng số $w_{\text{global}}^t = \sum_{i \in S_t} \lambda_{\text{tune}}^{(i)} w_i^t$.)*

---

## 3. Cấu trúc triển khai (`source/`)

```text
FedAvi/
├── pyproject.toml
├── README.md
└── source/
    ├── __init__.py
    ├── client_app.py     # TODO: Gửi |D_i|, số lớp |l_i|, sum_batch_loss_sq và update/gradient
    ├── server_app.py
    ├── strategy.py       # TODO: Probe round + tính Cor_i, Con_i, R_i, UCB U_i chọn client + lambda_tune
    └── task.py
```
