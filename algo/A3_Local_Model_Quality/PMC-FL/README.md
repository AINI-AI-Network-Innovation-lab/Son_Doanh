# PMC-FL: Prioritized Multi-Criteria Federated Learning

> **Trạng thái:** 🚧 Scaffolded (Chưa deploy code) | **Nhóm:** `A3_Local_Model_Quality` | **Paper PDF:** `Algorithm/Algorithm-Federated Learning/PMC-FL.pdf`

> **Nguồn tham khảo:** *Prioritized Multi-Criteria Federated Learning* (Vito Walter Anelli, Yashar Deldjoo, Tommaso Di Noia, & Antonio Ferrara, 2020, arXiv:2007.08893v1).

---

## 1. Ý tưởng cốt lõi & Vấn đề giải quyết

FedAvg chỉ dựa vào một tiêu chí định lượng duy nhất là kích thước tập dữ liệu ($DS$). **PMC-FL** đề xuất tổng hợp mô hình dựa trên một **tập tiêu chí chất lượng đa chiều** $\mathcal{C} = \{C_{(1)}, \dots, C_{(m)}\}$ được sắp xếp theo thứ tự ưu tiên, sao cho sự thiếu hụt ở tiêu chí ưu tiên cao không thể được bù đắp hoàn toàn bởi tiêu chí ưu tiên thấp.

---

## 2. Công thức & Các bước thực hiện

### Bước 1 — Tính & Chuẩn hóa các tiêu chí cục bộ ($c_{i,a} \in [0, 1]$)
Ví dụ trên bài toán phân loại ảnh (MNIST / CIFAR-10):
- **Dataset Size ($DS$):** $c_{1,a} = |\mathcal{D}_a| / \sum_{i \in \mathcal{A}^-} |\mathcal{D}_i|$
- **Label Diversity ($LD$):** $c_{2,a} = \delta(\mathcal{D}_a) / \sum_{i \in \mathcal{A}^-} \delta(\mathcal{D}_i)$ (số nhãn khác nhau tại client $a$)
- **Model Divergence ($MW$):** $\varphi_a = \frac{1}{\sqrt{\|\Theta - \Theta_a\|_2 + 1}}$, chuẩn hóa $c_{3,a} = \varphi_a / \sum_{i \in \mathcal{A}^-} \varphi_i$

### Bước 2 — Hàm điểm đa tiêu chí theo thứ tự ưu tiên (Priority-based Score Function)
Với thứ tự ưu tiên từ $C_{(1)}$ đến $C_{(m)}$:

$$
f_m(\mathbf{c}_a) = \sum_{i=1}^{m} \prod_{j=1}^{i} c_{(j),a}
$$

### Bước 3 — Chuẩn hóa trọng số tổng hợp

$$
w_a = \frac{f_m(\mathbf{c}_a)}{\sum_{x \in \mathcal{A}^-} f_m(\mathbf{c}_x)}, \qquad \Theta \leftarrow \sum_{a \in \mathcal{A}^-} w_a \Theta_a
$$

---

## 3. Cấu trúc triển khai (`source/`)

```text
PMC-FL/
├── pyproject.toml
├── README.md
└── source/
    ├── __init__.py
    ├── client_app.py     # TODO: Gửi kích thước dữ liệu & số lượng nhãn cục bộ
    ├── server_app.py
    ├── strategy.py       # TODO: Tính DS, LD, MW, chuẩn hóa và áp dụng f_m(c) theo priority order
    └── task.py
```
