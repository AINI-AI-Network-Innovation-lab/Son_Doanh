"""Prompt-phase builder and JSON output validator per `thuật toán.txt`."""

from __future__ import annotations

import json
import re
from typing import Any

from llm_selector.algo_catalog import ALGO_CATALOG, AlgoEntry, get_algo_index_map


def _round_nested(values: list[list[float]], digits: int = 4) -> list[list[float]]:
    return [[round(float(x), digits) for x in row] for row in values]


def format_example_ya(
    sample: dict[str, Any],
    round_digits: int = 4,
    include_per_client_a: bool = False,
) -> dict[str, Any]:
    """Compact `[Y | A]` representation for embedding up to 550 examples inside System Prompt."""
    item: dict[str, Any] = {
        "Y": _round_nested(sample["Y"], digits=round_digits),
        "A": [round(float(a), round_digits) for a in sample["A_mean"]],
        "best_algo_id": int(sample["best_algo_id"]),
    }
    if include_per_client_a and "A_per_client" in sample:
        item["A_per_client"] = _round_nested(sample["A_per_client"], digits=round_digits)
    return item


def build_system_prompt(
    examples_samples: list[dict[str, Any]],
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
    include_per_client_a: bool = False,
) -> str:
    """Build the complete System Prompt following lines 28-37 of `thuật toán.txt`."""
    algos = entries if entries is not None else ALGO_CATALOG
    m_algos = len(algos)

    algo_lines: list[str] = []
    for e in algos:
        algo_lines.append(
            f"- Chỉ số {e.algo_id}: {e.name} (Nhóm {e.group})\n"
            f"  + Tín hiệu hàng Y_{e.algo_id} ({e.signal_key}): {e.signal_desc_vi}\n"
            f"  + Cơ chế tổng hợp: {e.mechanism_desc_vi}"
        )
    algo_block = "\n".join(algo_lines)

    formatted_examples = [
        json.dumps(
            format_example_ya(
                s, round_digits=round_digits, include_per_client_a=include_per_client_a
            ),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for s in examples_samples
    ]
    examples_block = "\n".join(formatted_examples) if formatted_examples else "(Chưa nạp mẫu [Y|A])"

    input_schema = {
        "num_clients": "Số nguyên dương k — tổng số client tham gia huấn luyện.",
        "algo_index_map": (
            f"Từ điển ánh xạ chỉ số chuỗi '1'..'{m_algos}' sang tên thuật toán tương ứng."
        ),
        "Y": (
            f"Ma trận số thực kích thước {m_algos} x k (danh sách {m_algos} vector k chiều "
            f"[Y_1, ..., Y_{m_algos}]), ghi nhận tín hiệu của k client ở cuối vòng đầu tiên."
        ),
    }
    output_schema = {
        "selected_algo_id": f"Số nguyên duy nhất trong đoạn [1, {m_algos}] chỉ định thuật toán tổng hợp được chọn.",
        "selected_algo_name": "Chuỗi tên chính xác của thuật toán tương ứng với selected_algo_id trong algo_index_map.",
    }

    return (
        "# 1. VAI TRÒ, PHẠM VI VÀ NHIỆM VỤ\n"
        "- Vai trò: Bạn là bộ điều phối lựa chọn thuật toán tổng hợp mô hình toàn cục (Global Aggregation Selector) "
        "trong hệ thống Học liên kết (Federated Learning) dưới dữ liệu Non-IID.\n"
        f"- Phạm vi: Chỉ lựa chọn đúng 1 thuật toán tổng hợp từ danh sách {m_algos} thuật toán được đánh chỉ số "
        f"từ 1 đến {m_algos} bên dưới, dựa duy nhất trên ma trận tín hiệu Y thu ở cuối vòng giao tiếp đầu tiên.\n"
        "- Nhiệm vụ: Chọn phương pháp tổng hợp tạo ra mô hình toàn cục đạt độ chính xác trung bình trên tất cả k client "
        "cao nhất cho phân phối dữ liệu đang xét (lưu ý thuật toán tốt nhất riêng lẻ trên từng client có thể khác nhau, "
        "nhưng mục tiêu toàn cục là cực đại hóa trung bình accuracy của toàn bộ k client).\n\n"
        f"# 2. DANH MỤC {m_algos} THUẬT TOÁN TỔNG HỢP VÀ CHỈ SỐ\n"
        f"{algo_block}\n\n"
        "# 3. QUY TẮC SUY LUẬN VÀ XUẤT KẾT QUẢ\n"
        "1. Phân tích đồng thời độ phân tán giữa k client trên từng hàng tín hiệu Y_m: nhóm phân phối nhãn (Y_1..Y_3), "
        "nhóm hàm mất mát và nhiễu nhãn/quá khớp (Y_4..Y_5), chuẩn gradient trước cập nhật (Y_6), chuẩn và góc căn chỉnh "
        "độ dời sau cập nhật (Y_7..Y_9), khoảng cách đám mây tham số (Y_10..Y_11), và tương đồng cosine lớp phân loại cuối (Y_12).\n"
        "2. Đối chiếu cấu trúc tương quan của ma trận Y cần dự đoán với các mẫu thực nghiệm [Y | A] trong Phần 4 để ước lượng "
        "thuật toán cho trung bình accuracy trên tất cả k client cao nhất.\n"
        "3. Đầu ra bắt buộc là DUY NHẤT 1 đối tượng JSON hợp lệ khớp đúng định nghĩa đầu ra ở Phần 5. Không viết markdown "
        "giải thích, không thêm bất kỳ ký tự hay lời dẫn nào ngoài đối tượng JSON đó.\n\n"
        f"# 4. TẬP VÍ DỤ THỰC NGHIỆM ({len(examples_samples)} BỘ [Y | A])\n"
        "Chú thích ký hiệu trong mỗi dòng JSON mẫu bên dưới:\n"
        f"- `Y`: Ma trận tín hiệu kích thước {m_algos} x k ghi nhận ở cuối vòng đầu tiên, Y = [Y_1, ..., Y_{m_algos}]. "
        "Hàng thứ m (chỉ số mảng m - 1) là vector tín hiệu k chiều của k client tương ứng với thuật toán có chỉ số m.\n"
        f"- `A`: Vector kết quả kích thước {m_algos} chiều, A = [A_1, ..., A_{m_algos}]. Phần tử A_m là độ chính xác trung bình "
        "trên toàn bộ k client của thuật toán chỉ số m (ghi nhận sau khi dừng sớm với điều kiện trung bình accuracy không tăng "
        "sau 5 vòng liên tiếp).\n"
        "- `best_algo_id`: Chỉ số thuật toán (1.."
        f"{m_algos}) đạt giá trị cực đại trong vector A trên bộ dữ liệu đó.\n\n"
        "Danh sách mẫu [Y | A] (mỗi dòng là 1 mẫu thực nghiệm):\n"
        f"{examples_block}\n\n"
        "# 5. ĐỊNH NGHĨA CẤU TRÚC JSON ĐẦU VÀO VÀ ĐẦU RA\n"
        "## 5.1. Cấu trúc JSON đầu vào (Context):\n"
        f"{json.dumps(input_schema, ensure_ascii=False, indent=2)}\n\n"
        "## 5.2. Cấu trúc JSON đầu ra duy nhất (bắt buộc):\n"
        f"{json.dumps(output_schema, ensure_ascii=False, indent=2)}\n"
        'Ví dụ định dạng trả về hợp lệ: {"selected_algo_id": 5, "selected_algo_name": "FedA2W"}\n'
    )


def build_context_payload(
    query_Y: list[list[float]],
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
) -> dict[str, Any]:
    """Build the JSON context object containing the target signal matrix `Y`."""
    algos = entries if entries is not None else ALGO_CATALOG
    if len(query_Y) != len(algos):
        raise ValueError(
            f"query_Y must have {len(algos)} rows matching catalog entries, got {len(query_Y)}"
        )
    k_clients = len(query_Y[0]) if query_Y else 0
    for r_idx, row in enumerate(query_Y):
        if len(row) != k_clients:
            raise ValueError(f"Row {r_idx} of query_Y has length {len(row)} != {k_clients}")

    return {
        "num_clients": int(k_clients),
        "algo_index_map": get_algo_index_map(algos),
        "Y": _round_nested(query_Y, digits=round_digits),
    }


def build_prompt_bundle(
    examples_samples: list[dict[str, Any]],
    query_Y: list[list[float]],
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
    include_per_client_a: bool = False,
) -> dict[str, Any]:
    """Return `{'system_prompt', 'context', 'context_json_str', 'messages'}` ready for any LLM API."""
    sys_prompt = build_system_prompt(
        examples_samples=examples_samples,
        entries=entries,
        round_digits=round_digits,
        include_per_client_a=include_per_client_a,
    )
    ctx_obj = build_context_payload(query_Y=query_Y, entries=entries, round_digits=round_digits)
    ctx_json_str = json.dumps(ctx_obj, ensure_ascii=False, indent=2)
    return {
        "system_prompt": sys_prompt,
        "context": ctx_obj,
        "context_json_str": ctx_json_str,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": ctx_json_str},
        ],
    }


def parse_and_validate_llm_choice(
    raw_response: str,
    entries: list[AlgoEntry] | None = None,
) -> dict[str, Any]:
    """Parse and strictly validate the single JSON output returned by the LLM."""
    algos = entries if entries is not None else ALGO_CATALOG
    id_to_name = {e.algo_id: e.name for e in algos}

    cleaned = raw_response.strip()
    fence_match = re.fullmatch(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM output must be a single JSON object")
    if "selected_algo_id" not in parsed or "selected_algo_name" not in parsed:
        raise KeyError("LLM JSON must contain 'selected_algo_id' and 'selected_algo_name'")

    algo_id = int(parsed["selected_algo_id"])
    if algo_id not in id_to_name:
        raise ValueError(f"selected_algo_id={algo_id} not in valid range {sorted(id_to_name)}")

    expected_name = id_to_name[algo_id]
    given_name = str(parsed["selected_algo_name"]).strip()
    if given_name.lower() != expected_name.lower():
        raise ValueError(
            f"selected_algo_name '{given_name}' does not match id {algo_id} ('{expected_name}')"
        )
    return {"selected_algo_id": algo_id, "selected_algo_name": expected_name}
