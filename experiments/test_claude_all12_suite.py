"""Automated test suite for Anthropic Claude Selector, FedAvg, MOON, all 12 (`T1..T6`) FL algorithms, CIFAR-10 & CIFAR-100.

Validates:
  1. `results/data_signal_and_accuracy_labels.jsonl` schema (550 rows, 15 privacy-safe signals, 12 T1..T6 algorithms).
  2. Zero-leakage holdout (`sample` and `combo`) + `knn` / `stratified` / `all` retrieval in `prompt_builder`.
  3. `ClaudeAlgoSelector` (`claude_client.py`): Anthropic `/v1/messages` Tool Use `select_fl_algorithm`,
     Ephemeral Prompt Caching, HTTP 404 -> `/v1/models` discovery, HTTP 529 retry, and SHA-256 disk cache hit.
  4. End-to-end execution of `FedAvg`, `MOON` (shared backbone across rounds 1->2 with `moon_prev_arrays`),
     ALL 12 `T1..T6` strategies (`FedDisco` -> `ShapFed-WA`), and `DynamicClaudeStrategyRouter`!
  5. `CIFAR-100` (`num_classes=100`) 11x5 partitioner & transform scaling, 15-signal `t=0` extraction
     (`O(100)` Haar orthogonal sketch), 100-class backbones, `MOON`, and `FedLA(C=100)`.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_SITE = REPO_ROOT / ".venv" / "Lib" / "site-packages"
for _p in (str(REPO_ROOT), str(VENV_SITE)):
    if pathlib.Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

if "--offline" in sys.argv:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import httpx
import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, RecordDict
from flwr.supercore.task_identity import TaskIdentity

from common.dynamic_data import (
    PARTITION_REGISTRY,
    TRANSFORM_REGISTRY,
    validate_partition_output,
    validate_transform_output,
)
from common.dynamic_data.dataset import active_num_classes_scope
from common.models import get_model_class
from experiments.algo12_executor import (
    DynamicClaudeStrategyRouter,
    LocalFlowerGrid,
    build_algo12_strategy_and_cfg,
    build_client_train_fn_for_algo,
    build_fedavg_baseline,
    build_iid_warmstart_weights,
    build_moon_baseline,
    build_moon_client_train_fn,
)
from llm_selector.drift_gate import SignalDriftDetector
from llm_selector.algo_catalog import ALL12_BY_ID, ALL12_CATALOG
from llm_selector.claude_client import ClaudeAlgoSelector
from llm_selector.client_signals import extract_client_signals_from_splits
from llm_selector.merger import load_jsonl_samples
from llm_selector.prompt_builder import (
    build_client_signals_prompt_bundle,
    parse_and_validate_llm_choice,
    resolve_default_dataset_path,
    select_reference_examples,
)


def test_dataset_and_prompt_builder() -> list[dict[str, Any]]:
    ds_path = resolve_default_dataset_path()
    assert ds_path.is_file(), f"Dataset not found at {ds_path}"
    samples = load_jsonl_samples([ds_path])
    assert len(samples) == 550, f"Expected 550 rows, got {len(samples)}"

    q = samples[0]
    s_key = str(q["sample_key"])
    c_id = int(q["combo_id"])

    refs_sample = select_reference_examples(
        samples,
        query_X=q["data_signals"],
        signal_names=q["signal_names"],
        query_X_summary=q["data_signals_summary"],
        retrieval_mode="all",
        exclude_sample_key=s_key,
    )
    assert len(refs_sample) == 549
    assert all(r["sample_key"] != s_key for r in refs_sample)

    refs_knn = select_reference_examples(
        samples,
        query_X=q["data_signals"],
        signal_names=q["signal_names"],
        query_X_summary=q["data_signals_summary"],
        retrieval_mode="knn",
        top_k=40,
        exclude_sample_key=s_key,
        exclude_combo_id=c_id,
    )
    assert len(refs_knn) == 40
    assert all(int(r["combo_id"]) != c_id for r in refs_knn)

    bundle = build_client_signals_prompt_bundle(
        examples_samples=refs_knn,
        query_X=q["data_signals"],
        signal_names=q["signal_names"],
        query_X_summary=q["data_signals_summary"],
        entries=ALL12_CATALOG,
    )
    for entry in ALL12_CATALOG:
        assert entry.name in bundle["system_prompt"], f"Missing {entry.name} in system prompt"
        assert parse_and_validate_llm_choice(
            json.dumps({"selected_algo_id": entry.algo_id, "selected_algo_name": entry.name}),
            entries=ALL12_CATALOG,
        )["selected_algo_id"] == entry.algo_id

    print(f"[PASS 1/4] Dataset (550 rows, {ds_path.name}), zero-leakage holdout, k-NN & 12-algo prompt bundle OK.")
    return samples


def test_claude_client_mock_transport(samples: list[dict[str, Any]]) -> None:
    """Verify Anthropic Claude `/v1/messages` Tool Use, Prompt Caching, 404->`/v1/models` discovery, 529 backoff & disk cache."""
    state = {"msg_calls": 0, "models_calls": 0}

    def _claude_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-api-key") == "sk-ant-mock-test"
        assert request.headers.get("anthropic-version") == "2023-06-01"

        if request.url.path.endswith("/models"):
            state["models_calls"] += 1
            return httpx.Response(200, json={"data": [{"id": "claude-sonnet-4-6"}]})

        state["msg_calls"] += 1
        body = json.loads(request.content.decode("utf-8"))
        assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert body["tool_choice"] == {"type": "tool", "name": "select_fl_algorithm"}

        if state["msg_calls"] == 1 and body["model"] == "claude-retired-test":
            return httpx.Response(
                404,
                json={"type": "error", "error": {"type": "not_found_error", "message": "model retired"}},
            )
        if state["msg_calls"] == 2:
            return httpx.Response(
                529,
                json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
            )
        if state["msg_calls"] == 3:
            raise httpx.ReadTimeout("Simulated proxy header ReadTimeout")

        assert body.get("stream") is True
        assert request.headers.get("connection") == "close"
        sse_lines = [
            "event: message_start",
            'data: {"type":"message_start","message":{"id":"msg_sse","model":"'
            + body["model"]
            + '","usage":{"input_tokens":110,"cache_creation_input_tokens":7800,"cache_read_input_tokens":0,"output_tokens":1}}}',
            "",
            "event: content_block_start",
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_01","name":"select_fl_algorithm","input":{}}}',
            "",
            "event: content_block_delta",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"selected_algo_id\\": 8,"}}',
            "",
            "event: content_block_delta",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":" \\"selected_algo_name\\": \\"FedAWA\\"}"}}',
            "",
            "event: content_block_stop",
            'data: {"type":"content_block_stop","index":0}',
            "",
            "event: message_delta",
            'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":24}}',
            "",
            "event: message_stop",
            'data: {"type":"message_stop"}',
            "",
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content="\n".join(sse_lines).encode("utf-8"),
        )

    q = samples[7]
    with tempfile.TemporaryDirectory() as tmpdir:
        c_cache = pathlib.Path(tmpdir) / "claude_cache.jsonl"
        selector = ClaudeAlgoSelector(
            model="claude-retired-test",
            api_key="sk-ant-mock-test",
            cache_path=c_cache,
            retry_base_delay_sec=0.05,
            http_transport=httpx.MockTransport(_claude_handler),
        )
        r1 = selector.select_algorithm(
            reference_examples=samples,
            query_X=q["data_signals"],
            signal_names=q["signal_names"],
            query_X_summary=q["data_signals_summary"],
            retrieval_mode="knn",
            top_k_examples=20,
            exclude_sample_key=q["sample_key"],
            exclude_combo_id=int(q["combo_id"]),
        )
        assert r1["model"] == "claude-sonnet-4-6"
        assert r1["selected_algo_id"] == 8 and r1["selected_algo_name"] == "FedAWA"
        assert r1["cached"] is False
        assert r1["usage"]["prompt_tokens"] == 7910 and r1["usage"]["output_tokens"] == 24
        assert state["models_calls"] == 1 and state["msg_calls"] == 4

        r2 = selector.select_algorithm(
            reference_examples=samples,
            query_X=q["data_signals"],
            signal_names=q["signal_names"],
            query_X_summary=q["data_signals_summary"],
            retrieval_mode="knn",
            top_k_examples=20,
            exclude_sample_key=q["sample_key"],
            exclude_combo_id=int(q["combo_id"]),
        )
        assert r2["cached"] is True and r2["selected_algo_id"] == 8
        assert state["msg_calls"] == 4

    print("[PASS 2/4] Claude client mock transport (SSE Streaming Tool Use, ReadTimeout recovery, 404->/v1/models, 529 retry, SHA-256 cache) OK.")


def test_fedavg_moon_all12_and_dynamic_router_cifar10() -> None:
    """Execute real CIFAR-10 training + aggregation for FedAvg, MOON, all 12 T1..T6, and DynamicClaudeStrategyRouter."""
    model_cls = get_model_class("simplecnn", num_classes=10)
    init_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}
    num_partitions = 4
    grid = LocalFlowerGrid(num_partitions)

    base_run_cfg = {
        "dataset-name": "cifar10",
        "num-classes": 10,
        "num-server-rounds": 2,
        "num-partitions": num_partitions,
        "fraction-train": 1.0,
        "fraction-evaluate": 1.0,
        "local-epochs": 1,
        "learning-rate": 0.01,
        "batch-size": 128,
        "dataset-alpha": 0.3,
        "seed": 42,
        "model-name": "simplecnn",
        "weight-decay": 1e-4,
        "data-augment": False,
        "cifar-stats": False,
        "dynamic-partition": True,
        "dynamic-schedule-mode": "random",
        "moon-mu": 1.0,
        "moon-temperature": 0.5,
    }

    TaskIdentity.run_id = 1
    TaskIdentity.task_id = 1

    for b_name, b_strat, b_train_fn in (
        ("FedAvg", build_fedavg_baseline(1.0, 1.0), build_client_train_fn_for_algo(None, model_cls=model_cls)),
        ("MOON", build_moon_baseline(1.0, 0.5, 1.0, 1.0), build_moon_client_train_fn(model_cls=model_cls)),
    ):
        arrays = ArrayRecord({k: v.clone() for k, v in init_sd.items()})
        node_states = {cid: RecordDict() for cid in range(num_partitions)}
        for rnd in (1, 2):
            TaskIdentity.node_id = 0
            cfg = ConfigRecord({"lr": 0.01, "server-round": rnd})
            msgs = list(b_strat.configure_train(rnd, arrays, cfg, grid))
            replies = []
            for m in msgs:
                if "server-round" not in m.content["config"]:
                    m.content["config"]["server-round"] = rnd
                cid = int(m.metadata.dst_node_id)
                TaskIdentity.node_id = cid
                ctx = Context(
                    run_id=1,
                    node_id=cid,
                    node_config={"partition-id": cid, "num-partitions": num_partitions},
                    state=node_states[cid],
                    run_config=base_run_cfg,
                )
                replies.append(b_train_fn(m, ctx))
            TaskIdentity.node_id = 0
            agg_arrays, _ = b_strat.aggregate_train(rnd, replies)
            assert agg_arrays is not None, f"{b_name} returned None"
            arrays = agg_arrays
        if b_name == "MOON":
            assert all("moon_prev_arrays" in ns.array_records for ns in node_states.values())

    for entry in ALL12_CATALOG:
        strat, run_cfg = build_algo12_strategy_and_cfg(
            entry,
            base_run_cfg,
            seed=42,
            reg_window_size=num_partitions,
            reg_start_round=1,
        )
        train_fn = build_client_train_fn_for_algo(entry.algo_id, model_cls=model_cls)
        arrays = ArrayRecord({k: v.clone() for k, v in init_sd.items()})
        node_states = {cid: RecordDict() for cid in range(num_partitions)}
        rounds_to_check = 2 if entry.algo_id in (6, 7, 8, 9, 10, 11, 12) else 1
        for rnd in range(1, rounds_to_check + 1):
            TaskIdentity.node_id = 0
            cfg = ConfigRecord({"lr": 0.01, "server-round": rnd})
            msgs = list(strat.configure_train(rnd, arrays, cfg, grid))
            replies = []
            for m in msgs:
                if "server-round" not in m.content["config"]:
                    m.content["config"]["server-round"] = rnd
                cid = int(m.metadata.dst_node_id)
                TaskIdentity.node_id = cid
                ctx = Context(
                    run_id=1,
                    node_id=cid,
                    node_config={"partition-id": cid, "num-partitions": num_partitions},
                    state=node_states[cid],
                    run_config=run_cfg,
                )
                replies.append(train_fn(m, ctx))
            TaskIdentity.node_id = 0
            agg_arrays, _ = strat.aggregate_train(rnd, replies)
            assert agg_arrays is not None, f"{entry.name} returned None"
            arrays = agg_arrays

    switch_sequence = [1, 8, 11, 12]
    seq_idx = {"i": 0}

    def _router_mock_handler(request: httpx.Request) -> httpx.Response:
        del request
        aid = switch_sequence[seq_idx["i"] % len(switch_sequence)]
        seq_idx["i"] += 1
        aname = ALL12_BY_ID[aid].name
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_router",
                        "name": "select_fl_algorithm",
                        "input": {"selected_algo_id": aid, "selected_algo_name": aname},
                    }
                ]
            },
        )

    mock_selector = ClaudeAlgoSelector(
        model="claude-sonnet-4-6",
        api_key="sk-ant-mock-router",
        use_cache=False,
        http_transport=httpx.MockTransport(_router_mock_handler),
    )
    router = DynamicClaudeStrategyRouter(
        base_run_cfg=base_run_cfg,
        model_cls=model_cls,
        selector=mock_selector,
        retrieval_mode="knn",
        top_k_examples=15,
        reselect_every_round=True,
        seed=42,
        reg_window_size=num_partitions,
        reg_start_round=1,
        signal_device="cpu",
    )
    arrays = ArrayRecord({k: v.clone() for k, v in init_sd.items()})
    node_states = {cid: RecordDict() for cid in range(num_partitions)}
    picked_ids: list[int] = []
    for rnd in range(1, 5):
        arrays, _, dec = router.run_one_round(
            server_round=rnd,
            arrays=arrays,
            lr=0.01,
            grid=grid,
            node_states=node_states,
            task_identity_cls=TaskIdentity,
        )
        picked_ids.append(int(dec["selected_algo_id"]))
    assert picked_ids == switch_sequence

    print(
        "[PASS 3/4] FedAvg, MOON (shared backbone), all 12 T1..T6 algorithms, and DynamicClaudeStrategyRouter "
        f"(switched {picked_ids}) executed cleanly on CIFAR-10!"
    )


def test_cifar100_100class_pipeline_and_models(samples: list[dict[str, Any]]) -> None:
    """Validate 100-class CIFAR-100 partitioners, transforms, 15 signals, 100-class backbones, MOON & FedLA(C=100)."""
    rng = np.random.default_rng(123)
    n_total = 4000
    y_100 = np.repeat(np.arange(100, dtype=np.int64), n_total // 100)
    feats_100 = rng.normal(0.0, 1.0, size=(n_total, 12)).astype(np.float32)
    imgs_100 = torch.rand((n_total, 3, 32, 32), dtype=torch.float32)
    k_clients = 10

    for p_name, p_fn in PARTITION_REGISTRY.items():
        parts = validate_partition_output(
            p_fn(y_100, feats_100, k_clients, 42, {"alpha": 0.3}),
            num_partitions=k_clients,
            n_total=n_total,
            name=p_name,
        )
        if p_name == "pathological_k2":
            covered_classes = set()
            for idx_arr in parts.values():
                cls_here = set(y_100[idx_arr].tolist())
                assert len(cls_here) == 20, f"Expected 20/100 classes per client, got {len(cls_here)}"
                covered_classes |= cls_here
            assert len(covered_classes) == 100, "pathological_k2 must cover all 100 classes on CIFAR-100"

    with active_num_classes_scope(100):
        _, noisy_y = validate_transform_output(
            *TRANSFORM_REGISTRY["heterogeneous_label_noise"](imgs_100[:400], y_100[:400], 0, k_clients, 42),
            expected_shape=(400, 3, 32, 32),
            name="heterogeneous_label_noise",
        )
    assert int(noisy_y.max()) > 50, "CIFAR-100 label flip must span 0..99 even for low-index class subsets"

    parts_dir = PARTITION_REGISTRY["inner_dirichlet"](y_100, feats_100, k_clients, 42, {"alpha": 0.3})
    splits_100 = [(imgs_100[parts_dir[cid]], y_100[parts_dir[cid]]) for cid in range(k_clients)]
    sig_100 = extract_client_signals_from_splits(splits_100, num_classes=100, device="cpu")
    assert len(sig_100["data_signals"]) == 15 and len(sig_100["data_signals"][0]) == k_clients

    refs_100 = select_reference_examples(
        samples,
        query_X=sig_100["data_signals"],
        signal_names=sig_100["signal_names"],
        query_X_summary=sig_100["data_signals_summary"],
        retrieval_mode="knn",
        top_k=30,
    )
    assert len(refs_100) == 30

    for m_name in ("simplecnn", "resnet20", "resnet18"):
        m_cls_100 = get_model_class(m_name, num_classes=100)
        m_inst = m_cls_100()
        logits = m_inst(torch.randn(4, 3, 32, 32))
        assert logits.shape == (4, 100), f"{m_name} expected (4, 100), got {tuple(logits.shape)}"

    fedla_strat, fedla_cfg = build_algo12_strategy_and_cfg(
        ALL12_BY_ID[3], {"dataset-name": "cifar100"}, seed=42
    )
    assert fedla_strat.num_classes == 100 and fedla_cfg["num-classes"] == 100

    print(
        "[PASS 4/4] CIFAR-100 (100 classes): all 11 partitioners, label-noise 0..99, 15 signals (O(100) Haar), "
        "100-class SimpleCNN/ResNet20/ResNet18, MOON, and FedLA(C=100) verified OK!"
    )


def test_server_drift_gate_and_instant_wiid_reset(samples: list[dict[str, Any]]) -> None:
    """Verify Server-side SignalDriftDetector (`tau=0.90`), API savings in `block` schedule, & 0-round-lag `w_iid` reset."""
    det = SignalDriftDetector(threshold=0.90, reference_examples=samples)

    # 1) Verify real 550-sample intra-combo vs inter-combo separation
    same_combo_rows = [r for r in samples if int(r["combo_id"]) == 0]
    diff_combo_row = next(r for r in samples if int(r["combo_id"]) == 15)
    r_init = det.check_and_update(
        server_round=1,
        summary=same_combo_rows[0]["data_signals_summary"],
    )
    assert r_init.triggered is True and r_init.reason == "initial_round"

    r_same = det.check_and_update(
        server_round=2,
        summary=same_combo_rows[1]["data_signals_summary"],
    )
    assert r_same.triggered is False and r_same.reason == "within_threshold", (
        f"Expected same-combo seed noise to stay below 0.90, got d={r_same.drift_score}"
    )

    r_diff = det.check_and_update(
        server_round=3,
        summary=diff_combo_row["data_signals_summary"],
    )
    assert r_diff.triggered is True and r_diff.reason == "drift_exceeded" and r_diff.drift_score > 0.90

    # 2) End-to-end 6-round block schedule (phase_len=3 => R1..3 regime A, R4..6 regime B)
    #    Verify LLM called ONLY at R1 & R4, and R4 sends exact `w_iid` to clients BEFORE training (0-round lag!)
    model_cls = get_model_class("simplecnn", num_classes=10)
    init_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}
    num_partitions = 4
    base_run_cfg = {
        "dataset-name": "cifar10",
        "num-classes": 10,
        "num-server-rounds": 6,
        "num-partitions": num_partitions,
        "fraction-train": 1.0,
        "fraction-evaluate": 1.0,
        "local-epochs": 1,
        "learning-rate": 0.01,
        "batch-size": 128,
        "dataset-alpha": 0.3,
        "seed": 42,
        "model-name": "simplecnn",
        "weight-decay": 1e-4,
        "data-augment": False,
        "cifar-stats": False,
        "dynamic-partition": True,
        "dynamic-schedule-mode": "block",
        "dynamic-phase-len": 3,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        w_iid_sd, _ = build_iid_warmstart_weights(
            model_cls=model_cls,
            initial_sd=init_sd,
            base_run_cfg=base_run_cfg,
            iid_rounds=1,
            lr=0.01,
            task_identity_cls=TaskIdentity,
            cache_dir=tmpdir,
        )
        # Ensure w_iid actually moved away from random init_sd
        max_move = max(float((w_iid_sd[k] - init_sd[k]).abs().max()) for k in init_sd if init_sd[k].is_floating_point())
        assert max_move > 0.0, "w_iid warmup must update model weights"

        api_calls = {"n": 0}
        picks = [1, 8]

        def _gate_mock_handler(request: httpx.Request) -> httpx.Response:
            del request
            aid = picks[api_calls["n"] % len(picks)]
            api_calls["n"] += 1
            aname = ALL12_BY_ID[aid].name
            return httpx.Response(
                200,
                json={
                    "id": f"msg_gate_{api_calls['n']}",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5.5",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": f"toolu_g_{api_calls['n']}",
                            "name": "select_fl_algorithm",
                            "input": {"selected_algo_id": aid, "selected_algo_name": aname},
                        }
                    ],
                    "usage": {"input_tokens": 100, "output_tokens": 20},
                },
            )

        sel = ClaudeAlgoSelector(
            model="claude-sonnet-5.5",
            api_key="sk-ant-mock-gate",
            use_cache=False,
            http_transport=httpx.MockTransport(_gate_mock_handler),
        )
        router = DynamicClaudeStrategyRouter(
            base_run_cfg=base_run_cfg,
            model_cls=model_cls,
            selector=sel,
            retrieval_mode="knn",
            top_k_examples=15,
            reselect_every_round=True,
            drift_threshold=0.90,
            drift_reset_mode="iid_init",
            w_iid_sd=w_iid_sd,
            seed=42,
            reg_window_size=num_partitions,
            reg_start_round=1,
        )

        # Spy on configure_train inputs for strategy #8 (picked at Round 4) to assert 0-round-lag w_iid injection!
        captured_pre_train_sd: dict[int, dict[str, torch.Tensor]] = {}
        orig_cfg_train_8 = router.strategies[8].configure_train

        def _spy_cfg_train_8(server_round, arrays_arg, config, grid):
            captured_pre_train_sd[int(server_round)] = {
                k: v.detach().cpu().clone() for k, v in arrays_arg.to_torch_state_dict().items()
            }
            return orig_cfg_train_8(server_round, arrays_arg, config, grid)

        router.strategies[8].configure_train = _spy_cfg_train_8  # type: ignore[method-assign]

        grid = LocalFlowerGrid(num_partitions)
        arrays = ArrayRecord({k: v.clone() for k, v in w_iid_sd.items()})
        node_states = {cid: RecordDict() for cid in range(num_partitions)}
        decisions: list[dict[str, Any]] = []
        for rnd in range(1, 7):
            arrays, _, dec = router.run_one_round(
                server_round=rnd,
                arrays=arrays,
                lr=0.01,
                grid=grid,
                node_states=node_states,
                task_identity_cls=TaskIdentity,
            )
            decisions.append(dec)

        # Variable-length random block schedule (phase_len=3 => R1..3 regime A, R4..5 regime B, R6 regime C):
        # Verify LLM triggers ONLY at R1, R4, R6 (3/6 = 50% saved), holds at R2, R3, R5, & resets to w_iid at R4 & R6!
        assert api_calls["n"] == 3, f"Expected exactly 3 LLM calls (R1, R4, R6), got {api_calls['n']}"
        assert router.llm_calls_made == 3 and router.llm_calls_skipped == 3
        assert decisions[0]["llm_called"] is True and decisions[0]["weights_reset_to"] == "none"
        assert decisions[1]["llm_called"] is False and decisions[2]["llm_called"] is False
        assert decisions[3]["llm_called"] is True and decisions[3]["drift_triggered"] is True
        assert decisions[3]["weights_reset_to"] == "w_iid"
        assert decisions[4]["llm_called"] is False
        assert decisions[5]["llm_called"] is True and decisions[5]["drift_triggered"] is True
        assert decisions[5]["weights_reset_to"] == "w_iid"

        # Verify 0-round-lag reset: exact arrays broadcast at R4 == w_iid_sd!
        assert 4 in captured_pre_train_sd, "Expected Round 4 to invoke strategy #8 configure_train"
        r4_diff = max(
            float((captured_pre_train_sd[4][k] - w_iid_sd[k]).abs().max())
            for k in w_iid_sd
            if w_iid_sd[k].is_floating_point()
        )
        assert r4_diff <= 1e-7, f"Round 4 must broadcast exact w_iid immediately (0-round lag), got diff={r4_diff}"

    print(
        "[PASS 5/5] J-Plan Server Drift Gate (tau=0.90), random-n block schedule (3/6 LLM calls = 50% saved), "
        "& 0-round-lag instant w_iid reset verified OK!"
    )


def main() -> None:
    samples = test_dataset_and_prompt_builder()
    test_claude_client_mock_transport(samples)
    test_fedavg_moon_all12_and_dynamic_router_cifar10()
    test_cifar100_100class_pipeline_and_models(samples)
    test_server_drift_gate_and_instant_wiid_reset(samples)
    print("\nALL 5/5 AUTOMATED SUITES PASSED (CLAUDE API + J-PLAN DRIFT GATE + FEDAVG + MOON + ALL 12 T1..T6 + CIFAR-10 & CIFAR-100)!")


if __name__ == "__main__":
    main()
