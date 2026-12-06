"""端到端行为测试（ASGI 进程内，无需启动端口）。

覆盖：
1. 多泵合批、同泵按序推进、预测确定且非负
2. 缺号缓冲 -> 补报后续算
3. 迟到旧批次（重复/同序号异内容）不能复活或覆盖预测
4. 推理中更正：旧预测立即停供、按新读数续算、同批其他泵不受影响
5. 并发交错（in-flight）下更正与迟到批次的安全性
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app
from app.rnn import MODEL
from app.schemas import SegmentIn
import app.store as store_module


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def _seg(pump: str, seq: int, value: float, n: int = 4) -> dict:
    return {"pump_id": pump, "seq": seq, "readings": [value] * n}


def _post_segments(client: TestClient, items: list[dict], batch_id: str | None = None):
    payload = {"segments": items}
    if batch_id:
        payload["batch_id"] = batch_id
    return client.post("/segments", json=payload)


def test_health_and_docs(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    docs = client.get("/docs")
    assert docs.status_code == 200
    openapi = client.get("/openapi.json").json()
    assert {"/segments", "/corrections", "/predictions/{pump_id}", "/missing/{pump_id}"} <= set(
        openapi["paths"]
    )


def test_batch_two_pumps_and_ordered_state(client: TestClient) -> None:
    r = _post_segments(
        client,
        [_seg("A", 1, 0.1), _seg("B", 1, 0.9)],
        batch_id="b1",
    )
    assert r.status_code == 200
    results = {(x["pump_id"], x["seq"]): x for x in r.json()["results"]}
    assert results[("A", 1)]["status"] == "applied"
    assert results[("B", 1)]["status"] == "applied"
    assert results[("A", 1)]["prediction"] is not None
    assert results[("A", 1)]["prediction"] >= 0

    # 模型确定性：同样的输入序列 -> 同样的预测
    preds_a = client.get("/predictions/A").json()
    preds_b = client.get("/predictions/B").json()
    assert len(preds_a) == len(preds_b) == 1
    assert preds_a[0]["base_seq"] == 1 and preds_a[0]["target_seq"] == 2
    assert preds_a[0]["amplitude"] != preds_b[0]["amplitude"]

    # 第二段入模后状态继续推进，预测追加而非覆盖
    r = _post_segments(client, [_seg("A", 2, 0.2)])
    assert r.json()["results"][0]["status"] == "applied"
    preds_a = client.get("/predictions/A").json()
    assert [p["base_seq"] for p in preds_a] == [1, 2]
    assert preds_a[1]["model_version"] > preds_a[0]["model_version"]

    # 与直接用模型手算的结果一致
    h = MODEL.initial_state()
    h, p1 = MODEL.step(h, [0.1] * 4)
    _, p2 = MODEL.step(h, [0.2] * 4)
    assert preds_a[0]["amplitude"] == pytest.approx(p1)
    assert preds_a[1]["amplitude"] == pytest.approx(p2)


def test_gap_buffers_and_backfill_resumes(client: TestClient) -> None:
    # 先到 1、3，缺 2
    r = _post_segments(client, [_seg("P", 1, 0.1), _seg("P", 3, 0.3)], "gap-1")
    statuses = {x["seq"]: x["status"] for x in r.json()["results"]}
    assert statuses[1] == "applied"
    assert statuses[3] == "buffered"

    missing = client.get("/missing/P").json()
    assert missing["next_expected_seq"] == 2
    assert missing["missing_seqs"] == [2]
    assert missing["buffered_seqs"] == [3]
    assert missing["waiting"] is True

    # 只有基于第 1 段的预测，第 3 段未入模
    preds = client.get("/predictions/P").json()
    assert [p["base_seq"] for p in preds] == [1]

    # 补报第 2 段：2、3 连续续算
    r = _post_segments(client, [_seg("P", 2, 0.2)], "backfill")
    item = r.json()["results"][0]
    assert item["status"] == "applied"
    preds = client.get("/predictions/P").json()
    assert [p["base_seq"] for p in preds] == [1, 2, 3]

    missing = client.get("/missing/P").json()
    assert missing["waiting"] is False
    assert missing["missing_seqs"] == []
    assert missing["buffered_seqs"] == []


def test_late_old_batch_cannot_revive_or_duplicate(client: TestClient) -> None:
    _post_segments(client, [_seg("L", 1, 0.1), _seg("L", 2, 0.2)], "orig")
    before = client.get("/predictions/L").json()

    # 迟到的完全相同批次：幂等 duplicate，预测不变
    r = _post_segments(client, [_seg("L", 1, 0.1), _seg("L", 2, 0.2)], "late-dup")
    assert all(x["status"] == "duplicate" for x in r.json()["results"])
    after = client.get("/predictions/L").json()
    assert before == after

    # 迟到的同序号异内容批次：stale 拒绝，旧预测原样保留，不产生新预测
    r = _post_segments(client, [_seg("L", 2, 0.99)], "late-diff")
    item = r.json()["results"][0]
    assert item["status"] == "stale"
    assert item["prediction"] is None
    assert client.get("/predictions/L").json() == before


def test_correction_invalidates_and_replays_other_pump_unaffected(client: TestClient) -> None:
    # 两台泵合批推进到第 3 段
    for seq, value in [(1, 0.1), (2, 0.2), (3, 0.3)]:
        _post_segments(
            client,
            [_seg("C", seq, value), _seg("D", seq, value + 0.5)],
            f"batch-{seq}",
        )
    old_c = client.get("/predictions/C").json()
    old_d = client.get("/predictions/D").json()
    assert [p["base_seq"] for p in old_c] == [1, 2, 3]

    # 推理中更正 C 的第 2 段
    r = client.post(
        "/corrections",
        json={"pump_id": "C", "seq": 2, "readings": [0.8, 0.8, 0.8, 0.8]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "corrected"
    # 从更正段（base_seq=2）起的旧预测全部停供
    assert body["invalidated_base_seqs"] == [2, 3]
    assert [p["base_seq"] for p in body["new_predictions"]] == [2, 3]

    current_c = client.get("/predictions/C").json()
    # base_seq=1 的旧预测保留；2、3 为重算后的新值
    assert [p["base_seq"] for p in current_c] == [1, 2, 3]
    assert current_c[0]["amplitude"] == old_c[0]["amplitude"]
    assert current_c[1]["amplitude"] != old_c[1]["amplitude"]
    assert current_c[2]["amplitude"] != old_c[2]["amplitude"]
    assert all(p["model_version"] > old_c[1]["model_version"] for p in current_c[1:])

    # 同批其他泵 D 的结果照常发布、丝毫不变
    assert client.get("/predictions/D").json() == old_d

    # 更正后，迟到的旧批次（旧读数）不能让旧预测复活
    r = _post_segments(client, [_seg("C", 2, 0.2)], "late-after-correction")
    assert r.json()["results"][0]["status"] == "stale"
    assert client.get("/predictions/C").json() == current_c

    # 用更正时返回的新预测与查询结果交叉核对
    assert [p["amplitude"] for p in body["new_predictions"]] == [
        p["amplitude"] for p in current_c[1:]
    ]


def test_correction_requires_known_segment(client: TestClient) -> None:
    r = client.post(
        "/corrections", json={"pump_id": "X", "seq": 1, "readings": [1.0]}
    )
    assert r.status_code == 404

    # 仅在缓冲中（未入模）的更正：直接替换缓冲，无预测可失效
    _post_segments(client, [_seg("X", 2, 0.2)])
    r = client.post(
        "/corrections", json={"pump_id": "X", "seq": 2, "readings": [0.9, 0.9]}
    )
    assert r.status_code == 200
    assert r.json()["status"] == "corrected"
    assert r.json()["invalidated_base_seqs"] == []

    # 补报第 1 段后，按更正后的第 2 段续算
    _post_segments(client, [_seg("X", 1, 0.1)])
    seqs = [p["base_seq"] for p in client.get("/predictions/X").json()]
    assert seqs == [1, 2]


def test_repeated_correction_is_idempotent(client: TestClient) -> None:
    _post_segments(client, [_seg("R", 1, 0.1), _seg("R", 2, 0.2)])
    payload = {"pump_id": "R", "seq": 1, "readings": [0.7, 0.7, 0.7, 0.7]}
    first = client.post("/corrections", json=payload).json()
    assert first["status"] == "corrected"
    second = client.post("/corrections", json=payload).json()
    assert second["status"] == "duplicate"
    assert second["invalidated_base_seqs"] == []
    # 预测值与首次更正后完全一致
    assert [p["amplitude"] for p in client.get("/predictions/R").json()] == [
        p["amplitude"] for p in first["new_predictions"]
    ]


def test_validation_errors(client: TestClient) -> None:
    bad_payloads = [
        {"segments": [{"pump_id": "V", "seq": 0, "readings": [0.1]}]},
        {"segments": [{"pump_id": "V", "seq": 1, "readings": []}]},
        # 非法 JSON 报文：请求体解析失败，同样返回 422
        '{"segments": [{"pump_id": "V", "seq": 1, "readings": [0.1, ]}]}',
    ]
    for payload in bad_payloads:
        if isinstance(payload, str):
            r = client.post(
                "/segments",
                content=payload,
                headers={"Content-Type": "application/json"},
            )
        else:
            r = client.post("/segments", json=payload)
        assert r.status_code == 422


def test_non_finite_readings_rejected_by_schema() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            SegmentIn(pump_id="V", seq=1, readings=[0.1, bad])


def test_correction_outside_window_returns_409_and_keeps_state(client, monkeypatch) -> None:
    """窗口外更正：409 且在任何失效动作之前返回，状态原样保留。"""
    monkeypatch.setattr(store_module, "SNAPSHOT_INTERVAL", 2)
    monkeypatch.setattr(store_module, "CORRECTION_WINDOW", 2)
    for seq in range(1, 5):
        _post_segments(client, [_seg("K", seq, 0.1 * seq)])
    preds_before = client.get("/predictions/K").json()

    # 已入模 1..4，窗口为 3..4；更正第 1 段属于窗口外
    r = client.post(
        "/corrections", json={"pump_id": "K", "seq": 1, "readings": [0.9] * 4}
    )
    assert r.status_code == 409
    # 防护在失效之前生效：预测一条不少、原样保留
    assert client.get("/predictions/K").json() == preds_before


def test_concurrent_interleaving_correction_and_late_batch(client: TestClient) -> None:
    """in-flight 场景：更正与迟到旧批次并发交错，旧预测不得复活。"""
    _post_segments(
        client,
        [_seg("F", 1, 0.1), _seg("F", 2, 0.2), _seg("F", 3, 0.3)],
    )
    snapshot_before = client.get("/predictions/F").json()

    async def scenario() -> tuple[list[int], list[dict]]:
        def do_correction() -> object:
            return client.post(
                "/corrections",
                json={"pump_id": "F", "seq": 2, "readings": [0.6] * 4},
            )

        def do_late() -> object:
            return _post_segments(client, [_seg("F", 2, 0.2)], "late-race")

        def do_more_late() -> object:
            return _post_segments(
                client, [_seg("F", 1, 0.1), _seg("F", 3, 0.3)], "late-race-2"
            )

        results = await asyncio.gather(
            asyncio.to_thread(do_correction),
            asyncio.to_thread(do_late),
            asyncio.to_thread(do_more_late),
        )
        responses = list(results)
        return [r.status_code for r in responses], [  # type: ignore[attr-defined]
            r.json() for r in responses if r.status_code == 200  # type: ignore[attr-defined]
        ]

    statuses, bodies = asyncio.run(scenario())
    assert statuses == [200, 200, 200]

    final_preds = client.get("/predictions/F").json()
    assert [p["base_seq"] for p in final_preds] == [1, 2, 3]
    # 无论交错顺序如何，最终状态都等价于"更正已生效 + 旧批次全部被拒/幂等"
    assert final_preds[0]["amplitude"] == snapshot_before[0]["amplitude"]
    assert final_preds[1]["amplitude"] != snapshot_before[1]["amplitude"]
    assert final_preds[2]["amplitude"] != snapshot_before[2]["amplitude"]

    # 旧预测值在任何时刻的查询结果中都不应再出现（只比较 2、3 段）
    old_values = {p["base_seq"]: p["amplitude"] for p in snapshot_before[1:]}
    new_values = {p["base_seq"]: p["amplitude"] for p in final_preds[1:]}
    assert old_values.keys() == new_values.keys()
    assert all(old_values[k] != new_values[k] for k in old_values)
