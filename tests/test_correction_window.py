"""回算快照、更正窗口与连续更正的一致性测试。

核心要求：
- 每台泵隐状态快照 ≤ 100 份；
- 最近 10,000 个已入模片段可更正，窗口随实际入模进度滑动；
- 上报/补报只对首次按序入模的片段各推理一次；
- 更正时最多额外推理 255 个更早片段即可恢复入模前状态；
- 更正段之前的预测原样保留；
- 连续更正后，各段振幅与"按最新读数从头推理"一致；
- 窗口外更正返回 409 且原状态不变。
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

import app.store as store_module
from app.main import app
from app.rnn import MODEL
from app.store import SegmentRecord, content_hash


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def _seg(pump: str, seq: int, value: float, n: int = 4) -> dict:
    return {"pump_id": pump, "seq": seq, "readings": [value] * n}


def _post(client: TestClient, segments: list[dict]) -> dict:
    r = client.post("/segments", json={"segments": segments})
    assert r.status_code == 200, r.text
    return {(x["pump_id"], x["seq"]): x for x in r.json()["results"]}


def _fresh_amplitudes(readings_by_seq: dict[int, list[float]]) -> dict[int, float]:
    """严格从初始状态按序号顺序重新推理，作为唯一真值。"""
    hidden = MODEL.initial_state()
    out: dict[int, float] = {}
    for seq in sorted(readings_by_seq):
        hidden, amplitude = MODEL.step(hidden, readings_by_seq[seq])
        out[seq] = amplitude
    return out


def _active(client: TestClient, pump: str) -> dict[int, float]:
    preds = client.get(f"/predictions/{pump}").json()
    return {p["base_seq"]: p["amplitude"] for p in preds}


def _assert_matches_fresh(
    active: dict[int, float], truth: dict[int, list[float]]
) -> None:
    fresh = _fresh_amplitudes(truth)
    assert active.keys() == fresh.keys()
    for seq, value in active.items():
        assert value == pytest.approx(fresh[seq], rel=1e-12, abs=1e-12)


def test_each_new_segment_inferred_once_on_ingest_and_backfill(
    client, monkeypatch
) -> None:
    """上报/补报的每次应用都对应且仅对应一次推理；重复/迟到批次不推理。"""
    real_step = MODEL.step
    calls: list[int] = []

    def counting_step(hidden, readings):  # type: ignore[no-untyped-def]
        calls.append(1)
        return real_step(hidden, readings)

    monkeypatch.setattr(store_module.MODEL, "step", counting_step)

    # 1..5 首次按序入模 → 恰好 5 次推理
    _post(client, [_seg("ONCE", s, 0.01 * s) for s in range(1, 6)])
    assert len(calls) == 5

    # 7..9 缺 6，全部缓冲，不入模、不推理
    _post(client, [_seg("ONCE", s, 0.01 * s) for s in range(7, 10)])
    assert len(calls) == 5
    assert client.get("/missing/ONCE").json()["buffered_seqs"] == [7, 8, 9]

    # 补报 6：6..9 连续续算 → 新增 4 次推理（每段各一次）
    _post(client, [_seg("ONCE", 6, 0.06)])
    assert len(calls) == 9

    # 重复批次 / 同序号异内容迟到批次：均不推理
    _post(client, [_seg("ONCE", 6, 0.06)])
    _post(client, [_seg("ONCE", 6, 0.99)])
    assert len(calls) == 9


def test_snapshot_count_never_exceeds_100_and_window_slides(
    client, monkeypatch
) -> None:
    """缩小检查点间隔复现长序列：快照 ≤ MAX_SNAPSHOTS，窗口随入模滑动。"""
    monkeypatch.setattr(store_module, "SNAPSHOT_INTERVAL", 4)
    monkeypatch.setattr(store_module, "MAX_SNAPSHOTS", 4)
    monkeypatch.setattr(store_module, "CORRECTION_WINDOW", 10)

    n = 60
    _post(client, [_seg("WIN", s, 0.001 * s) for s in range(1, n + 1)])
    status = client.get("/pumps/WIN").json()
    assert status["snapshot_count"] <= 4
    assert status["latest_applied_seq"] == n
    assert status["correction_window_start"] == n - 10 + 1

    # 窗口内最老片段：回滚最多 3 段（SNAPSHOT_INTERVAL - 1）
    seq = status["correction_window_start"]
    r = client.post(
        "/corrections", json={"pump_id": "WIN", "seq": seq, "readings": [9.0] * 4}
    )
    assert r.status_code == 200, r.text
    assert r.json()["replayed_earlier_seqs"] <= 3
    assert client.get("/pumps/WIN").json()["snapshot_count"] <= 4

    truth = {s: [0.001 * s] * 4 for s in range(1, n + 1)}
    truth[seq] = [9.0] * 4
    _assert_matches_fresh(_active(client, "WIN"), truth)

    # 窗口外（早于 window_start）返回 409，且原状态不变
    before_preds = client.get("/predictions/WIN").json()
    before_status = client.get("/pumps/WIN").json()
    out = client.post(
        "/corrections", json={"pump_id": "WIN", "seq": seq - 1, "readings": [9.0] * 4}
    )
    assert out.status_code == 409
    assert client.get("/predictions/WIN").json() == before_preds
    assert client.get("/pumps/WIN").json() == before_status


def test_backfill_advances_window(client, monkeypatch) -> None:
    """缺口期间窗口停在已入模进度；补报后窗口整体前移。"""
    monkeypatch.setattr(store_module, "SNAPSHOT_INTERVAL", 4)
    monkeypatch.setattr(store_module, "MAX_SNAPSHOTS", 4)
    monkeypatch.setattr(store_module, "CORRECTION_WINDOW", 10)

    _post(client, [_seg("ADV", s, 0.001 * s) for s in range(1, 21)])
    # 22..30 迟到，缺 21：不入模，窗口末端停在 20
    _post(client, [_seg("ADV", s, 0.001 * s) for s in range(22, 31)])
    assert client.get("/pumps/ADV").json()["correction_window_end"] == 20

    _post(client, [_seg("ADV", 21, 0.021)])
    status = client.get("/pumps/ADV").json()
    assert status["latest_applied_seq"] == 30
    assert status["correction_window_start"] == 21
    assert status["correction_window_end"] == 30


def test_tenthousand_window_under_production_snapshot_policy(client) -> None:
    """生产配置（间隔 256、快照上限 100）下，最近 10,000 段窗口可用。

    总入模 10,050 段：window_start = 51，仍能回滚到 ≤255 段之前。
    """
    n = 10_050
    results = _post(
        client,
        [
            {"pump_id": "BIG", "seq": s, "readings": [0.001 * s] * 4}
            for s in range(1, n + 1)
        ],
    )
    assert all(r["status"] == "applied" for r in results.values())
    status = client.get("/pumps/BIG").json()
    assert status["snapshot_count"] <= 100
    assert status["correction_window_start"] == n - 10_000 + 1
    assert status["correction_window_end"] == n

    before = _active(client, "BIG")
    seq = status["correction_window_start"]  # 窗口内最早可更正片段

    r = client.post(
        "/corrections", json={"pump_id": "BIG", "seq": seq, "readings": [5.0] * 4}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["replayed_earlier_seqs"] <= 255
    assert body["invalidated_base_seqs"] == list(range(seq, n + 1))
    assert body["correction_window_start"] == seq

    # 更正段之前原样保留
    after = _active(client, "BIG")
    assert {s: a for s, a in after.items() if s < seq} == {
        s: a for s, a in before.items() if s < seq
    }

    # 更正段起与"按最新读数从头推理"逐位一致
    truth = {s: [0.001 * s] * 4 for s in range(1, n + 1)}
    truth[seq] = [5.0] * 4
    _assert_matches_fresh(after, truth)

    # 窗口外（seq-1）→ 409，状态原样保留
    before_preds = client.get("/predictions/BIG").json()
    before_status = client.get("/pumps/BIG").json()
    r = client.post(
        "/corrections", json={"pump_id": "BIG", "seq": seq - 1, "readings": [1.0] * 4}
    )
    assert r.status_code == 409
    assert client.get("/predictions/BIG").json() == before_preds
    assert client.get("/pumps/BIG").json() == before_status


def test_consecutive_corrections_match_fresh_recompute(client) -> None:
    """连续多段更正后，每条有效预测都等于按最新读数从头推理的结果。"""
    n = 12
    _post(
        client,
        [
            {"pump_id": "CON", "seq": s, "readings": [0.1 + 0.01 * s] * 4}
            for s in range(1, n + 1)
        ],
    )
    truth = {s: [0.1 + 0.01 * s] * 4 for s in range(1, n + 1)}

    corrections = [
        (3, [0.9] * 4),
        (4, [0.5] * 4),
        (9, [0.2] * 4),
        (9, [0.7] * 4),
    ]
    for seq, readings in corrections:
        r = client.post(
            "/corrections", json={"pump_id": "CON", "seq": seq, "readings": readings}
        )
        assert r.status_code == 200, r.text
        assert r.json()["status"] == "corrected"
        truth[seq] = readings
        # 每次更正后立即全量核对
        _assert_matches_fresh(_active(client, "CON"), truth)


def test_long_store_checkpoint_policy_without_http() -> None:
    """纯状态机 100,050 段：快照 ≤100，窗口最老段最多回滚 255 段。"""

    async def scenario() -> None:
        n = 100_050
        pump_store = store_module.PumpStore()
        state = store_module.PumpState(pump_id="LONG")
        state.buffered = {
            s: SegmentRecord(
                seq=s,
                readings=[0.001 * s] * 4,
                content_hash=content_hash([0.001 * s] * 4),
                model_version=0,
                ingested_at="",
            )
            for s in range(1, n + 1)
        }
        pump_store._pumps["LONG"] = state

        applied = pump_store._apply_available_prefix(state)
        assert len(applied) == n
        assert len(state.snapshots) == store_module.MAX_SNAPSHOTS == 100
        assert state.correction_window_start == n - store_module.CORRECTION_WINDOW + 1

        window_start = state.correction_window_start
        checkpoint = pump_store._checkpoint_for(state, window_start)
        assert checkpoint is not None
        assert window_start - checkpoint <= store_module.SNAPSHOT_INTERVAL - 1 == 255

        # 窗口外（window_start - 1）→ 抛 SnapshotUnavailableError（路由层 409）
        before_version = state.model_version
        before_preds = dict(state.predictions)
        with pytest.raises(store_module.SnapshotUnavailableError):
            await pump_store.correct("LONG", window_start - 1, [1.0] * 4)
        assert state.model_version == before_version
        assert state.predictions == before_preds

        # 窗口内最老段可更正，且回滚推理 ≤255
        outcome = await pump_store.correct("LONG", window_start, [9.0] * 4)
        assert outcome is not None and outcome["status"] == "corrected"
        assert outcome["replayed_earlier_seqs"] <= 255
        assert len(state.snapshots) <= 100

        # 最后一段振幅等于按最新读数从头重放
        hidden = MODEL.initial_state()
        for s in range(1, n + 1):
            readings = [9.0] * 4 if s == window_start else [0.001 * s] * 4
            hidden, amplitude = MODEL.step(hidden, readings)
        assert state.predictions[n].amplitude == pytest.approx(
            amplitude, rel=1e-12, abs=1e-12
        )

        # 更正段之前的预测原样保留
        before_seq = window_start - 1
        hidden = MODEL.initial_state()
        for s in range(1, before_seq + 1):
            hidden, amplitude = MODEL.step(hidden, [0.001 * s] * 4)
        assert state.predictions[before_seq].amplitude == pytest.approx(
            amplitude, rel=1e-12, abs=1e-12
        )

    asyncio.run(scenario())
