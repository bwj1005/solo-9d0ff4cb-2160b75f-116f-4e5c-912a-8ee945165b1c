#!/usr/bin/env python3
"""端到端冒烟脚本（仅用标准库，可直接在容器或宿主机上跑）。

用法：
    python scripts/smoke_test.py [BASE_URL]

覆盖需求主线：
  1. 多泵合批上报、按序产生预测
  2. 缺号缓冲 + 补报续算
  3. 迟到旧批次（重复 / 同序号异内容）不能复活旧预测
  4. 推理中更正：旧预测立即停供、按新读数续算，同批其他泵不受影响
  5. 快照 ≤100、补报推进更正窗口、连续更正、窗口外更正 409
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
PASS = 0


def call(method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def check(name: str, condition: bool, extra: object = "") -> None:
    global PASS
    assert condition, f"断言失败: {name} {extra}"
    PASS += 1
    print(f"  ✓ {name}")


def seg(pump: str, seq: int, value: float, n: int = 4) -> dict:
    return {"pump_id": pump, "seq": seq, "readings": [value] * n}


def main() -> None:
    print(f"目标服务: {BASE}")
    status, body = call("GET", "/health")
    check("健康检查", status == 200 and body["status"] == "ok")

    print("[1] 多泵合批上报")
    status, body = call(
        "POST",
        "/segments",
        {"batch_id": "smoke-1", "segments": [seg("A", 1, 0.1), seg("B", 1, 0.9)]},
    )
    check("合批 200", status == 200)
    check("两台泵均 applied", all(r["status"] == "applied" for r in body["results"]))
    check("预测非负", all(r["prediction"] is not None and r["prediction"] >= 0 for r in body["results"]))

    print("[2] 缺号缓冲，等补报")
    status, body = call(
        "POST", "/segments", {"batch_id": "smoke-gap", "segments": [seg("A", 3, 0.3)]}
    )
    check("第 3 段 buffered", body["results"][0]["status"] == "buffered")
    status, missing = call("GET", "/missing/A")
    check("缺号显示 [2]", missing["missing_seqs"] == [2], missing)
    status, preds = call("GET", "/predictions/A")
    check("缓冲段不产生预测", [p["base_seq"] for p in preds] == [1])

    print("[3] 补报第 2 段，连续续算")
    status, body = call(
        "POST", "/segments", {"batch_id": "smoke-backfill", "segments": [seg("A", 2, 0.2)]}
    )
    check("补报 applied", body["results"][0]["status"] == "applied")
    status, preds = call("GET", "/predictions/A")
    check("续算后预测为 1,2,3", [p["base_seq"] for p in preds] == [1, 2, 3], preds)
    preds_before_correction = preds

    print("[4] 迟到旧批次不能复活/覆盖")
    status, body = call(
        "POST", "/segments", {"batch_id": "late-dup", "segments": [seg("A", 2, 0.2)]}
    )
    check("重复批次 duplicate", body["results"][0]["status"] == "duplicate")
    status, body = call(
        "POST", "/segments", {"batch_id": "late-diff", "segments": [seg("A", 2, 0.99)]}
    )
    check("同序号异内容 stale", body["results"][0]["status"] == "stale")
    status, preds = call("GET", "/predictions/A")
    check("预测与迟到前完全一致", preds == preds_before_correction)

    print("[5] 推理中更正，旧预测停供，按新读数续算")
    status, body = call(
        "POST",
        "/corrections",
        {"pump_id": "A", "seq": 2, "readings": [0.8, 0.8, 0.8, 0.8]},
    )
    check("更正受理", status == 200 and body["status"] == "corrected", body)
    check("旧预测 2,3 停供", body["invalidated_base_seqs"] == [2, 3], body)
    check("重算产出 2,3", [p["base_seq"] for p in body["new_predictions"]] == [2, 3])
    status, preds_after = call("GET", "/predictions/A")
    check("查询接口只剩有效预测", [p["base_seq"] for p in preds_after] == [1, 2, 3])
    check("更正段之前的预测保留", preds_after[0]["amplitude"] == preds_before_correction[0]["amplitude"])
    check("更正段起预测已变化", preds_after[1]["amplitude"] != preds_before_correction[1]["amplitude"])

    print("[6] 更正后再到的旧批次仍然失效；同批其他泵不受影响")
    status, body = call(
        "POST", "/segments", {"batch_id": "late-after", "segments": [seg("A", 2, 0.2), seg("B", 2, 0.7)]}
    )
    check("A 旧数据 stale / B 正常 applied",
          [r["status"] for r in body["results"]] == ["stale", "applied"], body)
    status, preds_a = call("GET", "/predictions/A")
    check("A 预测未被旧批次复活", preds_a == preds_after)
    status, preds_b = call("GET", "/predictions/B")
    check("B 的预测照常发布", [p["base_seq"] for p in preds_b] == [1, 2], preds_b)

    print("[7] 补报推进更正窗口")
    # W 先入模 1..5，再迟到 7..10（缺 6）：窗口末端停在 5；
    # 补报 6 后 6..10 连续入模，窗口整体前移。10 < 10000，所以起点仍是 1。
    call("POST", "/segments", {"segments": [seg("W", s, 0.01 * s) for s in range(1, 6)]})
    status, body = call(
        "POST", "/segments", {"segments": [seg("W", s, 0.01 * s) for s in range(7, 11)]}
    )
    check("7..10 因缺 6 全部 buffered",
          all(r["status"] == "buffered" for r in body["results"]), body)
    status, st = call("GET", "/pumps/W")
    check("缺口期间窗口停在已入模进度", st["correction_window_end"] == 5, st)
    call("POST", "/segments", {"segments": [seg("W", 6, 0.06)]})
    status, st = call("GET", "/pumps/W")
    check("补报后窗口随入模进度前移",
          (st["correction_window_start"], st["correction_window_end"]) == (1, 10), st)
    check("快照数 ≤100", st["snapshot_count"] <= st["max_snapshots"] <= 100, st)

    print("[7b] 超过 10,000 段的滑动窗口（真实 HTTP）")
    n = 10_050
    call(
        "POST",
        "/segments",
        {"segments": [{"pump_id": "BIG", "seq": s, "readings": [0.001 * s] * 4}
                      for s in range(1, n + 1)]},
    )
    status, st = call("GET", "/pumps/BIG")
    check("10,050 段全部入模", st["latest_applied_seq"] == n, st)
    check("窗口滑到最近 10,000 段", st["correction_window_start"] == n - 10_000 + 1, st)
    check("快照数仍 ≤100", st["snapshot_count"] <= 100, st)
    status, body = call(
        "POST", "/corrections",
        {"pump_id": "BIG", "seq": st["correction_window_start"], "readings": [5.0] * 4},
    )
    check("窗口内最老段可更正", status == 200 and body["status"] == "corrected", body)
    check("恢复入模前状态额外推理 ≤255", body["replayed_earlier_seqs"] <= 255, body)
    # 更正段之前不变、之后全量失效重算
    status, preds = call("GET", "/predictions/BIG")
    check("更正段之前预测条数不变",
          sum(1 for p in preds if p["base_seq"] < st["correction_window_start"])
          == st["correction_window_start"] - 1, st)
    status, after = call("GET", "/predictions/BIG")
    status, body = call(
        "POST", "/corrections",
        {"pump_id": "BIG", "seq": st["correction_window_start"] - 1,
         "readings": [1.0] * 4},
    )
    check("窗口外（早一段）不同读数 → 409", status == 409, body)
    status, untouched = call("GET", "/predictions/BIG")
    check("409 后 BIG 状态原样保留", untouched == after)

    print("[8] 连续更正，且与按最新读数从头推理一致")
    truth = {s: [0.01 * s] * 4 for s in range(1, 11)}
    for index, (seq, readings) in enumerate(
        [(2, [0.9] * 4), (2, [0.3] * 4), (5, [0.7] * 4)]
    ):
        status, body = call(
            "POST", "/corrections", {"pump_id": "W", "seq": seq, "readings": readings}
        )
        check(f"更正第 {seq} 段受理", status == 200 and body["status"] == "corrected", body)
        check("回滚额外推理 ≤255", body["replayed_earlier_seqs"] <= 255, body)
        truth[seq] = readings

        # 用一台全新的泵接收"最新读数全序列"，其隐状态从 0 开始，
        # 即服务端按同一模型从头推理的结果；逐段比对振幅。
        fresh_pump = f"W-fresh-{index}"
        call(
            "POST",
            "/segments",
            {
                "segments": [
                    {"pump_id": fresh_pump, "seq": s, "readings": truth[s]}
                    for s in range(1, 11)
                ]
            },
        )
        status, preds = call("GET", "/predictions/W")
        status, fresh = call("GET", f"/predictions/{fresh_pump}")
        ok = (
            [p["base_seq"] for p in preds] == list(range(1, 11))
            and all(
                abs(p["amplitude"] - f["amplitude"]) < 1e-12
                for p, f in zip(preds, fresh)
            )
        )
        check(f"更正第 {seq} 段后全部振幅与从头推理一致", ok, (preds, fresh))

    status, preds = call("GET", "/predictions/W")
    before_predictions = preds

    print("[9] 窗口外不同读数更正 → 409 且原状态保留")
    # W2 入模 1..10,002：窗口为 3..10,002，序号 2 已在窗口外且从未被更正过
    call(
        "POST",
        "/segments",
        {"segments": [{"pump_id": "W2", "seq": s, "readings": [0.001 * s] * 4}
                      for s in range(1, 10_003)]},
    )
    status, st = call("GET", "/pumps/W2")
    check("W2 窗口起点为 3", st["correction_window_start"] == 3, st)
    status, before = call("GET", "/predictions/W2")
    status, body = call(
        "POST", "/corrections", {"pump_id": "W2", "seq": 2, "readings": [8.0] * 4}
    )
    check("窗口外更正返回 409", status == 409, body)
    status, preds_after = call("GET", "/predictions/W2")
    check("409 后预测原样保留", preds_after == before)
    status, st_after = call("GET", "/pumps/W2")
    check("409 后模型版本与快照数不变",
          (st_after["model_version"], st_after["snapshot_count"])
          == (st["model_version"], st["snapshot_count"]), st_after)


if __name__ == "__main__":
    main()
