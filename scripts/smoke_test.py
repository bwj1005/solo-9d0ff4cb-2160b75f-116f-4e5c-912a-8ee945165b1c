#!/usr/bin/env python3
"""端到端冒烟脚本（仅用标准库，可直接在容器或宿主机上跑）。

用法：
    python scripts/smoke_test.py [BASE_URL]

覆盖需求主线：
  1. 多泵合批上报、按序产生预测
  2. 缺号缓冲 + 补报续算
  3. 迟到旧批次（重复 / 同序号异内容）不能复活旧预测
  4. 推理中更正：旧预测立即停供、按新读数续算，同批其他泵不受影响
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

    print(f"\n全部通过：{PASS} 项断言")


if __name__ == "__main__":
    main()
