"""每台泵的有序状态机：缺号缓冲、补报续算、更正失效与重放。

并发模型：FastAPI 路由为 async，内存状态仅在事件循环线程中访问；对同一台
泵的操作再用 asyncio.Lock 串行化，保证"按序传递模型状态"。不同泵持不同锁，
可以真正合批并发处理。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .rnn import MODEL

MAX_SNAPSHOTS = 10_000  # 每台泵保留的入段前隐状态上限，防止无界增长


class SnapshotUnavailableError(RuntimeError):
    """请求更正的片段过早，其入模前隐状态快照已被上限回收。"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def content_hash(readings: list[float]) -> str:
    """读数内容指纹：同指纹即同数据，用于幂等与迟到/陈旧批次识别。"""
    payload = json.dumps(readings, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _prediction_dto(pump_id: str, rec: "PredictionRecord") -> dict[str, Any]:
    return {
        "pump_id": pump_id,
        "base_seq": rec.base_seq,
        "target_seq": rec.base_seq + 1,
        "amplitude": rec.amplitude,
        "model_version": rec.model_version,
        "created_at": rec.created_at,
    }


@dataclass
class SegmentRecord:
    seq: int
    readings: list[float]
    content_hash: str
    model_version: int
    ingested_at: str


@dataclass
class PredictionRecord:
    base_seq: int
    amplitude: float
    model_version: int
    created_at: str
    active: bool = True
    superseded_by_version: int | None = None
    superseded_at: str | None = None


@dataclass
class PumpState:
    pump_id: str
    # 已受理并已喂入模型的连续前缀：seq -> 记录（seq 从 1 连续无缺号）
    applied: dict[int, SegmentRecord] = field(default_factory=dict)
    # 因缺号暂不能入模的片段（next_expected 之后的）
    buffered: dict[int, SegmentRecord] = field(default_factory=dict)
    # 当前对外有效的预测：base_seq -> 记录
    predictions: dict[int, PredictionRecord] = field(default_factory=dict)
    # 被更正淘汰的历史预测（仅留档，绝不对外返回）
    prediction_history: list[PredictionRecord] = field(default_factory=list)
    # seq -> 应用该段"之前"的隐状态快照，用于更正后重放
    snapshots: dict[int, np.ndarray] = field(default_factory=dict)
    hidden: np.ndarray = field(default_factory=MODEL.initial_state)
    model_version: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def next_expected_seq(self) -> int:
        return len(self.applied) + 1


class PumpStore:
    def __init__(self) -> None:
        self._pumps: dict[str, PumpState] = {}
        self._guard = asyncio.Lock()  # 仅保护泵表本身的创建

    async def _get_pump(self, pump_id: str) -> PumpState:
        async with self._guard:
            state = self._pumps.get(pump_id)
            if state is None:
                state = PumpState(pump_id=pump_id)
                self._pumps[pump_id] = state
            return state

    def list_pumps(self) -> list[PumpState]:
        return list(self._pumps.values())

    def get_pump(self, pump_id: str) -> PumpState | None:
        return self._pumps.get(pump_id)

    # ------------------------------------------------------------------
    def _apply_available_prefix(self, state: PumpState) -> list[PredictionRecord]:
        """从 next_expected 开始，把所有连续到号的缓冲/新片段按序喂入模型。"""
        produced: list[PredictionRecord] = []
        while state.next_expected_seq in state.buffered:
            seq = state.next_expected_seq
            record = state.buffered.pop(seq)

            state.snapshots[seq] = state.hidden.copy()
            state.hidden, amplitude = MODEL.step(state.hidden, record.readings)
            state.applied[seq] = record
            state.model_version += 1

            pred = PredictionRecord(
                base_seq=seq,
                amplitude=amplitude,
                model_version=state.model_version,
                created_at=_now_iso(),
            )
            state.predictions[seq] = pred
            produced.append(pred)
        self._trim_snapshots(state)
        return produced

    @staticmethod
    def _trim_snapshots(state: PumpState) -> None:
        if len(state.snapshots) <= MAX_SNAPSHOTS:
            return
        # 最早的序号先淘汰；seq=1 之后的旧快照更正时也很少再需要
        stale = sorted(state.snapshots)[: len(state.snapshots) - MAX_SNAPSHOTS]
        for seq in stale:
            del state.snapshots[seq]

    # ------------------------------------------------------------------
    async def ingest(
        self, pump_id: str, seq: int, readings: list[float]
    ) -> dict[str, Any]:
        """受理一个片段；返回路由需要的结果字典。"""
        state = await self._get_pump(pump_id)
        async with state.lock:
            digest = content_hash(readings)
            now = _now_iso()
            record = SegmentRecord(
                seq=seq,
                readings=list(readings),
                content_hash=digest,
                model_version=state.model_version,
                ingested_at=now,
            )

            existing = state.applied.get(seq)
            if existing is not None:
                if existing.content_hash == digest:
                    return {
                        "status": "duplicate",
                        "prediction": None,
                        "detail": "与已受理片段内容一致，幂等忽略（迟到批次不会重复入模）",
                    }
                # 同序号不同内容走普通上报通道即视为陈旧数据：必须走 /corrections
                # 才能替换，旧预测不会因此复活或被覆盖。
                return {
                    "status": "stale",
                    "prediction": None,
                    "detail": "该序号已受理且内容不同，普通上报拒绝；更正请调用 /corrections",
                }

            pending = state.buffered.get(seq)
            if pending is not None:
                if pending.content_hash == digest:
                    return {
                        "status": "duplicate",
                        "prediction": None,
                        "detail": "片段已在缺号缓冲中等待，内容一致，幂等忽略",
                    }
                # 缓冲中的同序号片段可被直接替换（尚未入模，不产生过预测）
                state.buffered[seq] = record
                return {
                    "status": "buffered",
                    "prediction": None,
                    "detail": f"已更新缓冲片段，等待第 {state.next_expected_seq} 段补报",
                }

            if seq < state.next_expected_seq:
                # 理论上被前面的 applied 分支覆盖，防御性返回
                return {
                    "status": "stale",
                    "prediction": None,
                    "detail": "序号早于下一期望序号且未命中已受理记录，按陈旧数据拒绝",
                }

            state.buffered[seq] = record
            produced = self._apply_available_prefix(state)
            if produced:
                latest = produced[-1]
                applied_seqs = [p.base_seq for p in produced]
                if len(produced) == 1:
                    detail = f"第 {seq} 段已入模，模型状态按序推进"
                else:
                    detail = (
                        f"补报后连续入模第 {applied_seqs[0]}..{applied_seqs[-1]} 段"
                    )
                return {
                    "status": "applied",
                    "prediction": latest.amplitude,
                    "detail": detail,
                }
            return {
                "status": "buffered",
                "prediction": None,
                "detail": (
                    f"第 {seq} 段已缓冲；缺第 {state.next_expected_seq} 段，"
                    "等待补报后再续算"
                ),
            }

    # ------------------------------------------------------------------
    async def correct(
        self, pump_id: str, seq: int, readings: list[float]
    ) -> dict[str, Any] | None:
        """受理更正：停供旧预测、替换读数、从更正段起按新读数续算。"""
        state = await self._get_pump(pump_id)
        async with state.lock:
            old = state.applied.get(seq)
            if old is None:
                if seq in state.buffered:
                    # 尚未入模：直接替换缓冲，不涉及预测失效
                    digest = content_hash(readings)
                    if state.buffered[seq].content_hash == digest:
                        return {
                            "status": "duplicate",
                            "invalidated_base_seqs": [],
                            "new_predictions": [],
                            "model_version": state.model_version,
                            "detail": "缓冲片段内容一致，无需更正",
                        }
                    state.buffered[seq] = SegmentRecord(
                        seq=seq,
                        readings=list(readings),
                        content_hash=digest,
                        model_version=state.model_version,
                        ingested_at=_now_iso(),
                    )
                    return {
                        "status": "corrected",
                        "invalidated_base_seqs": [],
                        "new_predictions": [],
                        "model_version": state.model_version,
                        "detail": "片段尚未入模，已直接替换缓冲内容",
                    }
                return None  # 路由层转 404

            digest = content_hash(readings)
            if old.content_hash == digest:
                return {
                    "status": "duplicate",
                    "invalidated_base_seqs": [],
                    "new_predictions": [],
                    "model_version": state.model_version,
                    "detail": "更正内容与原读数一致，幂等忽略",
                }

            # 先确认可回滚，再做任何失效操作，避免"停供后报错"的中间态
            if seq not in state.snapshots:
                raise SnapshotUnavailableError(
                    f"泵 {pump_id} 第 {seq} 段的入模前快照已被回收，"
                    "无法回滚重算；请在快照保留窗口内更正，或重新全量上报"
                )

            # 1) 立即停供从更正段起产生的全部旧预测
            now = _now_iso()
            invalidated = sorted(s for s in state.predictions if s >= seq)
            for base in invalidated:
                rec = state.predictions.pop(base)
                rec.active = False
                rec.superseded_at = now
                rec.superseded_by_version = state.model_version + 1
                state.prediction_history.append(rec)

            # 2) 回滚模型状态到更正段之前；更正段之后的原片段退回缓冲，
            #    稍后与新读数一起按序重新喂入，避免数据丢失
            state.hidden = state.snapshots[seq].copy()
            affected = sorted(s for s in state.applied if s >= seq)
            for s in affected:
                record = state.applied.pop(s)
                state.snapshots.pop(s, None)
                if s != seq:
                    state.buffered[s] = record

            # 3) 放入新读数，连同后续原片段按序重新喂入
            state.buffered[seq] = SegmentRecord(
                seq=seq,
                readings=list(readings),
                content_hash=digest,
                model_version=state.model_version,
                ingested_at=now,
            )
            new_records = self._apply_available_prefix(state)
            new_predictions = [
                _prediction_dto(pump_id, rec) for rec in new_records
            ]
            return {
                "status": "corrected",
                "invalidated_base_seqs": invalidated,
                "new_predictions": new_predictions,
                "model_version": state.model_version,
                "detail": (
                    f"已替换第 {seq} 段并续算至第 {state.next_expected_seq - 1} 段；"
                    f"失效旧预测 {len(invalidated)} 条，新预测 {len(new_records)} 条"
                ),
            }

    # ------------------------------------------------------------------
    def active_predictions(self, pump_id: str) -> list[dict[str, Any]]:
        state = self.get_pump(pump_id)
        if state is None:
            return []
        return [
            _prediction_dto(pump_id, state.predictions[seq])
            for seq in sorted(state.predictions)
        ]

    def missing(self, pump_id: str) -> dict[str, Any] | None:
        state = self.get_pump(pump_id)
        if state is None:
            return None
        if not state.buffered:
            missing: list[int] = []
        else:
            upper = max(state.buffered)
            missing = [
                s
                for s in range(state.next_expected_seq, upper + 1)
                if s not in state.buffered
            ]
        return {
            "pump_id": pump_id,
            "next_expected_seq": state.next_expected_seq,
            "missing_seqs": missing,
            "buffered_seqs": sorted(state.buffered),
            "waiting": bool(state.buffered),
        }

    def status(self, pump_id: str) -> dict[str, Any] | None:
        state = self.get_pump(pump_id)
        if state is None:
            return None
        latest = (
            _prediction_dto(pump_id, state.predictions[max(state.predictions)])
            if state.predictions
            else None
        )
        return {
            "pump_id": pump_id,
            "next_expected_seq": state.next_expected_seq,
            "applied_count": len(state.applied),
            "buffered_count": len(state.buffered),
            "active_prediction_count": len(state.predictions),
            "model_version": state.model_version,
            "waiting": bool(state.buffered),
            "latest_prediction": latest,
        }


# 进程级单例（单 uvicorn worker；内存态，重启清空）
store = PumpStore()
