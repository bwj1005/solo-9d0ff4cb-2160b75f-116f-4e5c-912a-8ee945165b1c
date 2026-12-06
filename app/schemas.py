"""请求 / 响应数据模型（带 /docs 示例）。"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator

MAX_READINGS = 10_000


class SegmentIn(BaseModel):
    """一段从 1 开始编号的振动片段。"""

    pump_id: str = Field(..., min_length=1, description="泵号（同一台泵用同一个编号）")
    seq: int = Field(..., ge=1, description="片段序号，从 1 开始，按序递增")
    readings: list[float] = Field(
        ...,
        min_length=1,
        max_length=MAX_READINGS,
        description="该片段的振动读数（振幅序列）",
    )

    @field_validator("readings")
    @classmethod
    def _finite(cls, values: list[float]) -> list[float]:
        for value in values:
            if not math.isfinite(value):
                raise ValueError("readings 必须全部为有限数值")
        return values

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "pump_id": "P-101",
                    "seq": 1,
                    "readings": [0.12, 0.15, 0.11, 0.18, 0.14],
                }
            ]
        }
    }


class BatchIn(BaseModel):
    """一次提交的一批片段，可以来自不同泵（合批）。"""

    segments: list[SegmentIn] = Field(..., min_length=1)
    batch_id: str | None = Field(
        None, description="可选批次号；不传则由服务端生成，用于排查迟到批次"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "batch_id": "batch-20261206-001",
                    "segments": [
                        {"pump_id": "P-101", "seq": 1, "readings": [0.12, 0.15, 0.11]},
                        {"pump_id": "P-102", "seq": 1, "readings": [0.31, 0.28, 0.33]},
                    ],
                }
            ]
        }
    }


class CorrectionIn(BaseModel):
    """对已受理片段的更正。"""

    pump_id: str = Field(..., min_length=1)
    seq: int = Field(..., ge=1, description="被更正的片段序号")
    readings: list[float] = Field(..., min_length=1, max_length=MAX_READINGS)

    @field_validator("readings")
    @classmethod
    def _finite(cls, values: list[float]) -> list[float]:
        for value in values:
            if not math.isfinite(value):
                raise ValueError("readings 必须全部为有限数值")
        return values

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "pump_id": "P-101",
                    "seq": 2,
                    "readings": [0.20, 0.24, 0.22, 0.25],
                }
            ]
        }
    }


class ItemResult(BaseModel):
    pump_id: str
    seq: int
    status: Literal["applied", "buffered", "duplicate", "stale"]
    prediction: float | None = Field(
        None, description="status=applied 时，基于该段产生的下一段振幅预测"
    )
    detail: str


class BatchResponse(BaseModel):
    batch_id: str
    results: list[ItemResult]


class PredictionOut(BaseModel):
    pump_id: str
    base_seq: int = Field(..., description="基于第几段产生，预测的是 base_seq+1 段")
    target_seq: int
    amplitude: float
    model_version: int
    created_at: str


class CorrectionResponse(BaseModel):
    pump_id: str
    seq: int
    status: Literal["corrected", "duplicate"]
    model_version: int
    invalidated_base_seqs: list[int] = Field(
        ..., description="立即停供的旧预测（按其 base_seq 列出）"
    )
    new_predictions: list[PredictionOut]
    correction_window_start: int = Field(
        ..., description="当前可更正的最早片段序号（随实际入模进度滑动）"
    )
    replayed_earlier_seqs: int = Field(
        ...,
        description="为恢复入模前状态额外推理的更早片段数（不超过 255）",
    )


class MissingResponse(BaseModel):
    pump_id: str
    next_expected_seq: int
    missing_seqs: list[int]
    buffered_seqs: list[int]
    waiting: bool = Field(..., description="是否存在已缓冲、正在等补报的片段")


class PumpStatusOut(BaseModel):
    pump_id: str
    next_expected_seq: int
    applied_count: int
    buffered_count: int
    active_prediction_count: int
    model_version: int
    waiting: bool
    latest_prediction: PredictionOut | None
    latest_applied_seq: int = Field(..., description="最近已入模的片段序号")
    correction_window_start: int = Field(..., description="可更正的最早序号")
    correction_window_end: int = Field(..., description="可更正的最晚序号")
    snapshot_count: int = Field(..., description="当前保留的检查点数（≤100）")
    max_snapshots: int
    snapshot_interval: int = Field(..., description="检查点间隔（回滚重放上限）")
