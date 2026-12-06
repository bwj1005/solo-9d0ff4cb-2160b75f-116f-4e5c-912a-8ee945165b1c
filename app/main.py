"""FastAPI 入口：片段上报、补报、更正、预测与缺号查询。

启动方式：uvicorn app.main:app --host 0.0.0.0 --port 8000
交互式文档：/docs（Swagger UI，可直接 Try it out）
"""

from __future__ import annotations

import asyncio
import uuid

from fastapi import FastAPI, HTTPException

from .schemas import (
    BatchIn,
    BatchResponse,
    CorrectionIn,
    CorrectionResponse,
    ItemResult,
    MissingResponse,
    PredictionOut,
    PumpStatusOut,
)
from .store import SnapshotUnavailableError, store

app = FastAPI(
    title="泵站振动预测服务",
    version="1.0.0",
    description=(
        "按泵号接收从 1 编号的振动片段，用固定权重 NumPy 循环模型预测下一段"
        "振幅。支持缺号缓冲与补报续算、同泵状态按序传递、多泵合批、更正即时"
        "失效与重放，且迟到的旧批次无法让已失效预测复活。"
    ),
)


@app.get("/health", tags=["运维"], summary="健康检查")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/segments",
    response_model=BatchResponse,
    tags=["上报"],
    summary="提交一批振动片段（可多泵合批；缺号自动缓冲等补报）",
)
async def submit_segments(batch: BatchIn) -> BatchResponse:
    batch_id = batch.batch_id or f"auto-{uuid.uuid4().hex[:12]}"

    # 不同泵并发处理；store 内部对同一台泵加锁，保证同泵严格按调用顺序入模
    results = await asyncio.gather(
        *(
            store.ingest(item.pump_id, item.seq, item.readings)
            for item in batch.segments
        )
    )
    return BatchResponse(
        batch_id=batch_id,
        results=[
            ItemResult(
                pump_id=item.pump_id,
                seq=item.seq,
                status=out["status"],
                prediction=out["prediction"],
                detail=out["detail"],
            )
            for item, out in zip(batch.segments, results)
        ],
    )


@app.post(
    "/corrections",
    response_model=CorrectionResponse,
    tags=["更正"],
    summary="更正已受理片段：立即停供旧预测并按新读数续算",
)
async def submit_correction(correction: CorrectionIn) -> CorrectionResponse:
    try:
        outcome = await store.correct(
            correction.pump_id, correction.seq, correction.readings
        )
    except SnapshotUnavailableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if outcome is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"泵 {correction.pump_id} 第 {correction.seq} 段尚未受理，"
                "无可更正对象；请先通过 /segments 补报"
            ),
        )
    return CorrectionResponse(
        pump_id=correction.pump_id,
        seq=correction.seq,
        status=outcome["status"],
        model_version=outcome["model_version"],
        invalidated_base_seqs=outcome["invalidated_base_seqs"],
        new_predictions=[
            PredictionOut(**pred) for pred in outcome["new_predictions"]
        ],
        correction_window_start=outcome["correction_window_start"],
        replayed_earlier_seqs=outcome["replayed_earlier_seqs"],
    )


@app.get(
    "/predictions/{pump_id}",
    response_model=list[PredictionOut],
    tags=["查询"],
    summary="查某台泵当前有效的预测（已失效旧预测绝不出现）",
)
async def get_predictions(pump_id: str) -> list[PredictionOut]:
    if store.get_pump(pump_id) is None:
        raise HTTPException(status_code=404, detail=f"泵 {pump_id} 不存在")
    return [PredictionOut(**item) for item in store.active_predictions(pump_id)]


@app.get(
    "/missing/{pump_id}",
    response_model=MissingResponse,
    tags=["查询"],
    summary="查某台泵的缺号与缓冲情况",
)
async def get_missing(pump_id: str) -> MissingResponse:
    payload = store.missing(pump_id)
    if payload is None:
        raise HTTPException(status_code=404, detail=f"泵 {pump_id} 不存在")
    return MissingResponse(**payload)


@app.get(
    "/pumps",
    response_model=list[PumpStatusOut],
    tags=["查询"],
    summary="列出所有泵的推进状态",
)
async def list_pumps() -> list[PumpStatusOut]:
    out: list[PumpStatusOut] = []
    for state in store.list_pumps():
        payload = store.status(state.pump_id)
        assert payload is not None
        out.append(PumpStatusOut(**payload))
    return out


@app.get(
    "/pumps/{pump_id}",
    response_model=PumpStatusOut,
    tags=["查询"],
    summary="查单台泵的推进状态与最新有效预测",
)
async def get_pump(pump_id: str) -> PumpStatusOut:
    payload = store.status(pump_id)
    if payload is None:
        raise HTTPException(status_code=404, detail=f"泵 {pump_id} 不存在")
    return PumpStatusOut(**payload)
