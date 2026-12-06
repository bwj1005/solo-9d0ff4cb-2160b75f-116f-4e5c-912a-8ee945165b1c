"""固定权重循环模型（NumPy 实现）。

模型为一个最小化的 Elman 型 RNN，权重在进程启动时用固定随机种子一次性
生成，之后永不更新（无训练、无在线学习），因此同一输入序列永远得到同一
预测，便于核对与重放。

    h_t = tanh(W_x @ x_t + W_h @ h_{t-1} + b_h)
    y_t = softplus(W_o @ h_t + b_o)          # 预测"下一段"的代表振幅

输入 x_t 是一段振动片段的代表特征（长度为 3 的向量：均值、标准差、极差），
输出 y_t 为非负的下一段振幅标量。
"""

from __future__ import annotations

import numpy as np

# 片段统计特征维度：[均值, 标准差, 极差]
INPUT_DIM = 3
HIDDEN_DIM = 8
FIXED_SEED = 20261206


def segment_features(readings: np.ndarray | list[float]) -> np.ndarray:
    """把一段振动读数压缩成固定维度的特征向量。"""
    arr = np.asarray(readings, dtype=np.float64)
    return np.array(
        [
            float(np.mean(arr)),
            float(np.std(arr)),
            float(np.ptp(arr)),  # max - min
        ],
        dtype=np.float64,
    )


class FixedRNN:
    """固定权重的循环模型，按片段顺序滚动状态。"""

    def __init__(self, seed: int = FIXED_SEED) -> None:
        rng = np.random.default_rng(seed)
        # 缩放初始化，避免 tanh 早期饱和
        self.W_x = rng.normal(0.0, 1.0 / np.sqrt(INPUT_DIM), (HIDDEN_DIM, INPUT_DIM))
        self.W_h = rng.normal(0.0, 1.0 / np.sqrt(HIDDEN_DIM), (HIDDEN_DIM, HIDDEN_DIM))
        self.b_h = np.zeros(HIDDEN_DIM, dtype=np.float64)
        self.W_o = rng.normal(0.0, 1.0 / np.sqrt(HIDDEN_DIM), HIDDEN_DIM)
        self.b_o = np.float64(0.0)

    @staticmethod
    def initial_state() -> np.ndarray:
        return np.zeros(HIDDEN_DIM, dtype=np.float64)

    def step(
        self, hidden: np.ndarray, readings: np.ndarray | list[float]
    ) -> tuple[np.ndarray, float]:
        """消费一段振动读数，返回 (新隐状态, 下一段振幅预测)。"""
        x = segment_features(readings)
        new_hidden = np.tanh(self.W_x @ x + self.W_h @ hidden + self.b_h)
        raw = float(self.W_o @ new_hidden + self.b_o)
        # softplus 保证预测振幅非负
        prediction = float(np.log1p(np.exp(-np.abs(raw))) + np.maximum(raw, 0.0))
        return new_hidden, prediction

    def run(
        self, hidden: np.ndarray, segments: list[list[float]]
    ) -> tuple[np.ndarray, list[float]]:
        """按序消费多段，返回 (最终隐状态, 每段对应的下一段预测)。"""
        predictions: list[float] = []
        h = hidden
        for readings in segments:
            h, pred = self.step(h, readings)
            predictions.append(pred)
        return h, predictions


# 进程级单例：权重固定，所有泵共用同一套权重
MODEL = FixedRNN()
