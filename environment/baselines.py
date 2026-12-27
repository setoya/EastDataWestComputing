# -*- coding: utf-8 -*-
"""
baselines.py
=============================================================================
规则基线策略（Baseline）
=============================================================================
提供三类经典的启发式调度策略，作为与多智能体强化学习对比的基准：

    1. NearestFirst —— 就近优先：所有任务尽量分配到距用户最近的节点
                        （A 类就近东部，B 类同样就近），完全以时延为中心。
    2. CapacityFirst —— 算力优先（西算）：B 类任务尽量分配到当前算力
                        最富余的节点（通常为西部绿色集群），完全以算力为中心。
    3. Hybrid —— 混合启发式：A 类就近；B 类在“算力富余度 + 时延裕度 +
                  电力成本”之间加权权衡，体现老师建议的两点结合。

每个策略实现统一接口：__call__(task, obs, env) -> int (目标集群 id)
=============================================================================
"""

import numpy as np

from .topology import CLUSTERS, EAST_IDS, N_CLUSTERS, DELAY_MATRIX
from .task_generator import Task


class NearestFirst:
    """就近优先：全部任务取距用户城市时延最小的节点（A 类必在东部）。"""

    def __call__(self, task: Task, obs: dict, env) -> int:
        delays = DELAY_MATRIX[task.city_id]
        if task.type == "A":
            east_delays = [delays[j] for j in EAST_IDS]
            return EAST_IDS[int(np.argmin(east_delays))]
        return int(np.argmin(delays))


class CapacityFirst:
    """算力优先：A 类就近东部；B 类选剩余算力最大的节点（体现“西算”）。"""

    def __call__(self, task: Task, obs: dict, env) -> int:
        if task.type == "A":
            delays = DELAY_MATRIX[task.city_id]
            east_delays = [delays[j] for j in EAST_IDS]
            return EAST_IDS[int(np.argmin(east_delays))]
        free = obs["free_capacity"]
        return int(np.argmax(free))


class Hybrid:
    """混合启发式：
    - A 类：就近东部（按 RTT 最小，并轻微考虑剩余算力防止拥堵）；
    - B 类：按 score = w1*剩余算力 - w2*归一化时延 - w3*电价 选择。
    """

    def __init__(self, w1: float = 1.0, w2: float = 0.6, w3: float = 0.4):
        self.w1, self.w2, self.w3 = w1, w2, w3

    def __call__(self, task: Task, obs: dict, env) -> int:
        if task.type == "A":
            delays = DELAY_MATRIX[task.city_id]
            # 就近为主，附带剩余算力惩罚（防东部局部拥塞）
            score = -np.array(delays) / 100.0 + 0.1 * (obs["free_capacity"] /
                                                        np.maximum(np.array([c.effective_capacity for c in CLUSTERS]), 1e-9))
            east_score = [score[j] for j in EAST_IDS]
            return EAST_IDS[int(np.argmax(east_score))]
        # B 类：算力富余 - 时延 - 电价
        caps = np.array([c.effective_capacity for c in CLUSTERS])
        free_ratio = obs["free_capacity"] / np.maximum(caps, 1e-9)
        delay_norm = np.array(DELAY_MATRIX[task.city_id]) / 200.0
        price_norm = obs["price"] / np.max(obs["price"])
        score = self.w1 * free_ratio - self.w2 * delay_norm - self.w3 * price_norm
        return int(np.argmax(score))


class Weighted:
    """加权评分通用策略（可调参数），用于敏感性分析。"""

    def __init__(self, a_delay: float = 0.5, a_cap: float = 0.5, a_price: float = 0.2):
        self.a_delay, self.a_cap, self.a_price = a_delay, a_cap, a_price

    def __call__(self, task: Task, obs: dict, env) -> int:
        caps = np.array([c.effective_capacity for c in CLUSTERS])
        free_ratio = obs["free_capacity"] / np.maximum(caps, 1e-9)
        delay_norm = np.array(DELAY_MATRIX[task.city_id]) / 200.0
        price_norm = obs["price"] / np.max(obs["price"])
        score = -self.a_delay * delay_norm + self.a_cap * free_ratio - self.a_price * price_norm
        if task.type == "A":
            # A 类仅东部
            east_score = [score[j] for j in EAST_IDS]
            return EAST_IDS[int(np.argmax(east_score))]
        return int(np.argmax(score))


BASELINES = {
    "NearestFirst": NearestFirst,
    "CapacityFirst": CapacityFirst,
    "Hybrid": Hybrid,
    "Weighted": Weighted,
}


def get_baseline(name: str):
    return BASELINES[name]()
