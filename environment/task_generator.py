# -*- coding: utf-8 -*-
"""
task_generator.py
=============================================================================
任务生成器：模拟东部算力需求侧产生的两类异构算力任务
=============================================================================
任务类型（与“东数西算”政策分工对应）：
    A 类 —— 延迟敏感型任务（type="A"）
            金融交易、自动驾驶、在线交互推理、工业实时控制、视频通话等，
            对时延要求严格，原则上应就近在东部集群计算。
    B 类 —— 算力密集/时延不敏感型任务（type="B"）
            大模型训练、离线数据分析、科学计算、存储备份等，
            对算力规模要求高、对时延容忍度大，适合调度到西部绿色算力集群。

每个任务字段：
    id           : 任务编号
    arrive_step  : 到达时间步
    city_id      : 来源用户城市索引
    type         : "A" / "B"
    demand       : 算力需求（算力单元）
    service_len  : 服务时长（时间步）
    latency_budget: 时延上限（时间步），超过视为违约
    value        : 任务完成价值（正比于算力需求×优先级）
=============================================================================
"""

import numpy as np
from dataclasses import dataclass, field

from .topology import USER_CITIES


@dataclass
class Task:
    id: int
    arrive_step: int
    city_id: int
    type: str                       # "A" / "B"
    demand: float                   # 算力需求
    service_len: int                # 服务时长（时间步）
    latency_budget: int             # 时延上限（时间步）
    value: float = 1.0              # 完成价值

    @property
    def city_name(self) -> str:
        return USER_CITIES[self.city_id].name


class TaskGenerator:
    """
    按泊松过程生成任务流。
    - A 类任务主要来自东部核心城市（北京/上海/深圳/广州等），占比高。
    - B 类任务也以东部为主，但可跨区调度。
    """

    def __init__(self,
                 seed: int = 42,
                 base_rate: float = 6.0,     # 每个时间步的基准任务到达数
                 east_bias: float = 0.75,    # A 类任务中东部城市占比相关参数
                 a_ratio: float = 0.55,      # A 类任务占比（敏感性分析扫描用）
                 ):
        self.rng = np.random.default_rng(seed)
        self.base_rate = base_rate
        self.east_bias = east_bias
        self.a_ratio = a_ratio
        self.n_cities = len(USER_CITIES)
        self.city_weights = np.array([u.demand_weight for u in USER_CITIES])
        self.city_weights = self.city_weights / self.city_weights.sum()

    def _draw_type(self) -> str:
        # A 类占比由 a_ratio 控制，默认 55%，B 类 45%
        return "A" if self.rng.random() < self.a_ratio else "B"

    def _draw_demand(self, ttype: str) -> float:
        if ttype == "A":
            # 延迟敏感任务：单任务算力需求较小
            return float(self.rng.uniform(1.0, 5.0))
        # B 类：算力密集，需求大，跨度大（含大模型训练）
        return float(self.rng.uniform(6.0, 30.0))

    def _draw_service_len(self, ttype: str) -> int:
        if ttype == "A":
            return int(self.rng.integers(2, 8))      # 2~7 步
        return int(self.rng.integers(6, 20))         # 6~19 步

    def _draw_latency_budget(self, ttype: str) -> int:
        # A 类时延预算紧（约 1~3 步，即 1~3 分钟）；B 类宽松（8~20 步）
        if ttype == "A":
            return int(self.rng.integers(1, 4))
        return int(self.rng.integers(8, 21))

    def _draw_city(self, ttype: str) -> int:
        """A 类更多集中在东部核心城市（用 city 权重加权，再加重东部的倾向）。"""
        if ttype == "A":
            # 进一步放权东部核心城市（权重较大的城市）
            w = self.city_weights ** 1.5
            w = w / w.sum()
            return int(self.rng.choice(self.n_cities, p=w))
        return int(self.rng.choice(self.n_cities, p=self.city_weights))

    def generate(self, total_steps: int) -> list[Task]:
        """生成 total_steps 个时间步内的全部任务。"""
        tasks: list[Task] = []
        task_id = 0
        for t in range(total_steps):
            # 泊松到达
            n = self.rng.poisson(self.base_rate)
            for _ in range(n):
                ttype = self._draw_type()
                city = self._draw_city(ttype)
                demand = self._draw_demand(ttype)
                slen = self._draw_service_len(ttype)
                budget = self._draw_latency_budget(ttype)
                # 任务价值 = 算力需求 × 服务时长 × 单位收益
                # A 类（实时/金融/交互）单位收益高；B 类（训练/离线）单位收益中等
                unit_value = 3.0 if ttype == "A" else 1.5
                value = round(demand * slen * unit_value, 1)
                tasks.append(Task(
                    id=task_id, arrive_step=t, city_id=city, type=ttype,
                    demand=demand, service_len=slen,
                    latency_budget=budget, value=value,
                ))
                task_id += 1
        return tasks


def task_type_stats(tasks: list[Task]) -> None:
    """打印任务统计，供验证。"""
    nA = sum(1 for x in tasks if x.type == "A")
    nB = len(tasks) - nA
    print(f"任务总数: {len(tasks)}  (A类: {nA}, B类: {nB})")
    print(f"平均算力需求 A: {np.mean([t.demand for t in tasks if t.type=='A']):.2f}  "
          f"B: {np.mean([t.demand for t in tasks if t.type=='B']):.2f}")
    print(f"平均价值     A: {np.mean([t.value for t in tasks if t.type=='A']):.2f}  "
          f"B: {np.mean([t.value for t in tasks if t.type=='B']):.2f}")


if __name__ == "__main__":
    gen = TaskGenerator(seed=42)
    ts = gen.generate(total_steps=50)
    task_type_stats(ts)
