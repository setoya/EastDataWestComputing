# -*- coding: utf-8 -*-
"""
scheduler_env.py
=============================================================================
“东数西算”跨区域算力调度仿真环境（核心）
=============================================================================
环境职责：
    1. 维护 10 个集群节点的算力资源与排队队列；
    2. 按时间步推进任务生命周期（到达 -> 调度 -> 执行 -> 完成/超时丢弃）；
    3. 提供统一观测与决策接口，供规则 baseline 与强化学习智能体使用；
    4. 结算每个任务的收益/能耗成本/时延惩罚，形成可比较的绩效指标。

调度规则约束（对应老师建议）：
    - A 类（延迟敏感）任务只能分配至东部集群，体现“就近计算”；
    - B 类（算力密集、时延不敏感）任务可分配至任意集群，体现“西算”。

指标口径：
    - 完成率   ：完成数 / 到达总数
    - 平均收益 ：总收益(价值-成本-惩罚) / 任务总数
    - 平均时延 ：从到达至完成经过的时间步
=============================================================================
"""

import numpy as np
from dataclasses import dataclass, field

from .topology import (CLUSTERS, EAST_IDS, WEST_IDS, N_CLUSTERS,
                       DELAY_MATRIX, USER_CITIES)
from .task_generator import Task, TaskGenerator


@dataclass
class RunningTask:
    """正在某个集群上执行的任务。"""
    task: Task
    cluster_id: int
    assigned_step: int          # 分配时刻
    remaining: int              # 剩余执行步数


class SchedulerEnv:
    """
    可复用的调度仿真环境。
    policy 约定：可调用对象，输入 (task, obs, env)，返回目标集群 id(int)。
    """

    def __init__(self,
                 total_steps: int = 400,
                 seed: int = 42,
                 base_rate: float = 5.0,          # 任务到达率（与各实验脚本保持一致）
                 timeout_penalty: float = 30.0,    # 超时丢弃惩罚
                 wait_cost: float = 0.5,           # 每步等待惩罚
                 transfer_cost: float = 0.2,       # 跨节点转发固定开销
                 congestion_weight: float = 0.8,   # 拥塞惩罚权重（比例于任务价值）
                 latency_weight: float = 0.5,      # 时延成本权重（乘在 RTT_ms/100 上，标定用）
                 use_action_mask: bool = True,     # 消融开关：是否启用A类东部约束
                 a_ratio: float = 0.55,            # A 类任务占比（敏感性分析）
                 ):
        self.total_steps = total_steps
        self.seed = seed
        self.base_rate = base_rate
        self.timeout_penalty = timeout_penalty
        self.wait_cost = wait_cost
        self.transfer_cost = transfer_cost
        self.congestion_weight = congestion_weight
        self.latency_weight = latency_weight
        self.use_action_mask = use_action_mask
        self.a_ratio = a_ratio

        self.generator = TaskGenerator(seed=seed, base_rate=base_rate, a_ratio=a_ratio)
        self.tasks: list[Task] = []
        self.tasks_by_step: dict[int, list[Task]] = {}
        self.rng = np.random.default_rng(seed + 12345)

        # 集群资源状态
        self.util = np.zeros(N_CLUSTERS)            # 已用算力
        self.queues: list[list[Task]] = [[] for _ in range(N_CLUSTERS)]

        # 统计
        self.step_ = 0
        self.pending: list[Task] = []               # 本步到达、待调度
        self.running: list[RunningTask] = []
        self.completed: list[Task] = []
        self.dropped: list[Task] = []
        self.total_reward = 0.0
        self.reward_log: list[float] = []
        self.latency_log: list[float] = []
        self.assigned_cluster: dict[int, int] = {}  # task_id -> cluster_id
        self.assign_step: dict[int, int] = {}
        self.arrive_handled = set()

    # ------------------------------------------------------------------
    # 初始化与重置
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.seed = seed
        self.generator = TaskGenerator(seed=self.seed, base_rate=self.base_rate,
                                        a_ratio=self.a_ratio)
        self.tasks = self.generator.generate(self.total_steps)
        self.tasks_by_step = {}
        for t in self.tasks:
            self.tasks_by_step.setdefault(t.arrive_step, []).append(t)

        self.util = np.zeros(N_CLUSTERS)
        self.queues = [[] for _ in range(N_CLUSTERS)]
        self.step_ = 0
        self.pending = []
        self.running = []
        self.completed = []
        self.dropped = []
        self.total_reward = 0.0
        self.reward_log = []
        self.latency_log = []
        self.assigned_cluster = {}
        self.assign_step = {}
        self.arrive_handled = set()
        return self.get_obs()

    # ------------------------------------------------------------------
    # 观测构造（供决策使用）
    # ------------------------------------------------------------------
    def get_obs(self) -> dict:
        caps = np.array([c.effective_capacity for c in CLUSTERS])
        util_ratio = self.util / np.maximum(caps, 1e-9)
        queue_len = np.array([len(q) for q in self.queues], dtype=float)
        prices = np.array([c.price for c in CLUSTERS])
        return {
            "step": self.step_,
            "util_ratio": util_ratio,          # 各节点利用率
            "queue_len": queue_len,            # 各节点排队任务数
            "price": prices,                   # 各节点电价
            "free_capacity": caps - self.util, # 各节点剩余算力
            "delay_matrix": DELAY_MATRIX,      # 城市×节点 RTT
        }

    def task_feature(self, task: Task) -> np.ndarray:
        """把任务编码为定长特征向量。"""
        type_onehot = [1.0, 0.0] if task.type == "A" else [0.0, 1.0]
        return np.array(
            type_onehot +
            [task.demand / 30.0,                      # 归一化算力需求
             task.service_len / 20.0,                 # 归一化服务时长
             task.latency_budget / 20.0,              # 归一化时延预算
             task.value / 30.0,                       # 归一化价值
             task.city_id / max(len(USER_CITIES) - 1, 1)],
            dtype=float,
        )

    # ------------------------------------------------------------------
    # 时间步推进（baseline 完整一步）
    # ------------------------------------------------------------------
    def step(self, policy) -> tuple[dict, float, bool, dict]:
        """推进一个时间步，policy 负责分配本步到达的任务。

        policy(task, obs, env) -> int (目标集群 id)
        """
        self.step_ += 1
        t = self.step_

        # 1) 新任务到达
        new_tasks = self.tasks_by_step.get(t, [])
        self.pending = list(new_tasks)

        # 2) 逐任务调度
        step_reward = 0.0
        for task in self.pending:
            obs = self.get_obs()
            target = int(policy(task, obs, self))
            step_reward += self.apply_decision(task, target)

        # 3) 推进执行 + 超时检查
        step_reward += self.advance()

        self.reward_log.append(step_reward)
        self.total_reward += step_reward
        done = self.step_ >= self.total_steps
        info = {"arrived": len(new_tasks),
                "running": len(self.running),
                "pending_left": sum(len(q) for q in self.queues)}
        return self.get_obs(), step_reward, done, info

    # ------------------------------------------------------------------
    # 强化学习细粒度接口
    # ------------------------------------------------------------------
    def begin_step(self) -> list[Task]:
        """推进一步时钟并取出本步到达的任务（RL 训练用）。"""
        self.step_ += 1
        self.pending = list(self.tasks_by_step.get(self.step_, []))
        return self.pending

    def advance(self) -> float:
        """推进执行中的任务、装载队列、做超时检查，返回本步追加奖励。"""
        r = 0.0
        self._advance_running()
        r += self._check_timeout(self.step_)
        return r

    def get_task_owner(self, task: Task) -> int:
        """确定决策智能体：A 类归最近的东部节点；B 类按西部剩余算力比例归属。"""
        if task.type == "A":
            return self._nearest_east(task)
        # B 类：按西部节点剩余算力占比加权，随机选一个西部 agent 作为主调度
        free = np.array([CLUSTERS[j].effective_capacity - self.util[j] for j in WEST_IDS])
        free = np.maximum(free, 0.0) + 1e-6
        p = free / free.sum()
        return WEST_IDS[int(self.rng.choice(len(WEST_IDS), p=p))]

    def get_state_vector(self, task: Task, owner: int) -> np.ndarray:
        """构造定长状态向量（供 DQN 输入）。

        组成：任务特征(7) + 决策者 one-hot(10) + 各节点利用率(10)
              + 各节点队列长度(10) + 各节点电价(10) + 各节点剩余算力比(10) = 57 维
        """
        caps = np.array([c.effective_capacity for c in CLUSTERS])
        free_ratio = (caps - self.util) / np.maximum(caps, 1e-9)
        owner_onehot = np.zeros(N_CLUSTERS)
        owner_onehot[owner] = 1.0
        feat = self.task_feature(task)
        return np.concatenate([
            feat,
            owner_onehot,
            self.util / np.maximum(caps, 1e-9),
            np.array([len(q) for q in self.queues], dtype=float) / 10.0,
            np.array([c.price for c in CLUSTERS]),
            free_ratio,
        ]).astype(np.float32)

    def action_mask(self, task: Task) -> np.ndarray:
        """返回动作掩码：A 类仅允许东部节点，B 类全部允许。
        use_action_mask=False 时不做东部约束（消融实验用）。"""
        mask = np.ones(N_CLUSTERS, dtype=bool)
        if self.use_action_mask and task.type == "A":
            mask[:] = False
            mask[EAST_IDS] = True
        return mask

    def get_local_observations(self, task: Task) -> np.ndarray:
        """QMIX 各节点局部观测：任务特征(7) + 节点自身状态(4)，形状 (10, 11)。"""
        caps = np.array([c.effective_capacity for c in CLUSTERS])
        util_ratio = self.util / np.maximum(caps, 1e-9)
        queue = np.array([len(q) for q in self.queues], dtype=float) / 10.0
        price = np.array([c.price for c in CLUSTERS])
        free_ratio = (caps - self.util) / np.maximum(caps, 1e-9)
        feat = self.task_feature(task)
        node_state = np.stack([util_ratio, queue, price, free_ratio], axis=1)
        feat_tile = np.tile(feat, (N_CLUSTERS, 1))
        return np.concatenate([feat_tile, node_state], axis=1).astype(np.float32)

    def apply_decision(self, task: Task, target: int) -> float:
        """执行一次调度决策并返回即时奖励（RL 与环境统一入口）。

        - 对 A 类强制东部约束：若目标非东部则纠正到最近东部节点。
        """
        target = int(target)
        if self.use_action_mask and task.type == "A" and target not in EAST_IDS:
            target = self._nearest_east(task)
        return self._dispatch(task, target)

    # ------------------------------------------------------------------
    # 调度内部逻辑
    # ------------------------------------------------------------------
    def _nearest_east(self, task: Task) -> int:
        """返回距任务源城市最近的东部集群 id。"""
        delays = [DELAY_MATRIX[task.city_id][j] for j in EAST_IDS]
        return EAST_IDS[int(np.argmin(delays))]

    def _dispatch(self, task: Task, target: int) -> float:
        """把任务分配给 target 集群，返回即时奖励估计。

        奖励 = 任务价值 − 能耗成本 − 地理时延成本 − 转发开销 − 拥塞惩罚
        其中拥塞惩罚随目标节点排队等待时长增长，促使智能体学会负载均衡、
        规避“把任务堆到便宜节点导致排队超时”的短视行为。
        """
        c = CLUSTERS[target]
        budget = max(task.latency_budget, 1)
        # 若预计排队等待超过预算（latency_budget 为“排队等待预算”，不含服务时长），
        # 视为无法满足时延约束，直接丢弃。
        queue_wait = sum(t.service_len for t in self.queues[target])
        if queue_wait > budget:
            r = -self.timeout_penalty
            self._drop(task, reason="queue_overflow")
            return r

        # 检查算力约束（简化：排队消化）
        self.queues[target].append(task)
        self.assigned_cluster[task.id] = target
        self.assign_step[task.id] = self.step_

        # 即时奖励：价值 - 能耗成本 - 时延惩罚(按距离) - 转发开销 - 拥塞惩罚
        transfer = 0.0 if task.type == "A" else self.transfer_cost
        energy_cost = c.price * task.demand * task.service_len
        latency_cost = (DELAY_MATRIX[task.city_id][target] / 100.0) * self.latency_weight
        congestion = self.congestion_weight * (queue_wait / budget) * task.value
        r = task.value - energy_cost - latency_cost - transfer - congestion
        return r

    def _advance_running(self):
        """把队列中任务尽量装载到算力并推进执行。"""
        # 先推进已运行任务
        still_running = []
        for rt in self.running:
            rt.remaining -= 1
            if rt.remaining > 0:
                still_running.append(rt)
            else:
                self.util[rt.cluster_id] = max(0.0, self.util[rt.cluster_id] - rt.task.demand)
                self.completed.append(rt.task)
                self.latency_log.append(self.step_ - rt.task.arrive_step)
        self.running = still_running

        # 装载队列任务
        for j in range(N_CLUSTERS):
            q = self.queues[j]
            cap = CLUSTERS[j].effective_capacity
            new_q = []
            for task in q:
                if self.util[j] + task.demand <= cap + 1e-9:
                    self.util[j] += task.demand
                    self.running.append(RunningTask(task, j, self.assign_step[task.id], task.service_len))
                else:
                    new_q.append(task)
            self.queues[j] = new_q

    def _check_timeout(self, t) -> float:
        """对仍滞留队列的任务做超时判定。"""
        penalty = 0.0
        for j in range(N_CLUSTERS):
            q = self.queues[j]
            keep = []
            for task in q:
                waited = t - self.assign_step[task.id]
                if waited >= task.latency_budget:
                    penalty -= self.timeout_penalty
                    self._drop(task, reason="timeout")
                else:
                    keep.append(task)
            self.queues[j] = keep
        return penalty

    def _drop(self, task: Task, reason: str):
        self.dropped.append(task)

    # ------------------------------------------------------------------
    # 绩效统计
    # ------------------------------------------------------------------
    def metrics(self) -> dict:
        total = len(self.tasks)
        done_cnt = len(self.completed)
        total_value = sum(t.value for t in self.completed)
        # 总收益 = 完成价值 - 能耗成本 - 超时惩罚
        energy = sum(CLUSTERS[self.assigned_cluster[t.id]].price * t.demand * t.service_len
                     for t in self.completed)
        penalty = self.timeout_penalty * len(self.dropped)
        net = total_value - energy - penalty
        avg_lat = float(np.mean(self.latency_log)) if self.latency_log else 0.0
        return {
            "total": total,
            "completed": done_cnt,
            "dropped": len(self.dropped),
            "completion_rate": done_cnt / max(total, 1),
            "total_value": round(total_value, 1),
            "energy_cost": round(energy, 1),
            "net_reward": round(net, 1),
            "avg_latency": round(avg_lat, 2),
        }


def run_simulation(env: SchedulerEnv, policy, seed: int = 42, total_steps: int | None = None) -> dict:
    """用给定策略完整跑一遍仿真，返回绩效指标。"""
    if total_steps is None:
        total_steps = env.total_steps
    env.reset(seed=seed)
    for _ in range(total_steps):
        _, _, done, _ = env.step(policy)
        if done:
            break
    return env.metrics()
