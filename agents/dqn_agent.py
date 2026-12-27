# -*- coding: utf-8 -*-
"""
dqn_agent.py
=============================================================================
多智能体强化学习（MARL）初步实现 —— 参数共享的独立 DQN（IDQN）
=============================================================================
设计说明：
    - 每个算力节点集群视为一个决策智能体（agent），共 10 个智能体；
    - 各智能体共享同一个 Q 网络参数（参数共享，Parameter Sharing），
      通过“决策者 one-hot 编码”区分不同节点角色——这是 MARL 中
      提升样本效率的常见做法，同时各智能体仍依据自身局部观测独立决策；
    - 任务归属：A 类（延迟敏感）由最近东部节点智能体决策；
      B 类（算力密集）按剩余算力比例在西部节点中抽样决定归属；
    - 学习算法：DQN + 经验回放 + 目标网络 + epsilon-greedy 探索，
      动作空间 = 选择目标集群（10 个），用动作掩码约束 A 类只能选东部。
=============================================================================
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque


# ---------------------------------------------------------------------------
# 神经网络：Q 网络
# ---------------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int,
                 hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# 经验回放缓冲
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, mask, done):
        self.buffer.append((state, action, reward, next_state, mask, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        s = torch.FloatTensor(np.stack([x[0] for x in batch]))
        a = torch.LongTensor(np.array([x[1] for x in batch]))
        r = torch.FloatTensor(np.array([x[2] for x in batch]))
        ns = torch.FloatTensor(np.stack([x[3] for x in batch]))
        m = torch.BoolTensor(np.stack([x[4] for x in batch]))
        d = torch.FloatTensor(np.array([1.0 if x[5] else 0.0 for x in batch]))
        return s, a, r, ns, m, d

    def __len__(self):
        return len(self.buffer)

    def add_reward_to_last(self, n: int, delta: float):
        """把延迟结算的奖励（如超时惩罚）分摊到最近 n 条 transition。"""
        items = list(self.buffer)
        k = min(n, len(items))
        for i in range(1, k + 1):
            st, ac, rw, ns, mk, dn = items[-i]
            items[-i] = (st, ac, rw + delta, ns, mk, dn)
        self.buffer = deque(items, maxlen=self.buffer.maxlen)


# ---------------------------------------------------------------------------
# 多智能体调度智能体（参数共享 IDQN）
# ---------------------------------------------------------------------------
class MultiAgentDQN:
    """多节点共享参数的独立 DQN 调度智能体。"""

    def __init__(self,
                 state_dim: int,
                 n_actions: int,
                 lr: float = 1e-3,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05,
                 epsilon_decay: float = 0.999,
                 buffer_capacity: int = 100_000,
                 batch_size: int = 256,
                 target_update_freq: int = 200,
                 train_freq: int = 4,
                 double_dqn: bool = True,
                 device: str = "cpu",
                 seed: int = 0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.train_freq = train_freq
        self.double_dqn = double_dqn
        self.device = device

        self.q = QNetwork(state_dim, n_actions).to(device)
        self.q_target = QNetwork(state_dim, n_actions).to(device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)

        self.buffer = ReplayBuffer(buffer_capacity)
        self.update_counter = 0
        self.loss_log: list[float] = []

    # ------------------------------------------------------------------
    def select_action(self, state: np.ndarray, mask: np.ndarray, eval_mode: bool = False) -> int:
        """epsilon-greedy 选动作，mask 屏蔽非法节点（A 类仅东部）。"""
        if not eval_mode and np.random.rand() < self.epsilon:
            valid = np.where(mask)[0]
            return int(np.random.choice(valid))
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q = self.q(s).squeeze(0)
            q = q.masked_fill(~torch.BoolTensor(mask).to(self.device), -1e9)
            return int(q.argmax().item())

    def store(self, state, action, reward, next_state, mask, done):
        self.buffer.push(state, action, reward, next_state, mask, done)

    def update(self) -> float | None:
        """执行一次 Q 学习更新（若缓冲足够且到训练频率）。"""
        self.update_counter += 1
        if len(self.buffer) < self.batch_size:
            return None
        if self.update_counter % self.train_freq != 0:
            return None

        s, a, r, ns, m, d = self.buffer.sample(self.batch_size)
        s, a, r, ns, m, d = (x.to(self.device) for x in (s, a, r, ns, m, d))

        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            q_next = self.q_target(ns).masked_fill(~m, -1e9)
            if self.double_dqn:
                # 在线网络选动作，目标网络估价值，缓解 max 操作的过估计。
                # 注意：在线网络取 argmax 前必须先按动作掩码屏蔽非法动作，
                # 否则会选中被 masked_fill 成 -1e9 的动作，使目标值失真。
                best_a = self.q(ns).masked_fill(~m, -1e9).argmax(1)
                max_q_next = q_next.gather(1, best_a.unsqueeze(1)).squeeze(1)
            else:
                max_q_next = q_next.max(1).values
            target = r + self.gamma * max_q_next * (1 - d)

        loss = F.mse_loss(q_sa, target.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.loss_log.append(float(loss.item()))

        # 定期硬更新目标网络：每 target_update_freq 次更新复制一次参数
        if self.update_counter % self.target_update_freq == 0:
            self.q_target.load_state_dict(self.q.state_dict())

        # epsilon 衰减
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        return float(loss.item())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        torch.save({
            "q": self.q.state_dict(),
            "q_target": self.q_target.state_dict(),
            "opt": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.q.load_state_dict(ckpt["q"])
        self.q_target.load_state_dict(ckpt["q_target"])
        self.optimizer.load_state_dict(ckpt["opt"])
