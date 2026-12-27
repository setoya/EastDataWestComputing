# -*- coding: utf-8 -*-
"""
qmix_agent.py
=============================================================================
QMIX 值分解多智能体调度智能体
=============================================================================
与 IDQN 的区别：
    - IDQN：10 个节点共享一个动作价值网络，直接对 10 个动作输出 Q 值；
    - QMIX：每个节点先由共享的个体网络输出“承接该任务”的局部效用 q_i，
      再由一个带超网络的单调混合网络把 {q_1,...,q_10} 结合全局状态
      混合成联合价值 Q_tot。混合权重经绝对值约束，保证 Q_tot 对每个
      q_i 单调，因此各节点按局部效用独立择优与联合动作最优保持一致。

观测约定：
    - 局部观测 o_i：任务特征(7) + 节点 i 自身状态(利用率/队列/电价/剩余算力比, 4) = 11 维
    - 全局状态 s：57 维（复用环境状态向量）
    - 动作 a ∈ {0,...,9}：被选中承接任务的集群 id

已知局限（写作与答辩时必须如实说明）：
    当前环境每个任务到达时只由一个决策者智能体承接，其余节点不产生动作，
    因此 {q_1,...,q_10} 的混合用于“各节点效用的信用分配”，
    并不构成标准 QMIX 意义上的联合动作空间 Q_tot(s, u)。
    训练目标实际退化为对状态价值的拟合，动作由各节点局部效用独立择优给出。
=============================================================================
"""

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 个体网络：每个 agent 的局部效用网络（参数共享）
# ---------------------------------------------------------------------------
class AgentNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # 输入 (batch, n_agents, obs_dim) -> (batch, n_agents)
        return self.net(obs).squeeze(-1)


# ---------------------------------------------------------------------------
# 单调混合网络（QMIX Mixing Network）
# ---------------------------------------------------------------------------
class MixingNet(nn.Module):
    def __init__(self, n_agents: int, state_dim: int, hidden: int = 64):
        super().__init__()
        self.n_agents = n_agents
        self.hidden = hidden
        # 超网络：由全局状态生成混合层权重（取绝对值保证单调性）
        self.hyper_w1 = nn.Linear(state_dim, hidden * n_agents)
        self.hyper_w2 = nn.Linear(state_dim, hidden)
        self.hyper_b1 = nn.Linear(state_dim, hidden)
        self.hyper_b2 = nn.Sequential(nn.Linear(state_dim, hidden),
                                      nn.ReLU(),
                                      nn.Linear(hidden, 1))

    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """agent_qs: (batch, n_agents), state: (batch, state_dim) -> (batch,)"""
        bs = agent_qs.size(0)
        w1 = torch.abs(self.hyper_w1(state)).view(bs, self.n_agents, self.hidden)
        b1 = self.hyper_b1(state).view(bs, 1, self.hidden)
        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)

        w2 = torch.abs(self.hyper_w2(state)).view(bs, 1, self.hidden)
        b2 = self.hyper_b2(state).view(bs, 1, 1)
        q_tot = torch.bmm(hidden, w2.transpose(1, 2)) + b2
        return q_tot.squeeze(1).squeeze(1)


# ---------------------------------------------------------------------------
# 经验回放缓冲（存全局状态 + 各 agent 局部观测）
# ---------------------------------------------------------------------------
class QMixBuffer:
    def __init__(self, capacity: int = 100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, local_obs, action, reward, next_state,
             next_local_obs, mask, done):
        self.buffer.append((state, local_obs, action, reward, next_state,
                              next_local_obs, mask, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        s = torch.FloatTensor(np.stack([x[0] for x in batch]))
        lo = torch.FloatTensor(np.stack([x[1] for x in batch]))
        a = torch.LongTensor(np.array([x[2] for x in batch]))
        r = torch.FloatTensor(np.array([x[3] for x in batch]))
        ns = torch.FloatTensor(np.stack([x[4] for x in batch]))
        nlo = torch.FloatTensor(np.stack([x[5] for x in batch]))
        m = torch.BoolTensor(np.stack([x[6] for x in batch]))
        d = torch.FloatTensor(np.array([1.0 if x[7] else 0.0 for x in batch]))
        return s, lo, a, r, ns, nlo, m, d

    def __len__(self):
        return len(self.buffer)

    def add_reward_to_last(self, n: int, delta: float):
        items = list(self.buffer)
        k = min(n, len(items))
        for i in range(1, k + 1):
            st, lo, ac, rw, ns, nlo, mk, dn = items[-i]
            items[-i] = (st, lo, ac, rw + delta, ns, nlo, mk, dn)
        self.buffer = deque(items, maxlen=self.buffer.maxlen)


# ---------------------------------------------------------------------------
# QMIX 智能体
# ---------------------------------------------------------------------------
class QMIXAgent:
    def __init__(self,
                 obs_dim: int,
                 state_dim: int,
                 n_agents: int,
                 lr: float = 1e-3,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05,
                 epsilon_decay: float = 0.999,
                 buffer_capacity: int = 100_000,
                 batch_size: int = 256,
                 target_update_freq: int = 200,
                 train_freq: int = 4,
                 device: str = "cpu",
                 seed: int = 0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.n_agents = n_agents
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.train_freq = train_freq
        self.device = device

        self.agent_net = AgentNet(obs_dim).to(device)
        self.mixer = MixingNet(n_agents, state_dim).to(device)
        self.agent_target = AgentNet(obs_dim).to(device)
        self.mixer_target = MixingNet(n_agents, state_dim).to(device)
        self.agent_target.load_state_dict(self.agent_net.state_dict())
        self.mixer_target.load_state_dict(self.mixer.state_dict())

        self.optimizer = torch.optim.Adam(
            list(self.agent_net.parameters()) + list(self.mixer.parameters()),
            lr=lr)

        self.buffer = QMixBuffer(buffer_capacity)
        self.update_counter = 0
        self.loss_log: list[float] = []

    # ------------------------------------------------------------------
    def select_action(self, local_obs: np.ndarray, mask: np.ndarray,
                      eval_mode: bool = False) -> int:
        """按各节点局部效用择优；训练时 epsilon 随机探索。"""
        if not eval_mode and np.random.rand() < self.epsilon:
            valid = np.where(mask)[0]
            return int(np.random.choice(valid))
        with torch.no_grad():
            lo = torch.FloatTensor(local_obs).unsqueeze(0).to(self.device)
            q = self.agent_net(lo).squeeze(0)
            q = q.masked_fill(~torch.BoolTensor(mask).to(self.device), -1e9)
            return int(q.argmax().item())

    def store(self, state, local_obs, action, reward, next_state,
              next_local_obs, mask, done):
        self.buffer.push(state, local_obs, action, reward, next_state,
                           next_local_obs, mask, done)

    def update(self) -> float | None:
        self.update_counter += 1
        if len(self.buffer) < self.batch_size:
            return None
        if self.update_counter % self.train_freq != 0:
            return None

        s, lo, a, r, ns, nlo, m, d = self.buffer.sample(self.batch_size)
        s, lo, a, r, ns, nlo, m, d = (
            x.to(self.device) for x in (s, lo, a, r, ns, nlo, m, d))

        # 当前联合价值
        agent_qs = self.agent_net(lo)                      # (B, n_agents)
        q_tot = self.mixer(agent_qs, s)

        # 目标联合价值：目标个体网络 + 目标混合网络
        with torch.no_grad():
            agent_qs_next = self.agent_target(nlo)
            q_next_tot = self.mixer_target(agent_qs_next, ns)
            target = r + self.gamma * q_next_tot * (1 - d)

        loss = F.mse_loss(q_tot, target.detach())
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.agent_net.parameters()) + list(self.mixer.parameters()),
            10.0)
        self.optimizer.step()
        self.loss_log.append(float(loss.item()))

        if self.update_counter % self.target_update_freq == 0:
            self.agent_target.load_state_dict(self.agent_net.state_dict())
            self.mixer_target.load_state_dict(self.mixer.state_dict())

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        return float(loss.item())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        torch.save({
            "agent_net": self.agent_net.state_dict(),
            "mixer": self.mixer.state_dict(),
            "agent_target": self.agent_target.state_dict(),
            "mixer_target": self.mixer_target.state_dict(),
            "opt": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.agent_net.load_state_dict(ckpt["agent_net"])
        self.mixer.load_state_dict(ckpt["mixer"])
        self.agent_target.load_state_dict(ckpt["agent_target"])
        self.mixer_target.load_state_dict(ckpt["mixer_target"])
        self.optimizer.load_state_dict(ckpt["opt"])
