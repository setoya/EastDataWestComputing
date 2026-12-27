# -*- coding: utf-8 -*-
"""精确复刻 update 内部计算（按步推进，避免死循环）"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from environment.scheduler_env import SchedulerEnv
from agents.dqn_agent import MultiAgentDQN

env = SchedulerEnv(total_steps=200, seed=42, base_rate=5.0,
                   timeout_penalty=30.0, congestion_weight=0.8)
agent = MultiAgentDQN(state_dim=57, n_actions=10, seed=42)
env.reset(seed=42)
for step in range(200):
    for task in env.begin_step():
        owner = env.get_task_owner(task)
        s = env.get_state_vector(task, owner)
        mask = env.action_mask(task)
        a = agent.select_action(s, mask)
        r = env.apply_decision(task, a)
        agent.store(s, a, r, env.get_state_vector(task, owner), mask, done=False)
        agent.update()
    env.advance()

s, a, r, ns, m, d = agent.buffer.sample(256)
with torch.no_grad():
    q_sa = agent.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
    q_next_raw = agent.q_target(ns)
    q_next = q_next_raw.masked_fill(~m, -1e9)
    max_q_next = q_next.max(1).values
    target = r + agent.gamma * max_q_next * (1 - d)
    loss = F.mse_loss(q_sa, target)

print("mask shape:", tuple(m.shape), "dtype:", m.dtype)
print("每行有效动作数: min=%d max=%d" % (m.sum(1).min(), m.sum(1).max()))
print("全掩码行数:", int((m.sum(1) == 0).sum()))
print("q_sa   : min=%.4g max=%.4g" % (q_sa.min(), q_sa.max()))
print("q_next_raw: min=%.4g max=%.4g" % (q_next_raw.min(), q_next_raw.max()))
print("max_q_next: min=%.4g max=%.4g" % (max_q_next.min(), max_q_next.max()))
print("target : min=%.4g max=%.4g" % (target.min(), target.max()))
print("|target|>1e6 样本数:", int((target.abs() > 1e6).sum()))
print("loss   : %.6g" % float(loss))
print("reward : min=%.2f max=%.2f" % (r.min(), r.max()))
print("最近一次 update 记录的 loss:", agent.loss_log[-1] if agent.loss_log else None)
