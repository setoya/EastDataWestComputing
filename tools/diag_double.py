# -*- coding: utf-8 -*-
"""验证假设：Double DQN 的 argmax 未考虑动作掩码，导致 target 落到 -1e9"""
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
agent = MultiAgentDQN(state_dim=57, n_actions=10, seed=42)  # double_dqn 默认 True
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
    q_next = agent.q_target(ns).masked_fill(~m, -1e9)

    best_a_raw = agent.q(ns).argmax(1)                       # 当前代码：不看掩码
    picked_ok = m.gather(1, best_a_raw.unsqueeze(1)).squeeze(1)
    t_buggy = r + agent.gamma * q_next.gather(1, best_a_raw.unsqueeze(1)).squeeze(1)

    best_a_fix = agent.q(ns).masked_fill(~m, -1e9).argmax(1)  # 修正：先屏蔽再取 argmax
    t_fixed = r + agent.gamma * q_next.gather(1, best_a_fix.unsqueeze(1)).squeeze(1)

    t_plain = r + agent.gamma * q_next.max(1).values

    print("样本数 256；在线网络 argmax 选中被屏蔽动作的比例：%.1f%%" %
          (100.0 * (~picked_ok).float().mean()))
    print("当前实现(Double,未屏蔽argmax) target: min=%.4g max=%.4g  loss=%.4g" %
          (t_buggy.min(), t_buggy.max(), F.mse_loss(q_sa, t_buggy)))
    print("修正后(Double,先屏蔽)        target: min=%.4g max=%.4g  loss=%.4g" %
          (t_fixed.min(), t_fixed.max(), F.mse_loss(q_sa, t_fixed)))
    print("普通DQN(直接masked max)      target: min=%.4g max=%.4g  loss=%.4g" %
          (t_plain.min(), t_plain.max(), F.mse_loss(q_sa, t_plain)))
    print("Q(s,a) 量级: min=%.4g max=%.4g" % (q_sa.min(), q_sa.max()))
print("训练过程中记录的 loss: p50=%.4g  p99=%.4g  max=%.4g" %
      tuple(np.percentile(np.array(agent.loss_log), [50, 99, 100])))
