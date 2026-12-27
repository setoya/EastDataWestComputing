# -*- coding: utf-8 -*-
"""诊断：TD 损失分布 + 已训练模型的 Q 值量级"""
import os, sys
import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from environment.scheduler_env import SchedulerEnv
from agents.dqn_agent import MultiAgentDQN

SEED = 42
env = SchedulerEnv(total_steps=200, seed=SEED, base_rate=5.0,
                   timeout_penalty=30.0, congestion_weight=0.8)
agent = MultiAgentDQN(state_dim=57, n_actions=10, seed=SEED)
for ep in range(10):
    env.reset(seed=SEED + ep)
    for _ in range(env.total_steps):
        for task in env.begin_step():
            owner = env.get_task_owner(task)
            s = env.get_state_vector(task, owner)
            mask = env.action_mask(task)
            a = agent.select_action(s, mask)
            r = env.apply_decision(task, a)
            agent.store(s, a, r, env.get_state_vector(task, owner), mask, done=False)
            agent.update()
        bonus = env.advance()

L = np.array(agent.loss_log, dtype=float)
print("updates:", len(L))
for p in [0, 50, 90, 99, 100]:
    print(f"  loss p{p} = {np.percentile(L, p):.6g}")

# 已训练模型的 Q 值量级
m = MultiAgentDQN(state_dim=57, n_actions=10, seed=SEED)
m.load(os.path.join(BASE, "results", "idqn_model.pt"))
states = []
env2 = SchedulerEnv(total_steps=200, seed=42, base_rate=5.0)
env2.reset(seed=42)
for _ in range(1):
    for task in env2.begin_step():
        states.append(env2.get_state_vector(task, env2.get_task_owner(task)))
S = torch.FloatTensor(np.stack(states))
with torch.no_grad():
    q = m.q(S)
print("model Q: min=%.3f  mean=%.3f  max=%.3f  (n=%d)" % (q.min(), q.mean(), q.max(), len(states)))
print("reward 量级参考：单任务 value = demand*slen*unit_value ≈ 30~150；timeout_penalty = -30")
