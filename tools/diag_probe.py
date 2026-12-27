# -*- coding: utf-8 -*-
"""探针：训练最初几个 update 的 Q / 目标 / 奖励量级"""
import os, sys
import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from environment.scheduler_env import SchedulerEnv
from agents.dqn_agent import MultiAgentDQN

env = SchedulerEnv(total_steps=200, seed=42, base_rate=5.0,
                   timeout_penalty=30.0, congestion_weight=0.8)
agent = MultiAgentDQN(state_dim=57, n_actions=10, seed=42)
env.reset(seed=42)
rewards = []
probes = []
cnt = 0
while cnt < 2000 and len(probes) < 6:
    for task in env.begin_step():
        owner = env.get_task_owner(task)
        s = env.get_state_vector(task, owner)
        mask = env.action_mask(task)
        a = agent.select_action(s, mask)
        r = env.apply_decision(task, a)
        rewards.append(r)
        agent.store(s, a, r, env.get_state_vector(task, owner), mask, done=False)
        if len(agent.buffer) >= 256:
            before = agent.update()
            if before is not None and len(probes) < 6:
                S, A, R, NS, M, D = agent.buffer.sample(64)
                with torch.no_grad():
                    q = agent.q(S).gather(1, A.unsqueeze(1)).squeeze(1)
                    qn = agent.q_target(NS)
                    tgt = R + agent.gamma * qn.max(1).values
                probes.append((round(float(q.mean()), 3), round(float(tgt.mean()), 3),
                               round(float(R.mean()), 3), round(float(before), 6)))
        cnt += 1
    env.advance()

R = np.array(rewards, dtype=float)
print("reward: mean=%.2f  min=%.2f  max=%.2f  |r|>1000 占比=%.3f" %
      (R.mean(), R.min(), R.max(), float((np.abs(R) > 1000).mean())))
print("前 6 次 update：(Q(s,a)均值, target均值, 奖励均值, loss)")
for p in probes:
    print("   ", p)
