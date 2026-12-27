# -*- coding: utf-8 -*-
"""可复现性自检：环境确定性 + 训练确定性"""
import os, sys, json
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from environment.scheduler_env import SchedulerEnv, run_simulation
from environment.baselines import NearestFirst, CapacityFirst, Hybrid
from agents.dqn_agent import MultiAgentDQN

SEEDS = [42, 43, 44, 45, 46]


def eval_policy(policy):
    env = SchedulerEnv(total_steps=200, seed=42, base_rate=5.0,
                       timeout_penalty=30.0, congestion_weight=0.8)
    return [run_simulation(env, policy, seed=s, total_steps=200) for s in SEEDS]


out = {}
for name, pol in [("nearest", NearestFirst()), ("capacity", CapacityFirst())]:
    mets = eval_policy(pol)
    out[name] = [[round(m["completion_rate"], 10), round(m["net_reward"], 6)] for m in mets]

# 训练确定性：30 episode 的小规模训练，看两次是否一致
def train_once(seed=42, episodes=30):
    env = SchedulerEnv(total_steps=200, seed=seed, base_rate=5.0,
                       timeout_penalty=30.0, congestion_weight=0.8)
    agent = MultiAgentDQN(state_dim=57, n_actions=10, seed=seed)
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        for _ in range(env.total_steps):
            new_tasks = env.begin_step()
            for task in new_tasks:
                owner = env.get_task_owner(task)
                s = env.get_state_vector(task, owner)
                mask = env.action_mask(task)
                a = agent.select_action(s, mask)
                r = env.apply_decision(task, a)
                s_next = env.get_state_vector(task, owner)
                agent.store(s, a, r, s_next, mask, done=False)
                agent.update()
            bonus = env.advance()
            if new_tasks:
                agent.buffer.add_reward_to_last(len(new_tasks), bonus / len(new_tasks))
        agent.decay_epsilon()
    return sum(agent.loss_log) if agent.loss_log else 0.0, len(agent.loss_log)


loss_a, n_a = train_once()
out["train"] = [round(loss_a, 8), n_a]
print(json.dumps(out, ensure_ascii=False, sort_keys=True))
