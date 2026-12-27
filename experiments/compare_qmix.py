# -*- coding: utf-8 -*-
"""
experiments/compare_qmix.py
=============================================================================
IDQN（参数共享独立 DQN）与 QMIX（值分解）在同一仿真环境下对比，
并与三类规则基线并列。
输出：
    results/compare_qmix.csv    各策略 5 种子平均指标
    figures/compare_qmix.png   完成率 / 净收益 / 时延 / 能耗对比图
=============================================================================
"""
import os
import sys
import csv
import argparse
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from environment.scheduler_env import SchedulerEnv, run_simulation
from environment.baselines import NearestFirst, CapacityFirst, Hybrid
from agents.dqn_agent import MultiAgentDQN
from agents.qmix_agent import QMIXAgent
from utils.plotting import plot_qmix_compare


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
def train_idqn(env_kwargs, episodes, steps, seed):
    env = SchedulerEnv(total_steps=steps, seed=seed, base_rate=5.0, **env_kwargs)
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
    return agent


def train_qmix(env_kwargs, episodes, steps, seed):
    env = SchedulerEnv(total_steps=steps, seed=seed, base_rate=5.0, **env_kwargs)
    agent = QMIXAgent(obs_dim=11, state_dim=57, n_agents=10, seed=seed)
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        for _ in range(env.total_steps):
            new_tasks = env.begin_step()
            for task in new_tasks:
                owner = env.get_task_owner(task)
                s = env.get_state_vector(task, owner)
                lo = env.get_local_observations(task)
                mask = env.action_mask(task)
                a = agent.select_action(lo, mask)
                r = env.apply_decision(task, a)
                s_next = env.get_state_vector(task, owner)
                lo_next = env.get_local_observations(task)
                agent.store(s, lo, a, r, s_next, lo_next, mask, done=False)
                agent.update()
            bonus = env.advance()
            if new_tasks:
                agent.buffer.add_reward_to_last(len(new_tasks), bonus / len(new_tasks))
        agent.decay_epsilon()
    return agent


# ---------------------------------------------------------------------------
# 策略包装
# ---------------------------------------------------------------------------
class IDQNPolicy:
    def __init__(self, agent):
        self.agent = agent

    def __call__(self, task, obs, env):
        owner = env.get_task_owner(task)
        s = env.get_state_vector(task, owner)
        mask = env.action_mask(task)
        return self.agent.select_action(s, mask, eval_mode=True)


class QMIXPolicy:
    def __init__(self, agent):
        self.agent = agent

    def __call__(self, task, obs, env):
        lo = env.get_local_observations(task)
        mask = env.action_mask(task)
        return self.agent.select_action(lo, mask, eval_mode=True)


def evaluate(policy, env_kwargs, runs, steps, seed):
    env = SchedulerEnv(total_steps=steps, seed=seed, base_rate=5.0, **env_kwargs)
    mets = [run_simulation(env, policy, seed=seed + k, total_steps=steps)
            for k in range(runs)]
    avg = {k: float(np.mean([m[k] for m in mets])) for k in mets[0]}
    std = {k: float(np.std([m[k] for m in mets])) for k in mets[0]}
    return avg, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    results_dir = os.path.join(BASE_DIR, "results")
    fig_dir = os.path.join(BASE_DIR, "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    env_kwargs = dict(timeout_penalty=30.0, congestion_weight=0.8)

    print("=== 训练 IDQN ===")
    idqn = train_idqn(env_kwargs, args.episodes, args.steps, args.seed)
    print("=== 训练 QMIX ===")
    qmix = train_qmix(env_kwargs, args.episodes, args.steps, args.seed)

    # 保存模型，便于他人复现评估结果而无需重新训练
    idqn.save(os.path.join(results_dir, "idqn_compare.pt"))
    qmix.save(os.path.join(results_dir, "qmix_compare.pt"))
    print("模型已保存: results/idqn_compare.pt, results/qmix_compare.pt")

    policies = {
        "就近优先": NearestFirst(),
        "算力优先": CapacityFirst(),
        "混合启发式": Hybrid(),
        "IDQN": IDQNPolicy(idqn),
        "QMIX": QMIXPolicy(qmix),
    }

    rows = []
    for name, policy in policies.items():
        avg, std = evaluate(policy, env_kwargs, args.runs, args.steps, args.seed)
        rows.append({"policy": name,
                     **{f"{k}_mean": avg[k] for k in avg},
                     **{f"{k}_std": std[k] for k in std}})
        print(f"{name:8s} 完成率={avg['completion_rate']:.3f}±{std['completion_rate']:.3f} "
              f"| 净收益={avg['net_reward']:.1f} | 能耗={avg['energy_cost']:.1f} "
              f"| 时延={avg['avg_latency']:.2f}")

    csv_path = os.path.join(results_dir, "compare_qmix.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\n指标已保存: {csv_path}")

    # 对比图
    plot_qmix_compare(csv_path, os.path.join(fig_dir, "compare_qmix.png"))
    print("图已保存: figures/compare_qmix.png")


if __name__ == "__main__":
    main()
