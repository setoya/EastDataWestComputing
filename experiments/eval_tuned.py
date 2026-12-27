# -*- coding: utf-8 -*-
"""
experiments/eval_tuned.py
=============================================================================
补充评估：把调优得到的 C3 配置（奖励调优 + Double DQN）作为 IDQN 的代表配置，
在统一的默认评测环境（timeout_penalty=30, congestion_weight=0.8）下与
QMIX、规则基线同台比较。

动机：
    5.4 若用未调优的 IDQN 与 QMIX 对比，等于让对手以弱配置出战，
    结论会高估算法差距。本脚本给出"IDQN 最优配置"的口径。

输出：
    results/compare_tuned.csv   各策略 5 种子平均
    figures/compare_tuned.png   统一环境下的对比图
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
from utils.plotting import plot_tuned_compare

EVAL_ENV = dict(timeout_penalty=30.0, congestion_weight=0.8)


class DQNPolicy:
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


def evaluate(policy, runs, steps, seed):
    env = SchedulerEnv(total_steps=steps, seed=seed, base_rate=5.0, **EVAL_ENV)
    mets = [run_simulation(env, policy, seed=seed + k, total_steps=steps)
            for k in range(runs)]
    avg = {k: float(np.mean([m[k] for m in mets])) for k in mets[0]}
    std = {k: float(np.std([m[k] for m in mets])) for k in mets[0]}
    return avg, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    results_dir = os.path.join(BASE_DIR, "results")
    policies = {
        "就近优先": NearestFirst(),
        "算力优先": CapacityFirst(),
        "混合启发式": Hybrid(),
    }

    dqn_path = os.path.join(results_dir, "tune_C3_full.pt")
    if os.path.exists(dqn_path):
        a = MultiAgentDQN(state_dim=57, n_actions=10, seed=args.seed)
        a.load(dqn_path)
        policies["IDQN(C3调优)"] = DQNPolicy(a)
    else:
        print(f"[跳过] 缺少模型 {dqn_path}")

    qmix_path = os.path.join(results_dir, "qmix_compare.pt")
    if os.path.exists(qmix_path):
        q = QMIXAgent(obs_dim=11, state_dim=57, n_agents=10, seed=args.seed)
        q.load(qmix_path)
        policies["QMIX"] = QMIXPolicy(q)
    else:
        print(f"[跳过] 缺少模型 {qmix_path}")

    rows = []
    for name, pol in policies.items():
        avg, std = evaluate(pol, args.runs, args.steps, args.seed)
        rows.append({"policy": name,
                     **{f"{k}_mean": avg[k] for k in avg},
                     **{f"{k}_std": std[k] for k in std}})
        print(f"{name:14s} 完成率={avg['completion_rate']:.3f}±{std['completion_rate']:.3f} "
              f"| 净收益={avg['net_reward']:9.1f} | 能耗={avg['energy_cost']:8.1f} "
              f"| 时延={avg['avg_latency']:5.2f}")

    out = os.path.join(results_dir, "compare_tuned.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"已保存: {out}")

    fig_dir = os.path.join(BASE_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fig_path = os.path.join(fig_dir, "compare_tuned.png")
    plot_tuned_compare(out, fig_path)
    print(f"图已保存: {fig_path}")


if __name__ == "__main__":
    main()
