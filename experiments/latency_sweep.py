# -*- coding: utf-8 -*-
"""
experiments/latency_sweep.py
=============================================================================
时延代价标定实验（补充实验）
-------------------------------------------------------------------------
动机：主实验的时延成本按 (RTT_ms/100)*0.5 计，仅占任务价值的 0.02%–1.7%，
导致"A 类任务强制东部就近"的动作掩码成为负贡献。本实验扫描时延成本权重
latency_weight，观察掩码的边际作用何时由负转正，从而给出该结论的适用边界，
而不是把"掩码无效"当成普适结论。

协议：每个权重下分别训练 掩码开 / 掩码关 两个 IDQN（其余配置同主实验默认值），
每个模型在 5 个种子上评估，评估环境的 latency_weight 与训练时一致。

输出：
    results/latency_sweep.csv
    figures/latency_sweep.png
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
from agents.dqn_agent import MultiAgentDQN
from utils.plotting import plot_latency_sweep

WEIGHTS = [0.5, 5.0, 20.0, 50.0]


def make_env(steps, seed, lw, mask):
    return SchedulerEnv(total_steps=steps, seed=seed, base_rate=5.0,
                        timeout_penalty=30.0, congestion_weight=0.8,
                        latency_weight=lw, use_action_mask=mask)


def train(steps, episodes, seed, lw, mask):
    env = make_env(steps, seed, lw, mask)
    agent = MultiAgentDQN(state_dim=57, n_actions=10, seed=seed, double_dqn=True)
    curve = []
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        ep_reward = 0.0
        for _ in range(env.total_steps):
            new_tasks = env.begin_step()
            n_tasks = len(new_tasks)
            for task in new_tasks:
                owner = env.get_task_owner(task)
                s = env.get_state_vector(task, owner)
                m = env.action_mask(task)
                a = agent.select_action(s, m)
                r = env.apply_decision(task, a)
                s_next = env.get_state_vector(task, owner)
                agent.store(s, a, r, s_next, m, done=False)
                ep_reward += r
                agent.update()
            bonus = env.advance()
            ep_reward += bonus
            if n_tasks > 0:
                agent.buffer.add_reward_to_last(n_tasks, bonus / n_tasks)
        agent.decay_epsilon()
        curve.append(ep_reward)
    return agent, curve


class PolicyWrapper:
    def __init__(self, agent):
        self.agent = agent

    def __call__(self, task, obs, env):
        owner = env.get_task_owner(task)
        s = env.get_state_vector(task, owner)
        m = env.action_mask(task)
        return self.agent.select_action(s, m, eval_mode=True)


def evaluate(agent, steps, runs, seed, lw, mask):
    env = make_env(steps, seed, lw, mask)
    policy = PolicyWrapper(agent)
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

    rows = []
    for lw in WEIGHTS:
        for mask in (True, False):
            tag = "mask_on" if mask else "mask_off"
            print(f"\n=== latency_weight={lw}  {tag} ===", flush=True)
            agent, curve = train(args.steps, args.episodes, args.seed, lw, mask)
            agent.save(os.path.join(results_dir, f"latency_lw{lw}_{tag}.pt"))
            avg, std = evaluate(agent, args.steps, args.runs, args.seed, lw, mask)
            rows.append({"latency_weight": lw, "mask": tag,
                         **{f"{k}_mean": avg[k] for k in avg},
                         **{f"{k}_std": std[k] for k in std}})
            print(f"  lw={lw:5.1f} {tag:9s} 完成率={avg['completion_rate']:.3f}"
                  f" 净收益={avg['net_reward']:.0f} 时延={avg['avg_latency']:.2f}", flush=True)

    csv_path = os.path.join(results_dir, "latency_sweep.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\n指标已保存: {csv_path}")

    # 图：完成率、净收益随权重变化，两条线（掩码开/关）
    plot_latency_sweep(csv_path, os.path.join(fig_dir, "latency_sweep.png"))
    print("图已保存: figures/latency_sweep.png")


if __name__ == "__main__":
    main()
