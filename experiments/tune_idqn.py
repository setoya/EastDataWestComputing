# -*- coding: utf-8 -*-
"""
experiments/tune_idqn.py
=============================================================================
IDQN 调优对比实验：在同一仿真环境下对比四组配置
    C0_baseline : 原始 IDQN（普通 DQN，默认奖励权重）
    C1_double   : Double DQN（缓解 Q 值过估计）
    C2_reward   : 奖励权重调优（提高超时惩罚、拥塞惩罚）
    C3_full     : 奖励调优 + Double DQN 组合
输出：
    results/tune_metrics.csv   各组 5 种子平均指标
    figures/tune_compare.png   完成率 / 净收益 / 时延对比图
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
from utils.plotting import plot_tune_compare


# 四组配置：环境奖励参数 + 智能体参数
CONFIGS = {
    "C0_baseline": dict(
        env=dict(timeout_penalty=30.0, congestion_weight=0.8),
        agent=dict(double_dqn=False),
    ),
    "C1_double": dict(
        env=dict(timeout_penalty=30.0, congestion_weight=0.8),
        agent=dict(double_dqn=True),
    ),
    "C2_reward": dict(
        env=dict(timeout_penalty=40.0, congestion_weight=1.0),
        agent=dict(double_dqn=False),
    ),
    "C3_full": dict(
        env=dict(timeout_penalty=40.0, congestion_weight=1.0),
        agent=dict(double_dqn=True),
    ),
}


def train_config(env_kwargs, agent_kwargs, episodes, steps, seed):
    """按配置训练一个 IDQN，返回 (agent, 训练奖励曲线)。"""
    env = SchedulerEnv(total_steps=steps, seed=seed, base_rate=5.0, **env_kwargs)
    agent = MultiAgentDQN(
        state_dim=57, n_actions=10, seed=seed, **agent_kwargs,
    )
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
                mask = env.action_mask(task)
                a = agent.select_action(s, mask)
                r = env.apply_decision(task, a)
                s_next = env.get_state_vector(task, owner)
                agent.store(s, a, r, s_next, mask, done=False)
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
    """把训练好的智能体包装成环境可用策略。"""
    def __init__(self, agent):
        self.agent = agent

    def __call__(self, task, obs, env):
        owner = env.get_task_owner(task)
        s = env.get_state_vector(task, owner)
        mask = env.action_mask(task)
        return self.agent.select_action(s, mask, eval_mode=True)


def evaluate(agent, env_kwargs, runs, steps, seed):
    """多随机种子评估，返回 (avg, std) 字典。"""
    env = SchedulerEnv(total_steps=steps, seed=seed, base_rate=5.0, **env_kwargs)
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
    curves = {}
    for name, cfg in CONFIGS.items():
        print(f"\n=== 训练 {name} ===")
        agent, curve = train_config(cfg["env"], cfg["agent"],
                                    args.episodes, args.steps, args.seed)
        agent.save(os.path.join(results_dir, f"tune_{name}.pt"))
        avg, std = evaluate(agent, cfg["env"], args.runs, args.steps, args.seed)
        curves[name] = curve
        rows.append({"config": name,
                     **{f"{k}_mean": avg[k] for k in avg},
                     **{f"{k}_std": std[k] for k in std}})
        print(f"{name:12s} 完成率={avg['completion_rate']:.3f}±{std['completion_rate']:.3f} "
              f"| 净收益={avg['net_reward']:.1f} | 能耗={avg['energy_cost']:.1f} "
              f"| 时延={avg['avg_latency']:.2f}")

    # 保存 CSV
    csv_path = os.path.join(results_dir, "tune_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\n指标已保存: {csv_path}")

    # 对比图：完成率 / 净收益 / 时延
    plot_tune_compare(csv_path, os.path.join(fig_dir, "tune_compare.png"))
    print("图已保存: figures/tune_compare.png")


if __name__ == "__main__":
    main()
