# -*- coding: utf-8 -*-
"""
experiments/sensitivity.py
=============================================================================
敏感性分析：考察任务结构与负载强度对调度性能的影响
维度一：A 类（时延敏感）任务占比 a_ratio = 0.30/0.45/0.55/0.70/0.85
维度二：负载强度 base_rate（每步到达任务数）= 3/4/5/6/7

做法：在默认场景（a_ratio=0.55, base_rate=5）训练 IDQN 与 QMIX，
再把各策略放到不同场景下评估，观察完成率 / 净收益随场景的变化趋势。
输出：
    results/sensitivity_ratio.csv    占比扫描结果
    results/sensitivity_load.csv     负载扫描结果
    figures/sensitivity.png          两张趋势图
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
from utils.plotting import plot_sensitivity


# ---------------------------------------------------------------------------
# 默认场景训练
# ---------------------------------------------------------------------------
def train_idqn(episodes, steps, seed, a_ratio=0.55, base_rate=5.0):
    env = SchedulerEnv(total_steps=steps, seed=seed, base_rate=base_rate,
                       a_ratio=a_ratio)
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


def train_qmix(episodes, steps, seed, a_ratio=0.55, base_rate=5.0):
    env = SchedulerEnv(total_steps=steps, seed=seed, base_rate=base_rate,
                       a_ratio=a_ratio)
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


def evaluate(policy, runs, steps, seed, a_ratio=0.55, base_rate=5.0):
    env = SchedulerEnv(total_steps=steps, seed=seed, base_rate=base_rate,
                       a_ratio=a_ratio)
    mets = [run_simulation(env, policy, seed=seed + k, total_steps=steps)
            for k in range(runs)]
    return {k: float(np.mean([m[k] for m in mets])) for k in mets[0]}


def scan(policies, key, values, runs, steps, seed, fixed):
    """沿某个维度扫描，返回 {策略名: [各场景指标]}。"""
    out = {name: [] for name in policies}
    for v in values:
        kwargs = dict(a_ratio=fixed["a_ratio"], base_rate=fixed["base_rate"])
        kwargs[key] = v
        for name, policy in policies.items():
            m = evaluate(policy, runs, steps, seed, **kwargs)
            out[name].append(m)
    return out


def save_csv(path, dim_name, values, out, metric="completion_rate"):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([dim_name, "policy", "completion_rate", "net_reward",
                    "avg_latency", "energy_cost"])
        for name, rows in out.items():
            for v, m in zip(values, rows):
                w.writerow([v, name, round(m["completion_rate"], 3),
                             round(m["net_reward"], 1), round(m["avg_latency"], 2),
                             round(m["energy_cost"], 1)])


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

    print("=== 默认场景训练 IDQN / QMIX ===")
    idqn = train_idqn(args.episodes, args.steps, args.seed)
    qmix = train_qmix(args.episodes, args.steps, args.seed)
    idqn.save(os.path.join(results_dir, "idqn_sensitivity.pt"))
    qmix.save(os.path.join(results_dir, "qmix_sensitivity.pt"))

    policies = {
        "就近优先": NearestFirst(),
        "算力优先": CapacityFirst(),
        "混合启发式": Hybrid(),
        "IDQN": IDQNPolicy(idqn),
        "QMIX": QMIXPolicy(qmix),
    }

    ratio_values = [0.30, 0.45, 0.55, 0.70, 0.85]
    load_values = [3, 4, 5, 6, 7]

    print("=== 扫描 A 类占比 ===")
    out_ratio = scan(policies, "a_ratio", ratio_values, args.runs, args.steps,
                     args.seed, dict(a_ratio=0.55, base_rate=5.0))
    save_csv(os.path.join(results_dir, "sensitivity_ratio.csv"),
             "a_ratio", ratio_values, out_ratio)

    print("=== 扫描负载强度 ===")
    out_load = scan(policies, "base_rate", load_values, args.runs, args.steps,
                    args.seed, dict(a_ratio=0.55, base_rate=5.0))
    save_csv(os.path.join(results_dir, "sensitivity_load.csv"),
             "base_rate", load_values, out_load)

    # 趋势图
    plot_sensitivity(os.path.join(results_dir, "sensitivity_ratio.csv"),
                     os.path.join(results_dir, "sensitivity_load.csv"),
                     os.path.join(fig_dir, "sensitivity.png"))
    print("图已保存: figures/sensitivity.png")


if __name__ == "__main__":
    main()
