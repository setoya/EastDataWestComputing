# -*- coding: utf-8 -*-
"""统一绘图函数：只依赖 matplotlib / numpy 与 CSV，不依赖 PyTorch。

实验脚本在写出 CSV 后调用本模块作图；`tools/replot.py` 也可以在不训练的情况
下，直接读取 results/*.csv 重绘全部图表。
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


METRIC_TITLES = {
    "completion_rate": "任务完成率",
    "net_reward": "调度净收益",
    "avg_latency": "平均时延(时间步)",
    "energy_cost": "总能耗成本",
}
METRIC_YLABELS = {
    "completion_rate": "完成率",
    "net_reward": "净收益",
    "avg_latency": "时间步",
    "energy_cost": "能耗成本",
}


def setup_chinese_font():
    """优先使用系统中的中文字体，避免图表中文乱码。"""
    for name in ["Microsoft YaHei", "SimHei", "SimSun", "PingFang SC",
                 "Noto Sans CJK SC", "WenQuanYi Micro Hei"]:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [name]
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False


def _read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _plot_metric_grid(rows, name_key, metric_keys, out_png, colors, rotation,
                      suptitle=None, figsize=None, titles=None,
                      per_axis_color=False):
    """柱状对比图：每栏一个指标，柱顶标数值（含误差棒上方余量）。"""
    setup_chinese_font()
    names = [r[name_key] for r in rows]
    n = len(metric_keys)
    if figsize is None:
        figsize = (5 * n + (1 if n > 1 else 0), 5)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    else:
        axes = list(axes)

    for idx, (ax, key) in enumerate(zip(axes, metric_keys)):
        vals = [float(r[f"{key}_mean"]) for r in rows]
        errs = [float(r[f"{key}_std"]) for r in rows]
        color = colors[idx] if per_axis_color else colors
        ax.bar(range(len(names)), vals, yerr=errs, color=color, alpha=0.88,
               capsize=5, edgecolor="black", linewidth=0.6)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=rotation,
                           ha="right" if rotation else "center")
        for i, (v, e) in enumerate(zip(vals, errs)):
            fmt = f"{v:.2f}" if key == "completion_rate" else f"{v:.0f}"
            ax.text(i, v + e, fmt, ha="center", va="bottom", fontsize=10)
        ax.set_title(titles[idx] if titles else METRIC_TITLES.get(key, key))
        ax.set_ylabel(METRIC_YLABELS.get(key, ""))
        ax.grid(axis="y", alpha=0.3)
        if key == "completion_rate":
            # 上限按数据自适应：历史版本固定 0.8 会把 0.906/0.955 等数据裁掉。
            top = max(v + e for v, e in zip(vals, errs)) if vals else 1.0
            ax.set_ylim(0, min(1.0, max(0.8, top * 1.15)))
        else:
            # 给柱顶数值留出空间（无论误差棒是否很大）。
            ax.margins(y=0.18)

    if suptitle:
        fig.suptitle(suptitle, fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_train_curve(train_csv, out_png):
    """IDQN 训练收敛曲线（原始奖励 + 滑动平均）。"""
    setup_chinese_font()
    data = np.loadtxt(train_csv, delimiter=",", skiprows=1)
    ep = data[:, 0]
    rew = data[:, 1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ep, rew, color="#2a6f97", lw=1.8, label="episode 累计奖励")
    if len(rew) > 20:
        k = max(1, len(rew) // 40)
        kernel = np.ones(k) / k
        smooth = np.convolve(rew, kernel, mode="valid")
        ax.plot(ep[k - 1:], smooth, color="#e07b39", lw=2.4, label="滑动平均")
    ax.set_xlabel("训练轮次 episode")
    ax.set_ylabel("累计奖励")
    ax.set_title("IDQN 多智能体强化学习训练收敛曲线")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_eval_compare(eval_csv, out_png):
    """8.1：规则基线 vs 默认 IDQN。"""
    rows = _read_csv(eval_csv)
    _plot_metric_grid(
        rows, "strategy", ["completion_rate", "net_reward"], out_png,
        colors=["#8ecae6", "#83c5be", "#ffb703", "#e63946"],
        rotation=12, figsize=(13, 5),
        titles=["任务完成率对比", "调度净收益对比（价值−成本−惩罚）"],
    )


def plot_tune_compare(tune_csv, out_png):
    """8.2：IDQN 四组配置调优对比。"""
    rows = _read_csv(tune_csv)
    _plot_metric_grid(
        rows, "config", ["completion_rate", "net_reward", "avg_latency"],
        out_png,
        colors=["#8ecae6", "#4F6B9A", "#9A6A2F", "#A14E50"],
        rotation=15, figsize=(15, 5),
        suptitle="IDQN 调优对比：奖励权重与 Double DQN 的影响",
    )


def plot_qmix_compare(qmix_csv, out_png):
    """8.3：规则基线 / IDQN / QMIX（默认配置）。"""
    rows = _read_csv(qmix_csv)
    _plot_metric_grid(
        rows, "policy",
        ["completion_rate", "net_reward", "avg_latency", "energy_cost"],
        out_png,
        colors=["#8ecae6", "#90be6d", "#f9c74f", "#4F6B9A", "#A14E50"],
        rotation=20, figsize=(20, 5),
        suptitle="规则基线 / IDQN / QMIX 调度性能对比",
    )


def plot_tuned_compare(tuned_csv, out_png):
    """8.3 补充：统一评测环境下的 IDQN(C3 调优) vs QMIX。"""
    rows = _read_csv(tuned_csv)
    _plot_metric_grid(
        rows, "policy",
        ["completion_rate", "net_reward", "avg_latency", "energy_cost"],
        out_png,
        colors=["#8ecae6", "#90be6d", "#f9c74f", "#4F6B9A", "#A14E50"],
        rotation=20, figsize=(20, 5),
        suptitle="统一评测环境：IDQN(C3 调优) 与 QMIX 对比",
    )


def plot_ablation(ablation_csv, out_png):
    """8.5：组件消融。"""
    rows = _read_csv(ablation_csv)
    _plot_metric_grid(
        rows, "variant", ["completion_rate", "net_reward", "avg_latency"],
        out_png,
        colors=["#4F6B9A", "#9A6A2F", "#A14E50"],
        rotation=0, figsize=(15, 5), per_axis_color=True,
        suptitle="消融实验：各组件对 IDQN 调度性能的影响",
    )


def plot_sensitivity(ratio_csv, load_csv, out_png):
    """8.4：任务占比 / 负载强度敏感性（2×2 折线图）。"""
    setup_chinese_font()
    style = {"就近优先": ("#8ecae6", "o"), "算力优先": ("#90be6d", "s"),
             "混合启发式": ("#f9c74f", "^"), "IDQN": ("#4F6B9A", "D"),
             "QMIX": ("#A14E50", "v")}
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    datasets = [
        (_read_csv(ratio_csv), "a_ratio", "A 类任务占比"),
        (_read_csv(load_csv), "base_rate", "负载强度 base_rate"),
    ]
    for col, (rows, dim, xlabel) in enumerate(datasets):
        for row_idx, metric in enumerate(["completion_rate", "net_reward"]):
            ax = axes[row_idx][col]
            for name, (color, mk) in style.items():
                pts = sorted((float(r[dim]), float(r[metric]))
                             for r in rows if r["policy"] == name)
                if not pts:
                    continue
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=color, marker=mk, label=name,
                        linewidth=1.8, markersize=7)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("完成率" if metric == "completion_rate" else "净收益")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9)
            if metric == "completion_rate":
                # QMIX 最高 0.955，原固定 0.8 会直接裁掉顶部数据。
                ax.set_ylim(0, 1.0)
            else:
                ax.margins(y=0.12)
    fig.suptitle("任务占比与负载强度敏感性分析", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_latency_sweep(latency_csv, out_png):
    """8.6：时延成本权重扫描（掩码开 / 关）。"""
    setup_chinese_font()
    rows = _read_csv(latency_csv)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, key, title in zip(axes, ["completion_rate", "net_reward"],
                              ["任务完成率", "调度净收益"]):
        for tag, color, label, mk in [
            ("mask_on", "#4F6B9A", "掩码开（强制就近）", "o"),
            ("mask_off", "#A14E50", "掩码关", "s"),
        ]:
            pts = sorted((float(r["latency_weight"]), float(r[f"{key}_mean"]))
                         for r in rows if r["mask"] == tag)
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker=mk, color=color, label=label, linewidth=2)
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.3f}" if key == "completion_rate" else f"{y:.0f}",
                            (x, y), textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel("时延成本权重 latency_weight（对数轴）")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
        # 给最高点上方数值标签留出空间（原版顶部标签贴边/被裁）。
        ax.margins(x=0.10, y=0.18)
    fig.suptitle("时延代价标定：动作掩码的边际作用随权重变化", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_all(results_dir, figures_dir):
    """按固定顺序、仅用 CSV 重绘全部 8 张图，返回生成的文件路径列表。"""
    os.makedirs(figures_dir, exist_ok=True)

    def r(name):
        return os.path.join(results_dir, name)

    def f(name):
        return os.path.join(figures_dir, name)

    jobs = [
        ("train_curve.csv", "train_curve.png", plot_train_curve),
        ("eval_metrics.csv", "compare.png", plot_eval_compare),
        ("tune_metrics.csv", "tune_compare.png", plot_tune_compare),
        ("compare_qmix.csv", "compare_qmix.png", plot_qmix_compare),
        ("compare_tuned.csv", "compare_tuned.png", plot_tuned_compare),
        ("ablation_metrics.csv", "ablation.png", plot_ablation),
        ("latency_sweep.csv", "latency_sweep.png", plot_latency_sweep),
    ]
    outputs = []
    for src, dst, fn in jobs:
        src_path = r(src)
        if not os.path.exists(src_path):
            raise FileNotFoundError(f"缺少结果文件，无法重绘 {dst}: {src_path}")
        out_path = f(dst)
        fn(src_path, out_path)
        outputs.append(out_path)

    out_path = f("sensitivity.png")
    plot_sensitivity(r("sensitivity_ratio.csv"), r("sensitivity_load.csv"), out_path)
    outputs.append(out_path)
    return outputs
