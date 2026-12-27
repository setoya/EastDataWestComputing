# -*- coding: utf-8 -*-
"""
topology.py
=============================================================================
“东数西算”跨区域算力调度仿真 —— 网络拓扑与节点定义
=============================================================================
本文件定义仿真中的两类实体：

1) 算力节点集群（cluster）：依据 2022 年 2 月国家发展改革委等部门联合印发的
   《关于同意在京津冀、长三角、粤港澳大湾区、成渝、内蒙古、贵州、甘肃、宁夏等
   8 地启动建设国家算力枢纽节点并规划 10 个国家数据中心集群的通知》构建，
   覆盖全部 10 个国家数据中心集群。

2) 用户请求源城市（city）：模拟东部算力需求侧的用户聚集地（金融、互联网、
   制造、科研等），任务从这些城市产生。

节点关键属性（模型化参数，相对规模）：
    - capacity    : 算力容量（单位：算力单元/时间步，西部集群普遍更大）
    - price       : 单位算力电力成本（元/算力单元·时间步，西部普遍更低）
    - region      : 东部（时延敏感）/ 西部（非实时绿色算力）
    - geo         : (纬度, 经度)，用于按大圆距离估算网络时延

说明：容量/电价等为便于仿真设置的相对量纲，取值参考了公开报道中各集群的
算力规模与绿电、电价特征（详见 README 中数据来源说明），用于刻画
“东部贴近用户、西部算力富余且成本低”的东数西算基本格局。
=============================================================================
"""

import math
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 基础几何与时延模型
# ---------------------------------------------------------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """计算两地理坐标点之间的大圆距离（公里）。"""
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


# 光纤中信号传播速度约 200,000 km/s（光速的 2/3），叠加骨干网络逐跳处理时延
FIBER_SPEED_KMS = 200_000.0     # km/s
HOP_DELAY_MS = 2.0              # 骨干网络逐跳基础处理时延（毫秒）


def estimate_rtt_ms(dist_km: float) -> float:
    """由两地距离估算端到端往返时延 RTT（毫秒）。"""
    one_way_ms = dist_km / FIBER_SPEED_KMS * 1000.0 + HOP_DELAY_MS
    return 2 * one_way_ms


# ---------------------------------------------------------------------------
# 实体定义
# ---------------------------------------------------------------------------

@dataclass
class Cluster:
    """算力节点集群。"""
    name: str                     # 集群名称
    hub: str                      # 所属国家算力枢纽
    region: str                   # "east" 东部 / "west" 西部
    city: str                     # 所在地市
    lat: float                    # 纬度
    lon: float                    # 经度
    capacity: float               # 算力容量（算力单元/时间步）
    price: float                  # 单位算力成本（元/算力单元·时间步）
    pue: float = 1.25             # 电源使用效率（模型参数）
    green_ratio: float = 0.5      # 绿电占比（模型参数）

    @property
    def is_east(self) -> bool:
        return self.region == "east"

    @property
    def effective_capacity(self) -> float:
        """有效可用算力（考虑维护开销等，取 90%）。"""
        return self.capacity * 0.9


@dataclass
class UserCity:
    """用户请求源城市。"""
    name: str
    lat: float
    lon: float
    demand_weight: float = 1.0    # 任务产生强度（东部城市更大）


# ---------------------------------------------------------------------------
# 官方“东数西算” 10 个国家数据中心集群
# ---------------------------------------------------------------------------
CLUSTERS: list[Cluster] = [
    # ---- 东部（实时算力、时延敏感）----
    Cluster("张家口集群", "京津冀枢纽", "east", "河北张家口",
            40.82, 114.88, capacity=120.0, price=0.62, pue=1.20, green_ratio=0.5),
    Cluster("长三角示范区集群", "长三角枢纽", "east", "上海青浦/苏州吴江/嘉兴嘉善",
            31.15, 121.05, capacity=85.0, price=0.95, pue=1.25, green_ratio=0.4),
    Cluster("芜湖集群", "长三角枢纽", "east", "安徽芜湖",
            31.33, 118.43, capacity=70.0, price=0.72, pue=1.23, green_ratio=0.45),
    Cluster("韶关集群", "粤港澳大湾区枢纽", "east", "广东韶关",
            24.81, 113.60, capacity=90.0, price=0.68, pue=1.24, green_ratio=0.5),
    Cluster("天府集群", "成渝枢纽", "east", "四川成都",
            30.67, 104.06, capacity=65.0, price=0.55, pue=1.26, green_ratio=0.6),
    Cluster("重庆集群", "成渝枢纽", "east", "重庆",
            29.56, 106.55, capacity=55.0, price=0.58, pue=1.26, green_ratio=0.55),
    # ---- 西部（非实时、绿色低成本算力）----
    Cluster("贵安集群", "贵州枢纽", "west", "贵州贵阳贵安",
            26.43, 106.55, capacity=150.0, price=0.32, pue=1.15, green_ratio=0.85),
    Cluster("和林格尔集群", "内蒙古枢纽", "west", "内蒙古呼和浩特和林格尔",
            40.38, 111.82, capacity=135.0, price=0.28, pue=1.15, green_ratio=0.86),
    Cluster("庆阳集群", "甘肃枢纽", "west", "甘肃庆阳",
            35.73, 107.64, capacity=160.0, price=0.26, pue=1.12, green_ratio=0.88),
    Cluster("中卫集群", "宁夏枢纽", "west", "宁夏中卫",
            37.51, 105.19, capacity=150.0, price=0.25, pue=1.12, green_ratio=0.90),
]

# 按区域索引
EAST_IDS = [i for i, c in enumerate(CLUSTERS) if c.is_east]
WEST_IDS = [i for i, c in enumerate(CLUSTERS) if not c.is_east]
N_CLUSTERS = len(CLUSTERS)


# ---------------------------------------------------------------------------
# 用户请求源城市（东部需求侧为主，含少量中部）
# ---------------------------------------------------------------------------
USER_CITIES: list[UserCity] = [
    UserCity("北京", 39.90, 116.41, demand_weight=1.6),
    UserCity("上海", 31.23, 121.47, demand_weight=1.5),
    UserCity("深圳", 22.54, 114.06, demand_weight=1.4),
    UserCity("广州", 23.13, 113.26, demand_weight=1.2),
    UserCity("杭州", 30.27, 120.16, demand_weight=1.1),
    UserCity("南京", 32.06, 118.80, demand_weight=1.0),
    UserCity("武汉", 30.59, 114.31, demand_weight=0.9),
    UserCity("成都", 30.67, 104.06, demand_weight=0.9),
]


def build_delay_matrix() -> list[list[float]]:
    """构建 用户城市 -> 算力集群 的 RTT 时延矩阵（毫秒）。"""
    mat = []
    for u in USER_CITIES:
        row = []
        for c in CLUSTERS:
            d = haversine_km(u.lat, u.lon, c.lat, c.lon)
            row.append(estimate_rtt_ms(d))
        mat.append(row)
    return mat


# 全局时延矩阵（城市 × 集群）
DELAY_MATRIX = build_delay_matrix()


def east_west_summary():
    """打印拓扑摘要，供验证。"""
    print("=" * 78)
    print("“东数西算” 10 个国家数据中心集群拓扑")
    print("=" * 78)
    print(f"{'集群':<16}{'枢纽':<14}{'区域':<6}{'算力容量':>8}{'电价':>7}")
    for c in CLUSTERS:
        region = "东部" if c.is_east else "西部"
        print(f"{c.name:<16}{c.hub:<14}{region:<6}{c.capacity:>8.0f}{c.price:>7.2f}")
    print("-" * 78)
    print(f"东部集群数: {len(EAST_IDS)}, 西部集群数: {len(WEST_IDS)}")
    print(f"用户城市数: {len(USER_CITIES)}")


if __name__ == "__main__":
    east_west_summary()
    print()
    print("示例：北京到各集群的 RTT 时延（毫秒）")
    bi = next(i for i, u in enumerate(USER_CITIES) if u.name == "北京")
    for j, c in enumerate(CLUSTERS):
        print(f"  {c.name:<16} {DELAY_MATRIX[bi][j]:6.2f} ms")
