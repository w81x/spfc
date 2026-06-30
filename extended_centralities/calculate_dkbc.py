
import networkx as nx
import numpy as np
from collections import defaultdict
from tqdm import tqdm

def calculate_dkbc(G):

    # 基本中心性指标
    epsilon = 0.5
    degrees = dict(G.degree())
    kshell = nx.core_number(G)
    betweenness = nx.betweenness_centrality(G)

    # 计算最大值和中间值
    DC_max = max(degrees.values())
    KS_max = max(kshell.values())
    BC_max = max(betweenness.values())

    DC_mid = np.median(list(degrees.values()))
    KS_mid = np.median(list(kshell.values()))
    BC_mid = np.median(list(betweenness.values()))
    KS_min = min(kshell.values())

    # 计算折扣因子α
    KS_mid_norm = KS_mid / KS_max if KS_max > 0 else 1
    alpha = max(DC_mid / DC_max, BC_mid / BC_max) / KS_mid_norm if KS_mid_norm > 0 else 1

    # 计算所有节点的归一化值
    normalized_values = {}
    for node in G.nodes():
        DC_norm = degrees[node] / DC_max
        KS_norm = kshell[node] / KS_max
        BC_norm = betweenness[node] / BC_max
        normalized_values[node] = (epsilon * DC_norm + alpha * KS_norm + (1 - epsilon) * BC_norm)

    # 设置截断半径R
    try:
        R = int(0.5 * nx.average_shortest_path_length(G))
    except:
        R = 3

    # 计算每个节点的R邻域内的节点
    node_neighborhoods = {}
    for node in G.nodes():
        # 使用BFS获取R范围内的节点
        visited = {node: 0}
        queue = [node]
        while queue:
            current = queue.pop(0)
            current_dist = visited[current]
            if current_dist >= R:
                continue
            for neighbor in G.neighbors(current):
                if neighbor not in visited:
                    visited[neighbor] = current_dist + 1
                    queue.append(neighbor)
        node_neighborhoods[node] = visited

    # 计算DKBC值
    dkbc_values = {}
    KS_max_min_diff = KS_max - KS_min if KS_max != KS_min else 1

    for i in G.nodes():
        total_force = 0.0
        v_i = normalized_values[i]

        for j, d_ij in node_neighborhoods[i].items():
            if i == j:
                continue

            c_ij = np.exp((kshell[i] - kshell[j]) / KS_max_min_diff)
            v_j = normalized_values[j]
            force = c_ij * v_i * v_j / (d_ij ** 2)
            total_force += force

        dkbc_values[i] = total_force

    return dkbc_values