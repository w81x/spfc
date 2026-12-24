import networkx as nx
import numpy as np
from collections import defaultdict
import pandas as pd
import os

from matplotlib import pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def precompute_graph_info(G):
    """预计算度数、邻居列表和邻居集合"""
    degrees = dict(G.degree())
    neighbors_list = {n: list(G.neighbors(n)) for n in G.nodes()}
    neighbors_set = {n: set(neighbors_list[n]) for n in G.nodes()}
    return degrees, neighbors_list, neighbors_set

# 1. 计算 ED（扩展度）
def calculate_ED(G, degrees, neighbors_list):
    ED = {}
    for node in G.nodes():
        d_i = degrees[node]
        if d_i == 0:
            ED[node] = 0.0
        else:
            neighbor_sum = sum(degrees[nb] / d_i for nb in neighbors_list[node])
            ED[node] = d_i + neighbor_sum
    return ED

# 2. 计算 SHC（结构洞约束）
def calculate_SHC(G, degrees, neighbors_set):
    SHC = {}
    for i in G.nodes():
        deg_i = degrees[i]
        if deg_i == 0:
            SHC[i] = 0.0
            continue

        neigh_i = neighbors_set[i]
        total = 0.0
        inv_deg_i = 1.0 / deg_i

        for j in neigh_i:
            common = neigh_i & neighbors_set[j]
            sum_p = inv_deg_i * sum(1.0 / degrees[w] for w in common)
            total += (inv_deg_i + sum_p) ** 2

        SHC[i] = total
    return SHC

# 3. 计算 k-shell 信息
def calculate_k_shell_info(G, neighbors_list):
    degrees = {n: G.degree(n) for n in G.nodes()}
    buckets = defaultdict(set)
    for n, d in degrees.items():
        buckets[d].add(n)

    removed = set()
    k_shell = {}
    removal_iteration = {}
    total_iterations_per_k = {}
    n = G.number_of_nodes()
    k = 1

    while len(removed) < n:
        iteration_count = 0
        nodes_removed_this_k = []

        while True:
            nodes_to_remove = []
            for d in range(0, k + 1):
                if d in buckets:
                    nodes_to_remove.extend(list(buckets[d]))

            if not nodes_to_remove:
                break

            iteration_count += 1

            for node in nodes_to_remove:
                if node in removed:
                    continue

                k_shell[node] = k
                removal_iteration[node] = iteration_count
                nodes_removed_this_k.append(node)
                removed.add(node)

                deg = degrees[node]
                if node in buckets[deg]:
                    buckets[deg].remove(node)

                for nb in neighbors_list[node]:
                    if nb not in removed:
                        old_deg = degrees[nb]
                        new_deg = old_deg - 1
                        degrees[nb] = new_deg
                        if nb in buckets[old_deg]:
                            buckets[old_deg].remove(nb)
                        buckets[new_deg].add(nb)

        if nodes_removed_this_k:
            total_iterations_per_k[k] = iteration_count

        k += 1

    return k_shell, removal_iteration, total_iterations_per_k

# 4. 计算 CKS
def calculate_CKS(G, k_shell, removal_iteration, total_iterations_per_k):
    CKS = {}
    for node in G.nodes():
        if node not in k_shell:
            CKS[node] = 0.0
            continue
        k = k_shell[node]
        n_iter = removal_iteration[node]
        m_iter = total_iterations_per_k.get(k, 1)
        if m_iter == 0:
            CKS[node] = float(k)
        else:
            CKS[node] = k * (1 + n_iter / m_iter)
    return CKS

# 5. 计算 SNC
def calculate_SNC(G, neighbors_list, CKS):
    SNC = {}
    for i in G.nodes():
        total = 0.0
        for j in neighbors_list[i]:
            if CKS[i] >= CKS[j]:
                total += 1.0
        SNC[i] = total
    return SNC

# 6. 计算 SBFC
def calculate_SBFC(G):
    degrees, neighbors_list, neighbors_set = precompute_graph_info(G)
    ED = calculate_ED(G, degrees, neighbors_list)
    SHC = calculate_SHC(G, degrees, neighbors_set)
    k_shell, removal_iteration, total_iterations_per_k = calculate_k_shell_info(G, neighbors_list)
    CKS = calculate_CKS(G, k_shell, removal_iteration, total_iterations_per_k)
    SNC = calculate_SNC(G, neighbors_list, CKS)

    exp_neg_SHC = {n: np.exp(-SHC[n]) for n in G.nodes()}
    ED_plus_SNC = {n: ED[n] + SNC[n] for n in G.nodes()}

    SBFC = {}
    for i in G.nodes():
        self_term = exp_neg_SHC[i] * ED_plus_SNC[i]
        neighbor_term = sum(exp_neg_SHC[j] * ED_plus_SNC[j] for j in neighbors_list[i])
        SBFC[i] = self_term + neighbor_term

    return SBFC

# 7. 计算 PDC
def calculate_PDC(G):
    if not G.nodes():
        return {}

    degrees = {n: G.degree(n) for n in G.nodes()}
    neighbors_list = {n: list(G.neighbors(n)) for n in G.nodes()}
    PDC = {n: float(degrees[n]) for n in G.nodes()}

    buckets = defaultdict(set)
    max_deg = max(degrees.values()) if degrees else 0
    for n, d in degrees.items():
        buckets[d].add(n)

    removed = set()
    total_nodes = len(G.nodes())

    if 0 in buckets:
        for node in list(buckets[0]):
            removed.add(node)
        del buckets[0]

    while len(removed) < total_nodes:
        current_degree = 0
        while current_degree <= max_deg and (current_degree not in buckets or not buckets[current_degree]):
            current_degree += 1
        if current_degree > max_deg:
            for n in G.nodes():
                if n not in removed:
                    removed.add(n)
            break

        nodes_to_process = [n for n in buckets[current_degree] if n not in removed]
        if not nodes_to_process:
            buckets[current_degree].clear()
            continue

        allocations = {}
        for node in nodes_to_process:
            deg = degrees[node]
            if deg == 0:
                continue
            allocation = PDC[node] / deg
            for nb in neighbors_list[node]:
                if nb not in removed:
                    allocations[nb] = allocations.get(nb, 0.0) + allocation

        for nb, val in allocations.items():
            if nb not in removed:
                PDC[nb] += val

        for node in nodes_to_process:
            for nb in neighbors_list[node]:
                if nb not in removed:
                    old_deg = degrees[nb]
                    new_deg = old_deg - 1
                    degrees[nb] = new_deg
                    if old_deg in buckets and nb in buckets[old_deg]:
                        buckets[old_deg].remove(nb)
                    buckets[new_deg].add(nb)

            removed.add(node)
            actual_deg = degrees[node]
            if actual_deg in buckets and node in buckets[actual_deg]:
                buckets[actual_deg].remove(node)

    return PDC

# 8. 最终 SPFC 计算
def calculate_SPFC(G):
    if not G.nodes():
        return {}

    SBFC = calculate_SBFC(G)
    PDC = calculate_PDC(G)

    SPFC = {}
    for node in G.nodes():
        SPFC[node] = SBFC[node] + PDC[node]

    return SPFC