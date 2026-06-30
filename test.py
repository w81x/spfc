import networkx as nx
import numpy as np
from collections import defaultdict
import pandas as pd
import os

from matplotlib import pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def precompute_graph_info(G):

    degrees = dict(G.degree())
    neighbors_list = {n: list(G.neighbors(n)) for n in G.nodes()}
    neighbors_set = {n: set(neighbors_list[n]) for n in G.nodes()}
    return degrees, neighbors_list, neighbors_set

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

def calculate_SNC(G, neighbors_list, CKS):
    SNC = {}
    for i in G.nodes():
        total = 0.0
        for j in neighbors_list[i]:
            if CKS[i] >= CKS[j]:
                total += 1.0
        SNC[i] = total
    return SNC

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
def calculate_SPFC(G):
    if not G.nodes():
        return {}

    SBFC = calculate_SBFC(G)
    PDC = calculate_PDC(G)

    SPFC = {}
    for node in G.nodes():
        SPFC[node] = SBFC[node] + PDC[node]

    return SPFC


def run_detailed_analysis():

    G = nx.Graph()
    G.add_nodes_from(range(6))

    edges = [
        (0,3),(1,2),(1,4),(2,3),(2,4),(4,5)
    ]
    G.add_edges_from(edges)

    print(f"节点: {list(G.nodes())}")
    print(f"边: {list(G.edges())}")

    print("\n网络结构描述:")
    for node in sorted(G.nodes()):
        neighbors = list(G.neighbors(node))
        degree = G.degree(node)
        print(f"节点 {node}: 度={degree}, 邻居={neighbors}")
    print()

    #绘图
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42)
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=600)
    nx.draw_networkx_edges(G, pos, width=2, alpha=0.6)
    nx.draw_networkx_labels(G, pos, font_size=16, font_weight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    # 计算并打印网络拓扑属性
    avg_shortest_path = nx.average_shortest_path_length(G) if nx.is_connected(G) else "网络不连通，无全局最短路径"
    avg_degree = 2 * G.number_of_edges() / G.number_of_nodes()
    clustering_coeff = nx.average_clustering(G)

    print(f"平均度 k_mean = {avg_degree:.1f}")
    print(f"平均聚类系数 c = {clustering_coeff:.2f}")
    if isinstance(avg_shortest_path, str):
        print(f"平均最短路径长度 <d> = {avg_shortest_path}")
    else:
        print(f"平均最短路径长度 <d> = {avg_shortest_path:.2f}")
    print()

    degrees, neighbors_list, neighbors_set = precompute_graph_info(G)

    print("=== 步骤1: 计算扩展度(ED) ===")
    ED = calculate_ED(G, degrees, neighbors_list)
    for node in sorted(G.nodes()):
        d_i = degrees[node]
        neighbors = neighbors_list[node]
        if d_i == 0:
            neighbor_sum = 0.0
            neighbor_terms = []
        else:
            neighbor_terms = [f"d({nb})/d({node}) = {degrees[nb]}/{d_i}" for nb in neighbors]
            neighbor_sum = sum(degrees[nb] / d_i for nb in neighbors)
        print(f"节点 {node}: d({node})={d_i}, 邻居{neighbors}")
        if neighbor_terms:
            print(f"  邻居项: {' + '.join(neighbor_terms)} = {neighbor_sum:.4f}")
        else:
            print(f"  邻居项: 无")
        print(f"  ED({node}) = {d_i} + {neighbor_sum:.4f} = {ED[node]:.4f}\n")

    print("=== 步骤2: 计算结构洞约束系数(SHC) ===")
    SHC = calculate_SHC(G, degrees, neighbors_set)

    p = {u: {} for u in G.nodes()}
    for u in G.nodes():
        deg_u = degrees[u]
        if deg_u == 0:
            for v in G.nodes():
                p[u][v] = 0.0
            continue
        for v in G.nodes():
            if u == v:
                p[u][v] = 0.0
            else:
                z_uv = 1 if G.has_edge(u, v) else 0
                p[u][v] = z_uv / deg_u

    print("概率矩阵 p[i][j]:")
    nodes = sorted(G.nodes())
    print("   " + " ".join(f"{j:6}" for j in nodes))
    for i in nodes:
        row = [f"{p[i][j]:.4f}" for j in nodes]
        print(f"{i}: " + " ".join(row))
    print()

    for i in G.nodes():
        gamma_i = neighbors_list[i]
        if not gamma_i:
            print(f"节点 {i}: 无邻居，SHC({i}) = 0")
            continue

        print(f"节点 {i}: 邻居 {gamma_i}")
        total = 0.0
        for j in gamma_i:
            p_ij = p[i][j]
            common_neighbors = neighbors_set[i] & neighbors_set[j]
            sum_p = sum(p[i][w] * p[w][j] for w in common_neighbors)
            term = (p_ij + sum_p) ** 2
            total += term
            print(f"  对邻居 {j}: p{i}{j}={p_ij:.4f}, 共同邻居{list(common_neighbors)}")
            if common_neighbors:
                common_terms = [f"p{i}{w}×p{w}{j}={p[i][w]:.4f}×{p[w][j]:.4f}" for w in common_neighbors]
                print(f"    Σ[p(i,w)p(w,j)] = {' + '.join(common_terms)} = {sum_p:.4f}")
            else:
                print(f"    Σ[p(i,w)p(w,j)] = 0")
            print(f"    (p{i}{j} + Σ)^2 = ({p_ij:.4f} + {sum_p:.4f})² = {term:.4f}")

        print(f"  SHC({i}) = {total:.4f}\n")

    print("=== 步骤3: k-shell分解 ===")
    k_shell, removal_iteration, total_iterations_per_k = calculate_k_shell_info(G, neighbors_list)

    print("k-shell分解过程总结:")
    print(f"\nk-shell值: {k_shell}")
    print(f"移除时间t: {removal_iteration}")
    print(f"每层总时间s: {dict(total_iterations_per_k)}\n")

    print("=== 步骤4: 计算修正k-shell(CKS) ===")
    CKS = calculate_CKS(G, k_shell, removal_iteration, total_iterations_per_k)
    for node in sorted(G.nodes()):
        k = k_shell[node]
        t_val = removal_iteration[node]
        s_val = total_iterations_per_k.get(k, 1)
        cks_val = CKS[node]
        print(f"节点 {node}: k={k}, t={t_val}, s({k})={s_val}")
        print(f"  CKS({node}) = {k} × (1 + {t_val}/{s_val}) = {cks_val:.4f}\n")

    print("=== 步骤5: 计算优势邻居计数(SNC) ===")
    SNC = calculate_SNC(G, neighbors_list, CKS)

    for i in sorted(G.nodes()):
        neighbors = neighbors_list[i]
        if not neighbors:
            print(f"节点 {i}: 无邻居，SNC({i}) = 0")
            continue

        print(f"节点 {i}: CKS={CKS[i]:.4f}")
        total = 0.0
        for j in neighbors:
            comparison = ">=" if CKS[i] >= CKS[j] else "<"
            f_val = 1.0 if CKS[i] >= CKS[j] else 0.0
            total += f_val
            print(f"  邻居 {j}: CKS={CKS[j]:.4f}, {CKS[i]:.4f} {comparison} {CKS[j]:.4f} → f={f_val}")

        print(f"  SNC({i}) = {total:.4f}\n")

    print("=== 步骤6: 计算静态均衡融合中心性(SBFC) ===")
    SBFC = {}
    for i in sorted(G.nodes()):
        self_term = np.exp(-SHC[i]) * (ED[i] + SNC[i])
        neighbor_sum = 0.0
        neighbor_details = []
        for j in neighbors_list[i]:
            term = np.exp(-SHC[j]) * (ED[j] + SNC[j])
            neighbor_sum += term
            neighbor_details.append(
                f"e^(-SHC{j})×(ED{j}+SNC{j}) = e^(-{SHC[j]:.4f})×({ED[j]:.4f}+{SNC[j]:.4f}) = {term:.4f}"
            )
        SBFC[i] = self_term + neighbor_sum

        print(f"节点 {i}:")
        print(f"  自身项: e^(-SHC{i})×(ED{i}+SNC{i}) = e^(-{SHC[i]:.4f})×({ED[i]:.4f}+{SNC[i]:.4f}) = {self_term:.4f}")
        if neighbor_details:
            print(f"  邻居项: {' + '.join(neighbor_details)} = {neighbor_sum:.4f}")
        else:
            print(f"  邻居项: 无")
        print(f"  SBFC({i}) = {self_term:.4f} + {neighbor_sum:.4f} = {SBFC[i]:.4f}\n")

    print("=== 步骤7: 计算传播扩散中心性(PDC) ===")
    PDC = calculate_PDC(G)

    print("PDC计算结果:")
    for node in sorted(G.nodes()):
        print(f"  PDC({node}) = {PDC[node]:.4f}")
    print()

    print("=== 步骤8: 计算结构位置融合中心性(SPFC) ===")
    SPFC = calculate_SPFC(G)

    for node in sorted(G.nodes()):
        print(f"节点 {node}: SPFC = SBFC({node}) + PDC({node}) = {SBFC[node]:.4f} + {PDC[node]:.4f} = {SPFC[node]:.4f}")

    print(f"\n=== 最终SPFC排名 ===")
    sorted_SPFC = sorted(SPFC.items(), key=lambda x: x[1], reverse=True)
    for rank, (node, value) in enumerate(sorted_SPFC, 1):
        print(f"第{rank}名: 节点{node} = {value:.4f}")

    return SPFC

if __name__ == "__main__":
    run_detailed_analysis()