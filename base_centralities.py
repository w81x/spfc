from collections import defaultdict
import networkx as nx

# 基础中心性计算函数
def calculate_k_shell(G):
    """计算k-shell值"""
    return nx.core_number(G)

def calculate_jaccard_similarity(G, u, v):

    neighbors_u = set(G.neighbors(u))
    neighbors_v = set(G.neighbors(v))
    intersection = neighbors_u.intersection(neighbors_v)
    union = neighbors_u.union(neighbors_v)

    if len(union) == 0:
        return 0.0
    return len(intersection) / len(union)

def k_shell_decomposition_with_iteration(G):

    k_shell = {}
    iteration_info = defaultdict(dict)
    degrees = dict(G.degree())
    nodes = list(G.nodes())
    current_ks = 1

    while nodes:
        min_degree = min(degrees.values())
        current_nodes = [n for n in nodes if degrees[n] == min_degree]
        s = 0
        removed_nodes = []
        while current_nodes:
            s += 1
            node = current_nodes.pop(0)
            k_shell[node] = current_ks
            removed_nodes.append((node, s))
            for n in G.neighbors(node):
                if n in degrees:
                    degrees[n] -= 1
            del degrees[node]
            nodes.remove(node)
        iteration_info[current_ks] = {'s': s, 't': dict(removed_nodes)}
        current_ks += 1
    return k_shell, iteration_info

def calculate_cn(G):

    cn = {}
    for u in G.nodes():
        cn[u] = sum(1 for v in G.neighbors(u) for w in G.neighbors(v) if w != u and G.has_edge(u, w))
    return cn

def calculate_cc(G):
    """计算紧密中心性(CC)"""
    return nx.closeness_centrality(G)

def calculate_bc(G):
    """计算介数中心性(BC)"""
    return nx.betweenness_centrality(G)




def calculate_gravity(G):
    alpha = 1.0
    beta = 1.0
    gamma = 2.0

    # 预计算节点度
    degrees = dict(G.degree())

    # 计算最短路径距离
    shortest_paths = {}
    for node in G.nodes():
        shortest_paths[node] = nx.single_source_shortest_path_length(G, node)

    # 计算平均距离（只考虑连通分量）
    total_distance = 0
    count = 0
    nodes = list(G.nodes())
    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            if i >= j:  # 避免重复计算
                continue
            if v in shortest_paths[u]:
                total_distance += shortest_paths[u][v]
                count += 1

    avg_distance = total_distance / count if count > 0 else 0
    R_star = 0.5 * avg_distance

    # 计算引力中心性
    gravity_centrality = {}
    for u in G.nodes():
        total_gravity = 0.0
        mass_u = degrees[u]
        for v, distance in shortest_paths[u].items():
            if u == v or distance > R_star or distance == 0:
                continue
            mass_v = degrees[v]
            gravity = (mass_u ** alpha) * (mass_v ** beta) / (distance ** gamma)
            total_gravity += gravity
        gravity_centrality[u] = total_gravity

    return gravity_centrality



def calculate_h_index(G):
    """计算网络中每个节点的H指数（邻居的H指数递归计算）"""
    h_index = {}
    degrees = dict(G.degree())

    for node in G.nodes():
        h_index[node] = degrees[node]

    changed = True
    while changed:
        changed = False
        new_h_index = {}

        for node in G.nodes():

            neighbor_h = [h_index[nbr] for nbr in G.neighbors(node)]
            neighbor_h.sort(reverse=True)


            new_h = 0
            for i, h in enumerate(neighbor_h, start=1):
                if h >= i:
                    new_h = i
                else:
                    break

            if new_h != h_index[node]:
                changed = True
            new_h_index[node] = new_h

        h_index = new_h_index

    return h_index


def calculate_structural_hole(G):
    """
    计算无向网络中每个节点的结构洞系数
    """
    sh_scores = {}
    nodes = G.nodes()

    for v in nodes:
        neighbors_v = list(G.neighbors(v))
        k_v = len(neighbors_v)

        if k_v == 0:
            sh_scores[v] = 0.0
            continue

        p_vu = {}
        for u in neighbors_v:
            p_vu[u] = 1.0 / k_v

        c_v = 0.0
        for u in neighbors_v:
            common_neighbors = set(G.neighbors(v)) & set(G.neighbors(u))
            sum_common = 0.0
            for w in common_neighbors:
                p_vw = 1.0 / k_v
                p_wu = 1.0 / len(list(G.neighbors(w)))
                sum_common += p_vw * p_wu


            term = (p_vu[u] + sum_common) ** 2
            c_v += term


        sh_scores[v] = 1.0 / c_v if c_v > 0 else float('inf')

    return sh_scores