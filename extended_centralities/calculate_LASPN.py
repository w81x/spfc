import networkx as nx
from collections import defaultdict, deque
import math


def calculate_LASPN(G, L=2, xi=1 / 3, delta=1 / 3, gamma=1 / 3, beta=0.5):

    N = G.number_of_nodes()
    M = G.number_of_edges()
    degrees = dict(G.degree())
    SZ_G = N * M if (N > 0 and M > 0) else 0

    # 预处理：边权重 RO
    edge_weight = {}
    for u, v in G.edges():
        ku, kv = degrees[u], degrees[v]
        sum_k = ku + kv
        ro = (2 * ku * kv) / sum_k if sum_k > 0 else 0
        edge_weight[(u, v)] = ro
        edge_weight[(v, u)] = ro

    laspn = {}

    for v in G.nodes():
        kv = degrees[v]

        neighbors_by_level = {}
        distance_to_v = {}
        parent = {}

        q = deque([(v, 0)])
        distance_to_v[v] = 0

        while q:
            u, current_hop = q.popleft()
            if current_hop >= L:
                continue
            for w in G.neighbors(u):
                if w not in distance_to_v:
                    distance_to_v[w] = current_hop + 1
                    parent[w] = u
                    hop = current_hop + 1
                    if hop not in neighbors_by_level:
                        neighbors_by_level[hop] = set()
                    neighbors_by_level[hop].add(w)
                    q.append((w, hop))

        all_neighbors = set(distance_to_v.keys()) - {v}
        subgraph_nodes = {v} | all_neighbors
        G_NL_size = len(all_neighbors)


        phi_local = kv / N if N > 0 else 0


        semi_local_sum = 0.0
        for l in range(1, L + 1):
            for u in neighbors_by_level.get(l, set()):
                path_length = l
                w_product = 1.0
                current = u
                # 回溯路径计算边权重乘积
                for _ in range(l):
                    p = parent[current]
                    w_product *= edge_weight[(current, p)]
                    current = p
                w_uv = (beta ** path_length) * w_product

                ku = degrees[u]
                d_uv = distance_to_v[u]
                denominator = d_uv * (ku + kv)
                if denominator > 0:
                    semi_local_sum += math.sqrt((w_uv * kv) / denominator)

        phi_semi_local = semi_local_sum / G_NL_size if G_NL_size > 0 else 0


        n_sub = len(subgraph_nodes)
        ASP_G_hat = 0.0
        ASP_G_hat_v = 0.0
        SZ_hat = 0
        SZ_hat_v = 0

        if n_sub >= 2:
            subgraph = G.subgraph(subgraph_nodes)
            # 子图内所有节点对最短路径
            sp_sub = {}
            for u in subgraph_nodes:
                sp_sub[u] = nx.single_source_shortest_path_length(subgraph, u)

            # 计算 Ĝ(v) 的 ASP
            asp_sum = 0
            count = 0
            for u in subgraph_nodes:
                for w in subgraph_nodes:
                    if u != w:
                        asp_sum += sp_sub[u][w]
                        count += 1
            ASP_G_hat = asp_sum / count if count > 0 else 0

            # 移除v后的子图
            subgraph_v_nodes = subgraph_nodes - {v}
            n_sub_v = len(subgraph_v_nodes)

            if n_sub_v >= 2:
                subgraph_v = G.subgraph(subgraph_v_nodes)

                dist_list = []
                for u in subgraph_nodes:
                    for w in subgraph_nodes:
                        if u != w and w in sp_sub[u]:
                            dist_list.append(sp_sub[u][w])
                D_hat = max(dist_list) if dist_list else 1

                sp_sub_v = {}
                for u in subgraph_v_nodes:
                    sp_sub_v[u] = nx.single_source_shortest_path_length(subgraph_v, u)

                asp_v_sum = 0
                count_v = 0
                for u in subgraph_v_nodes:
                    for w in subgraph_v_nodes:
                        if u != w:
                            d = sp_sub_v[u].get(w, D_hat)
                            asp_v_sum += d
                            count_v += 1
                ASP_G_hat_v = asp_v_sum / count_v if count_v > 0 else 0

                E_hat = subgraph.number_of_edges()
                E_hat_v = subgraph_v.number_of_edges()
                SZ_hat = n_sub * E_hat
                SZ_hat_v = n_sub_v * E_hat_v
            else:
                ASP_G_hat_v = ASP_G_hat
                E_hat = subgraph.number_of_edges()
                SZ_hat = n_sub * E_hat
                SZ_hat_v = 0
        else:
            ASP_G_hat = 0
            ASP_G_hat_v = 0
            SZ_hat = 0
            SZ_hat_v = 0

        # 计算 ΔASP, ΔSZ, ψ, φ_LRASP
        delta_ASP = abs(ASP_G_hat - ASP_G_hat_v) / ASP_G_hat if ASP_G_hat > 0 else 0
        delta_SZ = abs(SZ_hat - SZ_hat_v) / SZ_hat if SZ_hat > 0 else 0

        psi = SZ_hat / SZ_G if SZ_G > 0 else 1
        phi_lrasp = delta_SZ * math.exp(delta_ASP * (psi ** (2 * L)))

        laspn[v] = xi * phi_local + delta * phi_semi_local + gamma * phi_lrasp

    return laspn