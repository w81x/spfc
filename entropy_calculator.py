import numpy as np

def calculate_information_entropy(G):
    """计算每个节点的信息熵（基于邻居的度分布）"""
    entropy = {}
    for node in G.nodes():
        neighbors = list(G.neighbors(node))
        if not neighbors:
            entropy[node] = 0.0
            continue
        neighbor_degrees = [G.degree(neigh) for neigh in neighbors]
        total = sum(neighbor_degrees)
        # 计算熵（香农熵公式：H = -Σ(p_i * log2(p_i))）
        p = [d / total for d in neighbor_degrees]
        h = -sum(pi * np.log2(pi) for pi in p if pi > 0)
        entropy[node] = h
    return entropy
