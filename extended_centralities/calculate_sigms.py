
import networkx as nx
import numpy as np
from tqdm import tqdm


def calculate_sigms(G):

    alpha = 1.0
    nodes = list(G.nodes())
    n = len(nodes)


    node_to_idx = {node: i for i, node in enumerate(nodes)}

    degrees = np.array([G.degree(node) for node in nodes], dtype=np.float64)

    sigm_values = {}
    const_factor = alpha / n

    for i, node in enumerate(nodes):

        lengths = nx.single_source_shortest_path_length(G, node)

        dist_vector = np.full(n, np.inf, dtype=np.float64)

        for j, dist in lengths.items():
            dist_vector[node_to_idx[j]] = dist

        inv_sq_dist = np.zeros(n, dtype=np.float64)
        reachable_mask = dist_vector > 0
        inv_sq_dist[reachable_mask] = 1.0 / (dist_vector[reachable_mask] ** 2)

        total_force = np.sum(degrees * inv_sq_dist)

        k_i = degrees[i]
        sigm_values[node] = const_factor * (k_i ** 2) * total_force

    return sigm_values