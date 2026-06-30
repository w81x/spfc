
import networkx as nx
import numpy as np

def k_shell_decomposition(G):
    G_copy = G.copy()
    k_shell = {node: 0 for node in G.nodes()}
    while G_copy.number_of_nodes() > 0:
        current_degrees = dict(G_copy.degree())
        min_degree = min(current_degrees.values())
        min_degree_nodes = [node for node, deg in current_degrees.items() if deg == min_degree]
        for node in min_degree_nodes:
            k_shell[node] = min_degree
        G_copy.remove_nodes_from(min_degree_nodes)
    return k_shell

def calculate_node_hindex(G):
    h_index = {}
    degrees = dict(G.degree())
    for v in G.nodes():
        neighbor_degrees = [degrees[u] for u in G.neighbors(v)]
        if not neighbor_degrees:
            h_index[v] = 0
            continue
        neighbor_degrees.sort(reverse=True)
        h = 0
        for i in range(len(neighbor_degrees)):
            if neighbor_degrees[i] >= i + 1:
                h = i + 1
            else:
                break
        h_index[v] = h
    return h_index

def calculate_LGS(G, degree_dict, clustering_dict):
    lgs_dict = {node: 0.0 for node in G.nodes()}
    for v in G.nodes():
        c_v = clustering_dict[v]
        d_v = degree_dict[v]
        for u in G.neighbors(v):
            c_u = clustering_dict[u]
            d_u = degree_dict[u]
            lgs_dict[v] += (d_v * d_u) / ((1 + c_u) * (1 + c_v))
    return lgs_dict

def calculate_SHS(G, hindex_dict, kshell_dict, clustering_dict):
    shs_dict = {}
    for v in G.nodes():
        shs_dict[v] = (hindex_dict[v] * kshell_dict[v]) / (1 + clustering_dict[v])
    return shs_dict


def calculate_NII_optimized(G, degree_dict):

    neighbors_set = {node: set(G.neighbors(node)) for node in G.nodes()}
    nii_dict = {node: 0.0 for node in G.nodes()}

    for v in G.nodes():
        first_set = neighbors_set[v]
        total = 0.0

        for u in first_set:
            common = len(first_set & neighbors_set[u])
            total += (common + 1) / (degree_dict[u] + 1)

        second_set = set()
        for u in first_set:
            for w in neighbors_set[u]:
                if w != v and w not in first_set:
                    second_set.add(w)

        for u in second_set:
            common = len(first_set & neighbors_set[u])
            total += (common + 1) / (degree_dict[u] + 1)

        nii_dict[v] = total

    return nii_dict

def calculate_NHGS(G):
    degree_dict = dict(G.degree())
    clustering_dict = nx.clustering(G)
    kshell_dict = k_shell_decomposition(G)
    hindex_dict = calculate_node_hindex(G)

    lgs_dict = calculate_LGS(G, degree_dict, clustering_dict)
    shs_dict = calculate_SHS(G, hindex_dict, kshell_dict, clustering_dict)
    nii_dict = calculate_NII_optimized(G, degree_dict)

    nhgs_dict = {}
    for v in G.nodes():
        nhgs_dict[v] = lgs_dict[v] + shs_dict[v] + nii_dict[v]
    return nhgs_dict