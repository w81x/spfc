import networkx as nx
import pandas as pd
import os


def calculate_ILC(G):

    # 计算度中心性
    dc = dict(G.degree())

    # 计算拉普拉斯中心性 LC
    lc = {}
    for node in G.nodes():
        neighbors = list(G.neighbors(node))
        sum_neighbor_dc = sum(dc[neigh] for neigh in neighbors)
        lc[node] = dc[node] ** 2 + dc[node] + 2 * sum_neighbor_dc

    # 计算改进拉普拉斯中心性 ILC
    ilc_dict = {}
    for node in G.nodes():
        neighbors = list(G.neighbors(node))
        sum_neighbor_lc = sum(lc[neigh] for neigh in neighbors)
        ilc_dict[node] = lc[node] ** 2 + lc[node] + 2 * sum_neighbor_lc

    return ilc_dict