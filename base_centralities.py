import networkx as nx

# 基础中心性计算函数
def calculate_k_shell(G):
    """计算k-shell值"""
    return nx.core_number(G)

def calculate_cc(G):
    """计算紧密中心性(CC)"""
    return nx.closeness_centrality(G)

def calculate_bc(G):
    """计算介数中心性(BC)"""
    return nx.betweenness_centrality(G)
