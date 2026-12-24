import csv
import networkx as nx
from collections import Counter
import numpy as np
from scipy.stats import kendalltau
import pandas as pd
import os

def read_csv(filename):
    G = nx.Graph()
    with open(filename, 'r') as file:
        lines = file.readlines()
        for line in lines[0:]:
            parts = line.strip().replace(',', ' ').split()
            u, v = map(int, parts[:2])  # 取前两个部分
            G.add_edge(u, v)
    return G

def read_txt(filename):
    G = nx.Graph()
    with open(filename, 'r') as f:
        for line in f:
            # 跳过空行和注释行
            if line.strip() == '' or line.startswith('#') or line.startswith('%'):
                continue
            # 每行包含两个节点ID，用空格分隔
            parts = line.split()
            if len(parts) < 2:
                continue
            u = int(parts[0])
            v = int(parts[1])
            G.add_edge(u, v)
    return G

def read_excel(file_path):
    G = nx.Graph()
    df = pd.read_excel(file_path, header=None)  # 无表头，避免读取表头为节点
    for _, row in df.iterrows():
        if len(row) >= 2:
            # 处理Excel中的空值或格式问题
            node1 = str(row[0]).strip() if pd.notna(row[0]) else ""
            node2 = str(row[1]).strip() if pd.notna(row[1]) else ""
            if node1 and node2:  # 确保节点非空
                G.add_edge(node1, node2)
    return G
def read_edges(filename):
    """读取边列表文件：支持逗号/空白分隔，跳过 #/% 注释行和表头行。"""
    G = nx.Graph()
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('%'):
                continue
            parts = line.replace(',', ' ').split()
            if len(parts) < 2:
                continue
            try:
                u = int(parts[0])
                v = int(parts[1])
            except ValueError:
                continue
            G.add_edge(u, v)
    return G

def load_matrix_market(file_path):
    G = nx.Graph()
    with open(file_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    data_lines = [line for line in lines if not line.startswith('%')]
    rows, cols, entries = map(int, data_lines[0].split())
    for line in data_lines[1:entries + 1]:
        u, v = map(int, line.split())
        G.add_edge(u - 1, v - 1)

    return G
def cal_Kendall_tau_coefficient(X, Y):
    """计算Kendall Tau相关系数"""
    return kendalltau(X, Y).correlation

def calculate_ranking_monotonicity(ranking_dict):
    """
    计算排名单调性指标 M(R)
    参数:
        ranking_dict: dict，键为节点，值为中心性数值（用于排序）
    返回:
        M: 单调性值，范围 [0,1]，值越高区分能力越强
    """
    # 按中心性降序排序，提取排名（相同值共享同一排名）
    sorted_nodes = sorted(ranking_dict.items(), key=lambda x: x[1], reverse=True)
    values = [v for _, v in sorted_nodes]
    value_counts = Counter(values)
    numerator = sum(c * (c - 1) for c in value_counts.values())
    total_nodes = len(values)
    denominator = total_nodes * (total_nodes - 1) if total_nodes > 1 else 1

    if denominator == 0:
        return 1.0
    M = (1 - numerator / denominator) ** 2
    return M


def calculate_rank_and_ccdf(centrality, total_nodes):

    values = np.array(list(centrality.values()))
    sorted_values = np.sort(values)[::-1]

    unique_values, counts = np.unique(sorted_values, return_counts=True)

    cumulative_counts = np.cumsum(counts)
    ccdf = (total_nodes - cumulative_counts) / total_nodes

    ranks = np.arange(1, len(unique_values) + 1)

    return ranks, ccdf, unique_values


def extend_to_max_rank(ranks, ccdf, max_rank):
    if ccdf[-1] == 0:
        extra_ranks = np.arange(ranks[-1] + 1, max_rank + 1)
        extra_ccdf = np.zeros(len(extra_ranks))
        ranks = np.append(ranks, extra_ranks)
        ccdf = np.append(ccdf, extra_ccdf)
    return ranks, ccdf


def save_centralities_to_excel(centrality_dict, network_name, file_path):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        method = next(iter(centrality_dict.keys()))
        centrality_data = centrality_dict[method]
        sorted_data = sorted(centrality_data.items(), key=lambda x: x[1], reverse=True)
        df = pd.DataFrame(sorted_data, columns=['节点ID', f'{method}_中心性值'])

        with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
            df.to_excel(writer, index=False)

        print(f"已保存排序后的 {method} 数据到 {file_path}")
    except Exception as e:
        print(f"保存Excel失败: {str(e)}")
def load_centralities_from_excel(network_name, method, file_path):
    df = pd.read_excel(file_path)
    nodes = df['节点ID'].tolist()
    values = df[f'{method}_中心性值'].tolist()
    return network_name, values, nodes
