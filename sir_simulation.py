import networkx as nx
import numpy as np
from EoN import fast_SIR

def F_influence(G, beta, samples, gamma, tmax=30):
    """计算节点的真实影响力F"""
    from tqdm import tqdm  # 在函数内部导入以避免循环导入

    lambda_0 = gamma
    F = {}

    # print(f"计算真实影响力F - 节点进度:")
    for node in tqdm(G.nodes(), desc="处理节点", unit="node"):
    # for node in G.nodes():
        total_R = 0
        for _ in range(samples):
            t, S, I, R = fast_SIR(G, beta, lambda_0,
                                  initial_infecteds=[node],
                                  tmax=tmax)
            total_R += R[-1]
        F[node] = total_R / samples
    return F
def run_SIR_experiment(G, seed_nodes, beta, gamma, tmax=30):
    """运行SIR实验并返回感染人数"""
    t, S, I, R = fast_SIR(G, beta, gamma,
                             initial_infecteds=seed_nodes,
                             tmax=tmax)
    return t, R
