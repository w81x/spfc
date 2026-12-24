import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from tqdm import tqdm
import networkx as nx
# 导入项目已有依赖（与test1.py一致）
from sir_simulation import run_SIR_experiment
from utils import load_centralities_from_excel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_imprecision_analysis(G, network_name, methods, network_dir, beta, gamma, tmax, sir_samples=1000, p_range=None,
                             save_dir=None):
    if p_range is None:
        p_range = np.linspace(0.01, 0.2, 20)
    p_range = np.round(p_range, 4)

    nodes = sorted(G.nodes())
    n_nodes = len(nodes)

    imprecision_results = {method: [] for method in methods}

    # 1. 计算节点真实传播能力（与论文完全一致）
    print(f"\n【不精确度分析】{network_name}: 计算节点真实传播能力（{sir_samples}次SIR实验）...")
    node_sir_eff = {}
    for node in tqdm(nodes, desc=f"{network_name} - 节点真实传播能力"):
        total_infected = 0
        for _ in range(sir_samples):
            t, R = run_SIR_experiment(  # 确保返回完整状态
                G=G,
                seed_nodes=[node],
                beta=beta,
                gamma=gamma,
                tmax=tmax
            )
            total_infected += R[-1]  # 最终恢复节点数 = 总感染数
        avg_infected = total_infected / sir_samples
        node_sir_eff[node] = avg_infected

    # 2. 计算最优基准（按真实传播能力排序）
    # 按真实传播能力降序排序
    sir_sorted_nodes = sorted(nodes, key=lambda x: node_sir_eff[x], reverse=True)

    # 预计算每个p的最优平均传播能力 M^opt_p
    m_opt_dict = {}
    for p in p_range:
        top_k = max(1, int(n_nodes * p))
        # 关键修正：使用平均值而不是总和
        m_opt_p = np.mean([node_sir_eff[node] for node in sir_sorted_nodes[:top_k]])
        m_opt_dict[p] = m_opt_p if m_opt_p > 1e-6 else 1e-6

    # 3. 计算每个方法的不精确度
    print(f"\n【不精确度分析】{network_name}: 计算各方法不精确度...")
    for method in tqdm(methods, desc=f"{network_name} - 方法不精确度"):
        # 加载中心性数据
        method_excel = os.path.join(network_dir, f"{method}.xlsx")
        if not os.path.exists(method_excel):
            print(f"警告: {method} 中心性文件不存在，跳过")
            continue

        _, centrality_vals, excel_nodes = load_centralities_from_excel(
            network_name, method, method_excel
        )
        method_centrality = dict(zip(excel_nodes, centrality_vals))

        # 按中心性降序排序
        method_sorted_nodes = sorted(nodes, key=lambda x: method_centrality[x], reverse=True)

        for p in p_range:
            top_k = max(1, int(n_nodes * p))
            # 关键修正：使用方法选出的前pN个节点的平均传播能力
            m_method_p = np.mean([node_sir_eff[node] for node in method_sorted_nodes[:top_k]])
            m_opt_p = m_opt_dict[p]

            # 论文公式：ε^μ_p = 1 - M^μ_p / M^μ_opt
            epsilon = 1 - (m_method_p / m_opt_p)
            epsilon = max(0.0, min(1.0, epsilon))  # 限制在[0,1]范围内
            imprecision_results[method].append(epsilon)

    # 5. 结果转为DataFrame（便于保存/分析）
    for method in methods:
        imprecision_results[method] = pd.DataFrame({
            "p": p_range,
            "epsilon": imprecision_results[method]
        })

    # 6. 绘制符合论文要求的对比图
    plt.figure(figsize=(10, 7), dpi=150)
    markers = ['o', '>', 'o', 'p', 'v', '*', 's', 'D', 'h', '^']
    custom_colors = ['#71B8EC', '#6495ED', '#299D8F', 'c', '#8AB07C', '#2E8B57', "#E7C66B", '#F3A361', '#A9A9A9',
                     '#DC143C']
    colors = custom_colors[:len(methods)]

    for idx, method in enumerate(methods):
        df = imprecision_results[method]
        plt.plot(
            df["p"], df["epsilon"],
            marker=markers[idx % len(markers)],
            color=colors[idx],
            label=method,
            linewidth=5,
            markersize=8
        )

    # 横纵坐标设置（严格匹配论文表述）
    plt.xlabel("p", fontsize=21, fontweight="bold")
    plt.ylabel("Imprecision Function", fontsize=21, fontweight="bold",labelpad=10)
    plt.xlim(0.00, 0.21)  # 横坐标范围锁定
    # 获取当前坐标轴对象，用于设置刻度
    ax = plt.gca()

    # 设置主刻度：每隔0.02一个刻度（显示数字），范围0.00到0.20
    major_locator = MultipleLocator(0.02)  # 主刻度间隔0.02
    ax.xaxis.set_major_locator(major_locator)
    # 主刻度标签显示为0.00, 0.02, ..., 0.20
    plt.xticks(np.arange(0.00, 0.21, 0.02), rotation=0,fontsize=18)
    plt.yticks(
        fontsize=18  # 设置纵坐标数值字体大小（与横坐标保持一致）
    )

    # 设置小刻度：每隔0.01一个刻度（不显示数字，仅显示刻度线）
    minor_locator = MultipleLocator(0.01)  # 小刻度间隔0.01
    ax.xaxis.set_minor_locator(minor_locator)
    plt.legend(
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=10,
        borderaxespad=0
    )

    # 保存图片到调用方指定的目录（默认 picture1）
    out_dir = save_dir if save_dir is not None else os.path.join(BASE_DIR, "picture1")
    os.makedirs(out_dir, exist_ok=True)
    img_path = os.path.join(out_dir, f"{network_name}_imprecision.png")
    plt.tight_layout()  # 避免标签截断
    plt.savefig(img_path, dpi=300, bbox_inches="tight")  # 高分辨率保存
    plt.close()
    print(f"\n【不精确度分析】{network_name}: 对比图已保存至 {img_path}")

    # # 7. 保存数据到Excel（便于复现）
    # data_path = os.path.join(network_dir, f"{network_name}_imprecision_results.xlsx")
    # with pd.ExcelWriter(data_path, engine="openpyxl") as writer:
    #     for method, df in imprecision_results.items():
    #         df.to_excel(writer, sheet_name=method, index=False)
    # print(f"【不精确度分析】{network_name}: 数据已保存至 {data_path}")

    return imprecision_results