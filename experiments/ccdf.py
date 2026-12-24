import numpy as np
import matplotlib.pyplot as plt
import os
from utils import calculate_rank_and_ccdf  # 复用原有工具函数（若需修改则重写）

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 全局绘图配置（与test1.py保持一致，避免乱码）
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False


def degm_calculate_ccdf(centrality_dict, total_nodes):
    """
    修正版的CCDF计算，与论文完全一致
    """
    # 1. 对中心性值降序排序，得到每个节点的实际排名
    sorted_nodes = sorted(centrality_dict.items(), key=lambda x: x[1], reverse=True)

    # 2. 计算每个排名值对应的CCDF
    rank_values = []  # 实际的排名值（从1开始）
    ccdf_values = []  # 对应的CCDF值

    # 计算每个排名对应的节点数
    rank_counts = {}
    for _, centrality_val in sorted_nodes:
        rank_counts[centrality_val] = rank_counts.get(centrality_val, 0) + 1

    # 按中心性值降序排列不同的排名
    unique_ranks = sorted(set(centrality_dict.values()), reverse=True)

    # 3. 计算CCDF：对于每个排名q，CCDF(q) = 1 - (排名≤q的节点数)/总节点数
    cumulative_count = 0
    for i, centrality_val in enumerate(unique_ranks):
        cumulative_count += rank_counts[centrality_val]
        rank_value = i + 1  # 实际排名值
        ccdf = 1 - cumulative_count / total_nodes

        rank_values.append(rank_value)
        ccdf_values.append(ccdf)

    return rank_values, ccdf_values


def run_ccdf_experiment(network_name, centralities, methods, save_dir=None):
    """
    运行DEGM的CCDF分析实验（生成每个方法的CCDF曲线并保存）
    参数：
        network_name: str，当前网络名称（如"les_miserables"）
        centralities: dict，{方法名: {节点ID: 中心性值}}（所有方法的中心性结果）
        methods: list，需要分析的方法名列表（如["DEGM", "GLC", "EC"]）
        save_dir: str，图片保存目录（默认使用项目根目录下的picture1）
    """
    if save_dir is None:
        save_dir = os.path.join(BASE_DIR, "picture1")
    # 1. 准备网络信息：总节点数N
    total_nodes = len(next(iter(centralities.values())))  # 从任意方法取节点数（所有方法节点一致）

    # 2. 创建绘图画布（与DEGM文档图风格一致：子图或单图，此处用单图对比多方法）
    plt.figure(figsize=(10, 7), dpi=150)
    # custom_colors = ['#99CCFF', '#F39C12', '#8E44AD', '#FF9999', '#7F8C8D', '#33CC33',
    #                  '#F1C40F', '#D65345', '#2AB4A0', '#000000']

    custom_colors = ['#71B8EC', '#6495ED', '#299D8F', 'c', '#8AB07C', '#2E8B57', "#E7C66B", '#F3A361', '#A9A9A9',
                     '#DC143C']
    # 3. 对每个方法计算CCDF并绘图
    for idx, method in enumerate(methods):
        if method not in centralities:
            print(f"警告：方法{method}无中心性数据，跳过CCDF分析")
            continue
        # 调用DEGM的CCDF计算函数
        ranks, ccdf_values = degm_calculate_ccdf(centralities[method], total_nodes)
        # 绘制CCDF曲线（标注方法名）
        plt.plot(ranks, ccdf_values, label=method, linewidth=5,color=custom_colors[idx])

    # 4. 配置图表格式（与DEGM文档图一致）
    plt.xlabel("Rank", fontsize=21)
    plt.ylabel("CCDF", fontsize=21)
    plt.title(f"{network_name}", fontsize=18, fontweight="bold")
    plt.legend(
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=10,
        borderaxespad=0
    )
    # plt.legend(
    #     loc='upper center',
    #     bbox_to_anchor=(0.5, -0.15),
    #     ncol=len(methods),  # 自动按方法数横向铺满
    #     fontsize=10,
    #     # frameon=False  # 可选：去掉图例边框，更贴合你给的示例图
    # )
    plt.ylim(0, 1.05)  # CCDF值范围是0~1
    plt.xticks(fontsize=18)  # 设置x轴刻度字体大小
    plt.yticks(fontsize=18)  # 设置y轴刻度字体大小

    # 5. 保存图片（路径：picture1/DEGM_CCDF_网络名.png）
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{network_name}_CCDF.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"CCDF图已保存到：{save_path}")
    return save_path  # 返回保存路径，便于test1.py记录