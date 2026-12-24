import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from sir_simulation import F_influence
from utils import load_centralities_from_excel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cal_Jaccard_coefficient(list1, list2, k):
    """计算两个列表在top-k下的Jaccard相似系数"""
    set1 = set(list1[:k])
    set2 = set(list2[:k])

    intersection = set1.intersection(set2)
    union = set1.union(set2)

    if len(union) == 0:
        return 0.0
    return len(intersection) / len(union)


def run_jaccard_vs_topk_experiment(G, network_name, methods, network_dir, beta, gamma, sir_samples, tmax,
                                   k_min=5, k_max=100, k_step=5, save_dir=None):
    """运行Jaccard系数随top-k变化实验并绘图"""
    nodes = sorted(G.nodes())
    N = len(nodes)
    k_max = min(k_max, N)  # 小网络用实际节点数作为上限
    print(f"为 {network_name} 生成top-k与Jaccard系数关系图...")

    # 计算真实影响力
    F_real = F_influence(G, beta, samples=sir_samples, gamma=gamma)
    real_ranking = sorted(F_real.items(), key=lambda x: x[1], reverse=True)
    real_nodes = [node for node, _ in real_ranking]

    # 准备k范围
    k_range = range(k_min, k_max + 1, k_step)
    jaccard_results = {method: [] for method in methods}

    # 计算每个方法在不同k下的Jaccard系数
    for name in methods:
        # 从Excel加载方法排序数据
        _, values, excel_nodes = load_centralities_from_excel(network_name, name,
                                                              os.path.join(network_dir, f"{name}.xlsx"))

        for k in k_range:
            jaccard_coef = cal_Jaccard_coefficient(excel_nodes, real_nodes, k)
            jaccard_results[name].append(jaccard_coef)

    # 绘制关系图
    plt.figure(figsize=(10, 7), dpi=150)
    markers = ['o', '>', 'o', 'p', 'v', '*', 's', 'D', 'h', '^']
    custom_colors = ['#71B8EC', '#6495ED', '#299D8F', 'c', '#8AB07C', '#2E8B57', "#E7C66B", '#F3A361', '#A9A9A9',
                     '#DC143C']
    colors = custom_colors[:len(methods)]

    for i, method in enumerate(methods):
        try:
            if len(jaccard_results[method]) != len(k_range):
                print(f"警告：{method} 数据长度异常，跳过")
                continue

            plt.plot(k_range, jaccard_results[method], label=method,
                     marker=markers[i % len(markers)], color=colors[i % len(colors)],
                     linewidth=5, markersize=8)
        except Exception as e:
            print(f"绘制 {method} 失败: {str(e)}")
            continue

    plt.xlabel('Top-k', fontsize=21)
    plt.ylabel('Jaccard Similarity', fontsize=21)

    # 设置坐标轴范围
    plt.xlim(k_min - k_step, k_max + k_step)

    # 动态计算y轴范围
    all_jaccard_values = [jaccard for method in methods for jaccard in jaccard_results[method]
                          if not np.isnan(jaccard) and not np.isinf(jaccard)]

    if not all_jaccard_values:
        min_jaccard, max_jaccard = 0.0, 1.0
    else:
        min_jaccard = min(all_jaccard_values)
        max_jaccard = max(all_jaccard_values)
        padding = 0.1 * (max_jaccard - min_jaccard)
        min_jaccard = max(0.0, min_jaccard - padding)  # Jaccard系数不能小于0
        max_jaccard = min(1.0, max_jaccard + padding)  # Jaccard系数不能大于1

    plt.ylim(min_jaccard, max_jaccard)

    plt.legend(
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=10,
        borderaxespad=0
    )

    # 设置横坐标刻度
    plt.xticks(range(k_min + k_step, k_max + 1, k_step * 2))
    plt.gca().xaxis.set_minor_locator(MultipleLocator(k_step))
    plt.tight_layout(pad=3)
    plt.gca().tick_params(axis='both', which='major', labelsize=18)

    out_dir = save_dir if save_dir is not None else os.path.join(BASE_DIR, "picture1")
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"{network_name}_Jaccard.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return jaccard_results


def run_jaccard_comparison_experiment(G, network_name, methods, network_dir, beta, gamma, sir_samples, tmax,
                                      k_values=None, save_dir=None):
    """运行多k值Jaccard系数对比实验"""
    if k_values is None:
        k_values = [10, 25, 50, 100]

    nodes = sorted(G.nodes())
    print(f"为 {network_name} 生成多k值Jaccard系数对比图...")

    # 计算真实影响力
    F_real = F_influence(G, beta, samples=sir_samples, gamma=gamma)
    real_ranking = sorted(F_real.items(), key=lambda x: x[1], reverse=True)
    real_nodes = [node for node, _ in real_ranking]

    # 计算每个方法在不同k值下的Jaccard系数
    comparison_results = {method: [] for method in methods}

    for name in methods:
        # 从Excel加载方法排序数据
        _, values, excel_nodes = load_centralities_from_excel(network_name, name,
                                                              os.path.join(network_dir, f"{name}.xlsx"))

        for k in k_values:
            jaccard_coef = cal_Jaccard_coefficient(excel_nodes, real_nodes, k)
            comparison_results[name].append(jaccard_coef)

    # 绘制柱状图对比
    x = np.arange(len(k_values))
    width = 0.8 / len(methods)

    plt.figure(figsize=(12, 6), dpi=150)

    custom_colors = ['purple', 'orange', 'green', 'blue', 'violet', 'pink',
                     'brown', 'gray', 'teal', 'black']
    colors = custom_colors[:len(methods)]

    for i, method in enumerate(methods):
        plt.bar(x + i * width - width * (len(methods) - 1) / 2,
                comparison_results[method], width, label=method, color=colors[i % len(colors)])

    plt.xlabel('Top-k', fontsize=15)
    plt.ylabel('Jaccard Similarity', fontsize=15)
    plt.title(f'{network_name} - Jaccard系数对比', fontsize=16)
    plt.xticks(x, [f'Top-{k}' for k in k_values])
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.ylim(0, 1)

    plt.tight_layout()
    out_dir = save_dir if save_dir is not None else os.path.join(BASE_DIR, "picture1")
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"{network_name}_Jaccard系数对比图.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return comparison_results