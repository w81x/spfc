import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from sir_simulation import F_influence
from utils import load_centralities_from_excel, cal_Kendall_tau_coefficient

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_kendall_vs_beta_experiment(G, network_name, methods, network_dir, beta_th, gamma, sir_samples, tmax,
                                   save_dir=None):
    """运行肯德尔系数随感染率变化实验并绘图"""
    nodes = sorted(G.nodes())
    print(f"为 {network_name} 生成感染率与Kendall系数关系图...")
    beta_start = 0.5 * beta_th
    beta_end = 1.5 * beta_th
    beta_range = np.arange(beta_start, beta_end + 0.01 * beta_th, 0.1 * beta_th)
    tau_results = {method: [] for method in methods}

    for beta_val in beta_range:
        # 计算当前感染率对应的真实影响力F_beta
        F_beta = F_influence(G, beta_val, samples=sir_samples, gamma=gamma)

        # 计算当前感染率下的Kendall系数
        for name in methods:
            # 无参数方法使用Excel中的排序数据
            _, values, excel_nodes = load_centralities_from_excel(network_name, name,
                                                                  os.path.join(network_dir, f"{name}.xlsx"))
            Y_beta_sorted = [F_beta[node] for node in excel_nodes]

            tau_results[name].append(cal_Kendall_tau_coefficient(values, Y_beta_sorted))
    # 新增：计算每个方法在所有感染率下的Kendall值平均值
    tau_avg_results = {  # 新增代码块
        method: np.mean(tau_list) for method, tau_list in tau_results.items()
        if len(tau_list) > 0  # 避免空列表报错
    }  # 新增代码块
    # 绘制关系图
    plt.figure(figsize=(10, 7), dpi=150)
    markers = ['o', '>', 'o', 'p', 'v', '*', 's', 'D', 'h', '^']
    custom_colors = ['#71B8EC', '#6495ED', '#299D8F', 'c', '#8AB07C', '#2E8B57', "#E7C66B", '#F3A361', '#A9A9A9', '#DC143C']
    colors = custom_colors[:len(methods)]

    for i, method in enumerate(methods):
        try:
            if len(tau_results[method]) != len(beta_range):
                print(f"警告：{method} 数据长度异常，跳过")
                continue

            plt.plot(beta_range, tau_results[method], label=method,
                     marker=markers[i % len(markers)], color=colors[i % len(colors)],
                     linewidth=5, markersize=8)
        except Exception as e:
            print(f"绘制 {method} 失败: {str(e)}")
            continue

    plt.xlabel(r'$\beta/\beta_c$', fontsize=21)
    plt.ylabel(r'$\tau$', fontsize=21)
    # 在原有范围基础上，两边各增加 0.05*beta_th 的距离（可根据需要调整数值）
    offset = 0.05 * beta_th  # 偏移量，控制两边留白大小
    plt.xlim(beta_start - offset, beta_end + offset)

    # 动态计算 y 轴范围
    all_tau_values = [tau for method in methods for tau in tau_results[method] if
                      not np.isnan(tau) and not np.isinf(tau)]

    if not all_tau_values:
        min_tau, max_tau = 0.0, 1.0
    else:
        min_tau = min(all_tau_values)
        max_tau = max(all_tau_values)
        padding = 0.1 * (max_tau - min_tau)
        min_tau = min_tau - padding
        max_tau = max_tau + padding

    if np.isnan(min_tau) or np.isinf(min_tau):
        min_tau = 0.0
    if np.isnan(max_tau) or np.isinf(max_tau):
        max_tau = 1.0

    plt.ylim(min_tau, max_tau)
    plt.grid(False)
    plt.legend(
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=10,
        borderaxespad=0
    )

    # 设置横坐标刻度
    tick_labels = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]
    ticks = [label * beta_th for label in tick_labels]
    plt.xticks(ticks, [f"{label:.1f}" for label in tick_labels])
    plt.gca().xaxis.set_minor_locator(MultipleLocator(0.1 * beta_th))
    plt.tight_layout(pad=3)
    plt.gca().tick_params(axis='both', which='major', labelsize=18)  # 主刻度
    out_dir = save_dir if save_dir is not None else os.path.join(BASE_DIR, "picture1")
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"{network_name}_Kendall.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return tau_results,tau_avg_results