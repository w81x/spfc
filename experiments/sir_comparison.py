# import os
# import numpy as np
# import matplotlib.pyplot as plt
# from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
# from matplotlib.ticker import MultipleLocator
# from sir_simulation import run_SIR_experiment
# from utils import load_centralities_from_excel
#
#
# def run_sir_comparison_experiment(G, network_name, methods, network_dir, beta, gamma, tmax, sir_samples):
#     """运行SIR传播对比实验并绘图"""
#     total_nodes = len(G)
#     k = 10
#     print(f"当前网络节点数: {total_nodes}, 自动设置种子节点数k={k}")
#     seed_nodes_dict = {}
#     for name in methods:
#         # 从Excel加载排序后的节点列表，取前k个作为种子节点
#         _, _, excel_nodes = load_centralities_from_excel(network_name, name,
#                                                          os.path.join(network_dir, f"{name}.xlsx"))
#         seed_nodes_dict[name] = excel_nodes[:k]
#
#     time_steps = np.linspace(0, tmax, num=tmax)
#     sir_results = {key: [] for key in seed_nodes_dict}
#
#     for exp_idx in range(sir_samples):
#         if exp_idx % 200 == 0:
#             print(f"  完成第 {exp_idx}/{sir_samples} 次SIR模拟")
#         for key, seeds in seed_nodes_dict.items():
#             t, infected = run_SIR_experiment(G, seeds, beta, gamma, tmax)
#             infected_interpolated = np.interp(time_steps, t, infected)
#             # 转换为感染比例
#             infected_ratio = infected_interpolated
#             sir_results[key].append(infected_ratio)
#
#     # 计算平均值
#     avg_sir_results = {key: np.mean(values, axis=0) for key, values in sir_results.items()}
#
#     # 绘制SIR传播对比图
#     plt.figure(figsize=(14, 9), dpi=150)
#
#     markers = ['o', 's', 'D', 'p', '*', 'h', '+',   'd', 'P','X', 'o', 's', '*', 'D']
#     custom_colors = ['purple', 'orange', 'green', 'blue', 'violet', 'pink',
#                      'brown', 'gray', 'teal', 'black']
#     colors = custom_colors[:len(methods)]
#     ax = plt.gca()
#
#     # 定义放大区域的索引
#     zoom_start = int(tmax * 0.8)
#     zoom_end = tmax
#     zoom_indices = np.arange(zoom_start, zoom_end)
#
#     for idx, (key, avg_values) in enumerate(avg_sir_results.items()):
#         try:
#             ax.plot(
#                 time_steps,
#                 avg_values,
#                 label=key,
#                 color=colors[idx % len(colors)],
#                 marker=markers[idx % len(markers)],
#                 linewidth=2.5,
#                 markersize=6,
#                 alpha=0.85
#             )
#         except Exception as e:
#             print(f"绘制SIR曲线 {key} 时出错: {str(e)}")
#             continue
#
#     # 主图设置
#     ax.set_title(f'{network_name} ', fontsize=20)
#     ax.set_xlabel('t', fontsize=20)
#     # 主图刻度字体大小（可添加到主图设置部分）
#     ax.tick_params(axis='both', which='major', labelsize=17)  # 例如设置为12
#     ax.set_ylabel('F(t)', fontsize=20)
#     ax.grid(False)
#     ax.legend(loc='upper left', fontsize=10, bbox_to_anchor=(0.02, 0.98))
#
#     # # 放大子图
#     # ax_inset = inset_axes(
#     #     ax,
#     #     width="90%",
#     #     height="70%",
#     #     loc='lower right',
#     #     bbox_to_anchor=(0.1, 0.1, 0.85, 0.65),
#     #     bbox_transform=ax.transAxes
#     # )
#     #
#     # for idx, (key, avg_values) in enumerate(avg_sir_results.items()):
#     #     ax_inset.plot(
#     #         time_steps[zoom_indices],
#     #         avg_values[zoom_indices],
#     #         color=colors[idx % len(colors)],
#     #         marker=markers[idx % len(markers)],
#     #         linewidth=3,
#     #         markersize=7,
#     #         alpha=0.9
#     #     )
#     #
#     # # 子图刻度调整
#     # zoom_values = []
#     # for _, avg_values in avg_sir_results.items():
#     #     zoom_part = avg_values[zoom_indices]
#     #     zoom_values.extend(zoom_part)
#     #
#     # if zoom_values:
#     #     min_val = np.min(zoom_values)
#     #     max_val = np.max(zoom_values)
#     #     lower_ylim = max(0, min_val - 0.005)
#     #     upper_ylim = min(1, max_val + 0.005)
#     #     ax_inset.set_ylim(lower_ylim, upper_ylim)
#     #     ax_inset.yaxis.set_major_locator(MultipleLocator(0.05))
#     # else:
#     #     ax_inset.set_ylim(0, 1)
#     #     ax_inset.yaxis.set_major_locator(MultipleLocator(0.1))
#     #
#     # # ax_inset.set_title('后期感染细节放大', fontsize=12)
#     # # ax_inset.set_xlabel('时间步', fontsize=10)
#     # # ax_inset.set_ylabel('感染比例', fontsize=10)
#     # ax_inset.grid(True, linestyle='--', alpha=0.7)
#     # ax_inset.tick_params(axis='both', which='major', labelsize=9)
#     #
#     # mark_inset(
#     #     ax, ax_inset,
#     #     loc1=3,
#     #     loc2=4,
#     #     fc="none",
#     #     ec="gray",
#     #     linestyle='--',
#     #     linewidth=2
#     # )
#
#     save_path = f'picture1/{network_name}_SIR传播对比图.png'
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close()
#
#     return avg_sir_results
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from matplotlib.ticker import MultipleLocator
from sir_simulation import run_SIR_experiment
from utils import load_centralities_from_excel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_sir_comparison_experiment(G, network_name, methods, network_dir, beta, gamma, tmax, sir_samples):
    """运行SIR传播对比实验并绘图"""
    total_nodes = len(G)
    k = 10
    print(f"当前网络节点数: {total_nodes}, 自动设置种子节点数k={k}")
    seed_nodes_dict = {}
    for name in methods:
        # 从Excel加载排序后的节点列表，取前k个作为种子节点
        _, _, excel_nodes = load_centralities_from_excel(network_name, name,
                                                         os.path.join(network_dir, f"{name}.xlsx"))
        seed_nodes_dict[name] = excel_nodes[:k]

    time_steps = np.linspace(0, tmax, num=tmax)
    sir_results = {key: [] for key in seed_nodes_dict}

    for exp_idx in range(sir_samples):
        if exp_idx % 200 == 0:
            print(f"  完成第 {exp_idx}/{sir_samples} 次SIR模拟")
        for key, seeds in seed_nodes_dict.items():
            t, infected = run_SIR_experiment(G, seeds, beta, gamma, tmax)
            infected_interpolated = np.interp(time_steps, t, infected)
            # 转换为感染比例
            infected_ratio = infected_interpolated
            sir_results[key].append(infected_ratio)

    # 计算平均值
    avg_sir_results = {key: np.mean(values, axis=0) for key, values in sir_results.items()}

    # ===================== 绘图样式已完全替换为你指定的风格 =====================
    plt.figure(figsize=(10, 7), dpi=150)
    markers = ['o', '>', 'o', 'p', 'v', '*', 's', 'D', 'h', '^']
    custom_colors = ['#71B8EC', '#6495ED', '#299D8F', 'c', '#8AB07C', '#2E8B57', "#E7C66B", '#F3A361', '#A9A9A9',
                     '#DC143C']
    colors = custom_colors[:len(methods)]
    ax = plt.gca()

    # 定义放大区域的索引
    zoom_start = int(tmax * 0.8)
    zoom_end = tmax
    zoom_indices = np.arange(zoom_start, zoom_end)

    for idx, (key, avg_values) in enumerate(avg_sir_results.items()):
        try:
            ax.plot(
                time_steps,
                avg_values,
                label=key,
                color=colors[idx % len(colors)],
                marker=markers[idx % len(markers)],
                linewidth=2,  # 统一粗细  5
                markersize=4,  # 统一标记大小   8
                alpha=1.0
            )
        except Exception as e:
            print(f"绘制SIR曲线 {key} 时出错: {str(e)}")
            continue

    # 主图样式（和你第一段代码完全一致）
    ax.set_xlabel('t', fontsize=21)
    ax.set_ylabel('F(t)', fontsize=21)
    ax.grid(False)

    # 图例位置、大小统一
    ax.legend(
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=10,
        borderaxespad=0
    )

    # 刻度字体大小统一
    ax.tick_params(axis='both', which='major', labelsize=18)
    plt.tight_layout(pad=3)

    # # 放大子图（保留你注释的代码，样式也同步统一）
    # ax_inset = inset_axes(
    #     ax,
    #     width="90%",
    #     height="70%",
    #     loc='lower right',
    #     bbox_to_anchor=(0.1, 0.1, 0.85, 0.65),
    #     bbox_transform=ax.transAxes
    # )
    #
    # for idx, (key, avg_values) in enumerate(avg_sir_results.items()):
    #     ax_inset.plot(
    #         time_steps[zoom_indices],
    #         avg_values[zoom_indices],
    #         color=colors[idx % len(colors)],
    #         marker=markers[idx % len(markers)],
    #         linewidth=5,
    #         markersize=8,
    #         alpha=1.0
    #     )
    #
    # # 子图刻度调整
    # zoom_values = []
    # for _, avg_values in avg_sir_results.items():
    #     zoom_part = avg_values[zoom_indices]
    #     zoom_values.extend(zoom_part)
    #
    # if zoom_values:
    #     min_val = np.min(zoom_values)
    #     max_val = np.max(zoom_values)
    #     lower_ylim = max(0, min_val - 0.005)
    #     upper_ylim = min(1, max_val + 0.005)
    #     ax_inset.set_ylim(lower_ylim, upper_ylim)
    #     ax_inset.yaxis.set_major_locator(MultipleLocator(0.05))
    # else:
    #     ax_inset.set_ylim(0, 1)
    #     ax_inset.yaxis.set_major_locator(MultipleLocator(0.1))
    #
    # ax_inset.grid(True, linestyle='--', alpha=0.7)
    # ax_inset.tick_params(axis='both', which='major', labelsize=9)
    #
    # mark_inset(
    #     ax, ax_inset,
    #     loc1=3,
    #     loc2=4,
    #     fc="none",
    #     ec="gray",
    #     linestyle='--',
    #     linewidth=2
    # )

    save_path = os.path.join(BASE_DIR, "picture1", f"{network_name}_SIR.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return avg_sir_results