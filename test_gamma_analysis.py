"""
γ 敏感性分析：固定 β = 1.1 * β_th，变化 γ 值，观察 Kendall Tau 的变化。
用于说明为何固定 γ=1 以及 γ 取值变化对实验结果的影响。
"""
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd

from base_centralities import *
from extended_centralities import *
from EoN import fast_SIR
from utils import (read_csv, read_txt, load_matrix_market,
                   load_centralities_from_excel, cal_Kendall_tau_coefficient)
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
os.makedirs(os.path.join(BASE_DIR, 'picture2'), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'centrality_data'), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'gamma_data'), exist_ok=True)


def F_influence_multi_gamma(G, beta, samples, gamma_values, tmax=20):
    F_all = {gamma: {} for gamma in gamma_values}
    nodes = list(G.nodes())
    for node in tqdm(nodes, desc="计算F(γ)"):
        for gamma in gamma_values:
            total_R = 0
            for _ in range(samples):
                t, S, I, R = fast_SIR(G, beta, gamma,
                                      initial_infecteds=[node], tmax=tmax)
                total_R += R[-1]
            F_all[gamma][node] = total_R / samples
    return F_all


if __name__ == "__main__":
    tmax = 20
    sir_samples = 1000
    centrality_dir = os.path.join(BASE_DIR, "centrality_data")
    gamma_data_dir = os.path.join(BASE_DIR, "gamma_data")

    # 网络配置
    networks = {
        "jazz":               {"loader": nx.read_gml,        "args": (os.path.join(BASE_DIR, "networks", "jazz_new.gml"),)},
        "NS_sub":             {"loader": nx.read_gml,        "args": (os.path.join(BASE_DIR, "networks", "NS_sub_new.gml"),)},
        "email":              {"loader": nx.read_gml,        "args": (os.path.join(BASE_DIR, "networks", "email_new.gml"),)},
        "yeast_sub":          {"loader": nx.read_gml,        "args": (os.path.join(BASE_DIR, "networks", "yeast_sub_new.gml"),)},
        "facebook_combined":  {"loader": nx.read_gml,        "args": (os.path.join(BASE_DIR, "networks", "facebook_combined_new.gml"),)},
        "bio-dmela":          {"loader": load_matrix_market, "args": (os.path.join(BASE_DIR, "networks", "bio-dmela.mtx"),)},
        "bio-grid-human":     {"loader": read_txt,           "args": (os.path.join(BASE_DIR, "networks", "bio-grid-human.txt"),)},
        "ca-AstroPh":         {"loader": load_matrix_market, "args": (os.path.join(BASE_DIR, "networks", "ca-AstroPh.mtx"),)},
        "CA-CondMat":         {"loader": read_txt,           "args": (os.path.join(BASE_DIR, "networks", "CA-CondMat.txt"),)},
    }

    # 中心性方法
    centrality_functions = {
        "BC":     calculate_bc,
        "k-shell": calculate_k_shell,
        "CC":     calculate_cc,
        "DC":     lambda G: dict(nx.degree_centrality(G)),
        "ILC":    calculate_ILC,
        "LASPN":  calculate_LASPN,
        "NHGS":   calculate_NHGS,
        "DKBC":   calculate_dkbc,
        "SIGM":   calculate_sigms,
        "SPFC":   calculate_SPFC,
    }
    methods = list(centrality_functions.keys())

    # γ 取值范围
    gamma_values = [0.1, 0.25, 0.5, 0.75, 1.0]

    # 汇总存储
    all_gamma_summary = []

    print("\n===== γ 敏感性分析 =====")
    for network_name, config in networks.items():
        try:
            print(f"\n\n===== 正在处理网络: {network_name} =====")

            # 加载并预处理网络
            G = config["loader"](*config["args"])
            G.remove_edges_from(nx.selfloop_edges(G))
            if not nx.is_connected(G):
                largest_cc = max(nx.connected_components(G), key=len)
                G = G.subgraph(largest_cc).copy()
            print(f"网络节点数: {len(G)}, 边数: {G.number_of_edges()}")

            # 计算 β_th，固定 β = 1.1 * β_th
            degrees = [d for _, d in G.degree()]
            avg_degree = np.mean(degrees)
            avg_squared_degree = np.mean(np.square(degrees))
            beta_th = avg_degree / (avg_squared_degree - avg_degree)
            beta = beta_th * 1.1
            print(f"β_th = {beta_th:.4f}, 固定 β = {beta:.4f}")

            network_dir = os.path.join(centrality_dir, network_name)

            # 确保中心性数据已计算（若无则计算并保存）
            for method in tqdm(methods, desc=f"{network_name} 中心性检查"):
                method_file = os.path.join(network_dir, f"{method}.xlsx")
                if not os.path.exists(method_file):
                    print(f"  计算 {method} 中心性...")
                    cent = centrality_functions[method](G)
                    from utils import save_centralities_to_excel
                    save_centralities_to_excel({method: cent}, network_name, method_file)

            # 一次遍历计算所有 γ 值的 F
            print(f"计算 {len(gamma_values)} 个 γ 值的真实影响力...")
            F_all = F_influence_multi_gamma(G, beta, samples=sir_samples,
                                            gamma_values=gamma_values, tmax=tmax)

            # 对不同 γ 值计算 Kendall Tau
            tau_results = {method: [] for method in methods}
            for gamma in gamma_values:
                F_gamma = F_all[gamma]
                for name in methods:
                    _, values, excel_nodes = load_centralities_from_excel(
                        network_name, name,
                        os.path.join(network_dir, f"{name}.xlsx")
                    )
                    F_sorted = [F_gamma[node] for node in excel_nodes]
                    tau = cal_Kendall_tau_coefficient(values, F_sorted)
                    tau_results[name].append(tau)

            net_gamma_dir = os.path.join(gamma_data_dir, network_name)
            os.makedirs(net_gamma_dir, exist_ok=True)
            gamma_rows = []
            for method, tau_list in tau_results.items():
                for gi, gamma in enumerate(gamma_values):
                    gamma_rows.append({
                        "network": network_name, "method": method,
                        "gamma": gamma, "tau": round(tau_list[gi], 6)
                    })
                gamma_rows.append({
                    "network": network_name, "method": method,
                    "gamma": "avg", "tau": round(np.mean(tau_list), 6)
                })
            gamma_df = pd.DataFrame(gamma_rows)
            gamma_csv = os.path.join(net_gamma_dir, f"{network_name}_gamma.csv")
            gamma_df.to_csv(gamma_csv, index=False, encoding="utf-8-sig", float_format="%.6f")
            all_gamma_summary.append(gamma_df)
            print(f"已保存 γ 敏感性数据到 {gamma_csv}")

            # ========== 绘图：τ vs γ ==========
            plt.figure(figsize=(10, 7), dpi=150)
            markers = ['o', '>', 'p', 'v', '*', 's', 'D', 'h', '^', 'x']
            colors = ['#71B8EC', '#6495ED', '#299D8F', 'c', '#8AB07C', '#2E8B57',
                      "#E7C66B", '#F3A361', '#A9A9A9', '#DC143C']

            for i, method in enumerate(methods):
                plt.plot(gamma_values, tau_results[method], label=method,
                         marker=markers[i % len(markers)], color=colors[i % len(colors)],
                         linewidth=5, markersize=8)

            plt.xlabel(r'$\gamma$', fontsize=21)
            plt.ylabel(r'$\tau$', fontsize=21)
            plt.xticks(gamma_values, [str(g) for g in gamma_values])
            plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=10, borderaxespad=0)
            plt.gca().tick_params(axis='both', which='major', labelsize=14)
            plt.tight_layout(pad=3)

            save_path = os.path.join(BASE_DIR, "picture2", f"{network_name}_gamma_sensitivity.png")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"已保存 γ 敏感性图到 {save_path}")

            # 打印 γ=1 时的 τ 值
            print(f"\n{network_name} 各方法的 Kendall τ (γ=1):")
            for method in methods:
                idx = gamma_values.index(1.0)
                print(f"  {method}: {tau_results[method][idx]:.4f}")

        except Exception as e:
            print(f"处理网络 '{network_name}' 时出错: {str(e)}")
            import traceback
            traceback.print_exc()

    #汇总保存
    print("\n\n===== 汇总 γ 敏感性分析结果 =====")
    if all_gamma_summary:
        gamma_all = pd.concat(all_gamma_summary, ignore_index=True)
        gamma_all.to_csv(os.path.join(gamma_data_dir, "all_networks_gamma_sensitivity.csv"),
                         index=False, encoding="utf-8-sig", float_format="%.6f")
        print(f"已保存 γ 敏感性分析总表到 {gamma_data_dir}/all_networks_gamma_sensitivity.csv")

    # 打印 γ 变化对 τ 的影响幅度（全网络平均）
    print("\n\n===== γ 变化对 τ 的影响幅度（各方法在全网络上的平均） =====")
    if all_gamma_summary:
        combined = pd.concat(all_gamma_summary, ignore_index=True)
        print(f"{'Method':<10}", end="")
        for g in gamma_values:
            print(f" γ={g:<5}", end="")
        print("  max|Δτ|")
        for method in methods:
            print(f"{method:<10}", end="")
            method_taus = []
            for g in gamma_values:
                subset = combined[(combined["method"] == method) & (combined["gamma"] == g)]
                avg_t = subset["tau"].mean() if len(subset) > 0 else 0
                method_taus.append(avg_t)
                print(f" {avg_t:.4f}", end="")
            max_delta = max(method_taus) - min(method_taus) if method_taus else 0
            print(f"  {max_delta:.4f}")

    print("\n===== γ 敏感性分析完成 =====")