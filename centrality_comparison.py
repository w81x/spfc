import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import os
import gc
import time
import psutil
import pandas as pd
from multiprocessing import Process, Event
from base_centralities import *
from extended_centralities import *
from entropy_calculator import calculate_information_entropy
from sir_simulation import F_influence, run_SIR_experiment
from utils import *
from tqdm import tqdm
from experiments.monotonicity import calculate_monotonicity
from experiments.kendall_vs_beta import run_kendall_vs_beta_experiment
from experiments.sir_comparison import run_sir_comparison_experiment
from experiments.ccdf import run_ccdf_experiment
from experiments.Jaccard import *
from experiments.imprecision_analysis import run_imprecision_analysis

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
# 确保实验结果汇总目录存在
os.makedirs(os.path.join(BASE_DIR, 'experiment_results'), exist_ok=True)


# ==== 算法时间效率与内存开销测量 ====
def measure_time(func, G):

    gc.collect()
    t_start = time.perf_counter()
    result = func(G)
    elapsed = time.perf_counter() - t_start
    return result, elapsed


def _run_func_in_child(func, G, ready_event, go_event, done_event):

    ready_event.set()
    go_event.wait()
    try:
        func(G)
    finally:
        done_event.set()


def measure_memory(func, G, sample_interval=0.0005):

    ready_event = Event()
    go_event = Event()
    done_event = Event()

    p = Process(target=_run_func_in_child, args=(func, G, ready_event, go_event, done_event))
    p.start()

    try:
        ready_event.wait()
        child = psutil.Process(p.pid)
        base_rss = child.memory_info().rss
        peak_rss = base_rss

        go_event.set()

        while not done_event.is_set():
            try:
                rss = child.memory_info().rss
            except psutil.NoSuchProcess:
                break
            if rss > peak_rss:
                peak_rss = rss
            time.sleep(sample_interval)

        done_event.wait()
        try:
            rss = child.memory_info().rss
            if rss > peak_rss:
                peak_rss = rss
        except psutil.NoSuchProcess:
            pass
    finally:
        p.join(timeout=10)
        if p.is_alive():
            p.terminate()
            p.join()

    return max(0.0, (peak_rss - base_rss) / (1024 * 1024))  # 字节 -> MB


def _compute_dc(G):
    """DC 中心性"""
    return dict(nx.degree_centrality(G))


if __name__ == "__main__":
    # 参数设置
    tmax = 20  # 时间步
    sir_samples = 1000  # 样本量
    tau_samples = 1000  # Kendall Tau计算实验次数
    centrality_dir = os.path.join(BASE_DIR, "experiment_results")  # 中心性存储目录
    networks = {
        # Jazz
        "jazz": {"loader": nx.read_gml, "args": (os.path.join(BASE_DIR, "networks", "jazz_new.gml"),)},
        # NetScience
        "NS_sub": {"loader": nx.read_gml, "args": (os.path.join(BASE_DIR, "networks", "NS_sub_new.gml"),)},
        # Email
        "email": {"loader": nx.read_gml, "args": (os.path.join(BASE_DIR, "networks", "email_new.gml"),)},
        # Yeast
        "yeast_sub": {"loader": nx.read_gml, "args": (os.path.join(BASE_DIR, "networks", "yeast_sub_new.gml"),)},
        # Facebook
        "facebook_combined": {"loader": nx.read_gml, "args": (os.path.join(BASE_DIR, "networks", "facebook_combined_new.gml"),)},
        #Bio-dmela
        "bio-dmela": {"loader": load_matrix_market, "args": (os.path.join(BASE_DIR, "networks", "bio-dmela.mtx"),)},
        # Bio-grid-human
        "bio-grid-human": {"loader": read_txt, "args": (os.path.join(BASE_DIR, "networks", "bio-grid-human.txt"),)},
        # Ca-AstroPh
        "ca-AstroPh": {"loader": load_matrix_market, "args": (os.path.join(BASE_DIR, "networks", "ca-AstroPh.mtx"),)},
        # CA-CondMat
        "CA-CondMat": {"loader": read_txt, "args": (os.path.join(BASE_DIR, "networks", "CA-CondMat.txt"),)},

    }

    # 存储所有网络的结果
    all_results = {}
    # 汇总所有网络的实验数值
    all_tau_summary = []
    all_jaccard_summary = {}
    all_imprecision_summary = {}
    # 中心性计算函数映射
    centrality_functions = {
        "BC": calculate_bc,  
        "k-shell": calculate_k_shell,  
        "CC": calculate_cc,  
        "DC": _compute_dc,  
        #添加其他中心性方法对比


        "SPFC": calculate_SPFC,
    }
    methods = list(centrality_functions.keys())

    print("\n===== 开始分析阶段 =====")
    for network_name, config in networks.items():
        try:
            print(f"\n\n===== 正在处理网络: {network_name} =====")
            print(f"加载网络数据...")
            G = config["loader"](*config["args"])
            print(f"节点数: {len(G)}, 边数: {G.number_of_edges()}")
            # 预处理（去除自环和提取最大连通子图）
            G.remove_edges_from(nx.selfloop_edges(G))
            print(f"已去除自环，处理后边数: {G.number_of_edges()}")

            if not nx.is_connected(G):
                print("图不连通，提取最大连通子图...")
                largest_cc = max(nx.connected_components(G), key=len)
                G = G.subgraph(largest_cc).copy()
                print(f"提取最大连通子图后，节点数: {len(G)}, 边数: {G.number_of_edges()}")
            # ------------------------------------------------------------------------------
            nodes = sorted(G.nodes())

            if len(G) == 0:
                print(f"警告: 网络 '{network_name}' 为空，跳过...")
                continue

            n = len(G)
            m = G.number_of_edges()
            print(f"网络节点数: {n}, 边数: {m}")

            # 计算epidemic阈值β_th
            degrees = [d for nd, d in G.degree()]
            avg_degree = np.mean(degrees)
            avg_squared_degree = np.mean(np.square(degrees))
            beta_th = avg_degree / (avg_squared_degree - avg_degree)

            # 设置β为略大于阈值
            beta = beta_th * 1.1
            gamma = 1
            print(f"网络epidemic阈值β_th: {beta_th:.4f}, 使用感染率β: {beta:.4f}")

            # 计算真实影响力F
            print("正在计算节点真实影响力...")
            F = F_influence(G, beta, tau_samples, gamma, tmax)
            Y = [F[node] for node in nodes]

            # 准备存储中心性结果
            centralities = {}
            timing_results = {}      # 每个算法的运行时间（秒）
            memory_results = {}      # 每个算法的内存峰值（MB）


            network_dir = os.path.join(centrality_dir, network_name)
            os.makedirs(network_dir, exist_ok=True)

            exp_network_dir = os.path.join(centrality_dir, network_name)
            os.makedirs(exp_network_dir, exist_ok=True)
            print(f"计算中心性方法进度（含实际运行时间测量）:")
            for method in tqdm(methods, desc=f"{network_name} 中心性计算"):
                method_file = os.path.join(network_dir, f"{method}.xlsx")
                print(f"计算 {method} 中心性...")
                centralities[method], elapsed = measure_time(centrality_functions[method], G)
                memory_mb = measure_memory(centrality_functions[method], G)
                timing_results[method] = elapsed
                memory_results[method] = memory_mb

                save_centralities_to_excel({method: centralities[method]}, network_name, method_file)
                print(f"已保存 {method} 中心性结果到 {method_file}，"
                      f"耗时: {elapsed:.6f} s，内存峰值: {memory_mb:.6f} MB")

            print(f"\n========== {network_name} 各算法时间效率与内存开销 "
                  f"(n={n}, m={m}) ==========")
            print(f"{'方法':<12} {'时间(s)':<18} {'内存(MB)':<14}")
            print("-" * 46)
            for method in methods:
                print(f"{method:<12} {timing_results[method]:<18.6f} {memory_results[method]:<14.6f}")
            print("=" * 46)

            time_df = pd.DataFrame([
                {
                    "network": network_name,
                    "method": method,
                    "time_s": round(timing_results[method], 6),
                }
                for method in methods
            ])
            time_csv = os.path.join(exp_network_dir, f"{network_name}_time.csv")
            time_df.to_csv(time_csv, index=False, encoding="utf-8-sig", float_format="%.6f")
            print(f"已保存运行时间数据到 {time_csv}")
            memory_df = pd.DataFrame([
                {
                    "network": network_name,
                    "method": method,
                    "memory_mb": round(memory_results[method], 6),
                }
                for method in methods
            ])
            memory_csv = os.path.join(exp_network_dir, f"{network_name}_memory.csv")
            memory_df.to_csv(memory_csv, index=False, encoding="utf-8-sig", float_format="%.6f")
            print(f"已保存内存开销数据到 {memory_csv}")

            # 准备Kendall Tau计算数据
            X_data = {}
            tau_values = {}

            print(f"计算Kendall Tau系数进度:")
            for name in tqdm(methods, desc=f"{network_name} Kendall系数计算"):
                _, values, excel_nodes = load_centralities_from_excel(network_name, name,
                                                                      os.path.join(network_dir, f"{name}.xlsx"))

                # 确保影响力值F按照Excel中的节点顺序排列
                F_sorted = [F[node] for node in excel_nodes]

                X_data[name] = values
                tau_values[name] = cal_Kendall_tau_coefficient(values, F_sorted)

            # 计算排名单调性
            monotonicity_results = calculate_monotonicity(network_name, methods, network_dir)
            all_results[network_name] = {}
            all_results[network_name]["monotonicity"] = monotonicity_results

            # 存储Kendall Tau结果
            all_results[network_name].update({
                "tau_values": tau_values
            })

            # 打印当前网络结果
            print(f"\nKendall Tau系数结果 :")
            for method, tau in tau_values.items():
                print(f"{method}: {tau:.6f}")

            # 2. 计算网络拓扑属性
            avg_shortest_path = nx.average_shortest_path_length(G)
            avg_degree = 2 * G.number_of_edges() / G.number_of_nodes()
            clustering_coeff = nx.average_clustering(G)
            density = nx.density(G)
            # 度异质性 ⟨k²⟩/⟨k⟩²
            degrees = [d for _, d in G.degree()]
            k2_mean = np.mean(np.square(degrees))
            k_mean_sq = np.mean(degrees) ** 2
            degree_heterogeneity = k2_mean / k_mean_sq if k_mean_sq > 0 else 0.0
            # 模块度
            try:
                communities = nx.community.greedy_modularity_communities(G)
                modularity = nx.community.modularity(G, communities)
            except Exception:
                modularity = float('nan')
            assortativity = nx.degree_assortativity_coefficient(G)

            # 3. 打印属性
            print(f"平均最短路径长度 <d> = {avg_shortest_path:.4f}")
            print(f"平均度 k_mean = {avg_degree:.4f}")
            print(f"度异质性 ⟨k²⟩/⟨k⟩² = {degree_heterogeneity:.4f}")
            print(f"平均聚类系数 c = {clustering_coeff:.4f}")
            print(f"模块度 Q = {modularity:.4f}")
            print(f"度-度相关性 r = {assortativity:.4f}")
            print(f"网络密度 density = {density:.4f}")
            tau_results, tau_avg_results = run_kendall_vs_beta_experiment(  # 修改行
                G, network_name, methods, network_dir, beta_th, gamma, sir_samples, tmax,
                save_dir=exp_network_dir
            )

            # 保存 Kendall Tau 逐点数据 (每个 β 值下的 τ)
            beta_range = np.arange(0.5 * beta_th, 1.5 * beta_th + 0.01 * beta_th, 0.1 * beta_th)
            tau_all_rows = []
            for method, tau_list in tau_results.items():
                for bi, beta_val in enumerate(beta_range):
                    tau_all_rows.append({
                        "network": network_name, "method": method,
                        "beta": round(beta_val, 6),
                        "beta_ratio": round(beta_val / beta_th, 6),
                        "tau": round(tau_list[bi], 6)
                    })
                tau_all_rows.append({
                    "network": network_name, "method": method,
                    "beta": "avg", "beta_ratio": "avg",
                    "tau": round(tau_avg_results[method], 6)
                })
            tau_all_df = pd.DataFrame(tau_all_rows)
            tau_all_csv = os.path.join(exp_network_dir, f"{network_name}_kendall_tau.csv")
            tau_all_df.to_csv(tau_all_csv, index=False, encoding="utf-8-sig", float_format="%.6f")
            all_tau_summary.append(tau_all_df)
            print(f"已保存 Kendall Tau 完整数据 (逐点+平均值) 到 {tau_all_csv}")

            print(f"\n{network_name} 各方法的Kendall系数（所有感染率下的平均值）：")  # 新增行
            for method, avg_tau in tau_avg_results.items():  # 新增行
                print(f"{method}: {avg_tau:.6f}")  # 新增行

            all_results[network_name]["tau_avg"] = tau_avg_results  # 新增行

            # 运行Jaccard系数实验
            jaccard_results = run_jaccard_vs_topk_experiment(
                G, network_name, methods, network_dir,
                beta, gamma, sir_samples, tmax,
                save_dir=exp_network_dir
            )

            # 保存 Jaccard 数值到 CSV
            jaccard_rows = []
            for method, jacc_list in jaccard_results.items():
                for ki, jv in enumerate(jacc_list):
                    k_val = 5 + ki * 5  # k_min=5, k_step=5
                    jaccard_rows.append(
                        {"network": network_name, "method": method, "k": k_val, "jaccard": round(jv, 6)})
                jaccard_rows.append(
                    {"network": network_name, "method": method, "k": "avg", "jaccard": round(np.mean(jacc_list), 6)})
            jaccard_df = pd.DataFrame(jaccard_rows)
            jaccard_csv_path = os.path.join(exp_network_dir, f"{network_name}_jaccard.csv")
            jaccard_df.to_csv(jaccard_csv_path, index=False, encoding="utf-8-sig", float_format="%.6f")
            for method in jaccard_results:
                all_jaccard_summary.setdefault(method, {})[network_name] = jaccard_results[method]
            print(f"已保存 Jaccard 数值到 {jaccard_csv_path}")

            # ------------------- 不精确度分析 -------------------
            print(f"\n===== {network_name}: 开始不精确度分析 =====")
            imprecision_results = run_imprecision_analysis(
                G=G,
                network_name=network_name,
                methods=methods,
                network_dir=network_dir,
                beta=beta,
                gamma=gamma,
                tmax=tmax,
                sir_samples=1000,
                p_range=np.linspace(0.01, 0.2, 20),
                save_dir=exp_network_dir
            )

            # 保存不精确度数值到 CSV
            imprecision_rows = []
            for method, df in imprecision_results.items():
                epsilons = df["epsilon"].values
                for _, row in df.iterrows():
                    imprecision_rows.append({
                        "network": network_name, "method": method,
                        "p": round(row["p"], 6), "epsilon": round(row["epsilon"], 6)
                    })
                # 平均值行
                imprecision_rows.append({
                    "network": network_name, "method": method,
                    "p": "avg", "epsilon": round(np.mean(epsilons), 6)
                })
            imprecision_df = pd.DataFrame(imprecision_rows)
            imprecision_csv_path = os.path.join(exp_network_dir, f"{network_name}_imprecision.csv")
            imprecision_df.to_csv(imprecision_csv_path, index=False, encoding="utf-8-sig", float_format="%.6f")
            all_imprecision_summary[network_name] = imprecision_df
            print(f"已保存不精确度数值到 {imprecision_csv_path}")
        except Exception as e:
            print(f"处理网络 '{network_name}' 时出错: {str(e)}")

        continue
