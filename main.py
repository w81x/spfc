import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import os
import pandas as pd
# 导入自定义模块
from base_centralities import *
from extended_centralities import *
from entropy_calculator import calculate_information_entropy
from sir_simulation import F_influence, run_SIR_experiment
from utils import read_csv, read_txt, read_excel, cal_Kendall_tau_coefficient, calculate_ranking_monotonicity, \
    calculate_rank_and_ccdf, extend_to_max_rank, load_matrix_market, save_centralities_to_excel, \
    load_centralities_from_excel
from tqdm import tqdm  # 新增：导入进度条库
# 导入实验模块
from experiments.monotonicity import calculate_monotonicity
from experiments.kendall_vs_beta import run_kendall_vs_beta_experiment
from experiments.Jaccard import *
from experiments.imprecision_analysis import run_imprecision_analysis

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
# 确保图片保存目录存在
os.makedirs(os.path.join(BASE_DIR, 'picture1'), exist_ok=True)
# 确保中心性数据存储目录存在
os.makedirs(os.path.join(BASE_DIR, 'centrality_data'), exist_ok=True)

if __name__ == "__main__":
    # 参数设置
    tmax = 20  # 时间步
    sir_samples = 1000  # 样本量
    tau_samples = 1000  # Kendall Tau计算实验次数
    centrality_dir = os.path.join(BASE_DIR, "centrality_data")  # 中心性存储目录
    networks = {
        "jazz": {"loader": nx.read_gml, "args": (os.path.join(BASE_DIR, "networks", "jazz_new.gml"),)},
        "NS_sub": {"loader": nx.read_gml, "args": (os.path.join(BASE_DIR, "networks", "NS_sub_new.gml"),)},
        "email": {"loader": nx.read_gml, "args": (os.path.join(BASE_DIR, "networks", "email_new.gml"),)},
        "yeast_sub": {"loader": nx.read_gml, "args": (os.path.join(BASE_DIR, "networks", "yeast_sub_new.gml"),)},
        "facebook_combined": {"loader": nx.read_gml, "args": (os.path.join(BASE_DIR, "networks", "facebook_combined_new.gml"),)},
        "bio-dmela": {"loader": load_matrix_market, "args": (os.path.join(BASE_DIR, "networks", "bio-dmela.mtx"),)},
        "bio-grid-human": {"loader": read_txt, "args": (os.path.join(BASE_DIR, "networks", "bio-grid-human.txt"),)},
        "ca-AstroPh": {"loader": load_matrix_market, "args": (os.path.join(BASE_DIR, "networks", "ca-AstroPh.mtx"),)},
        "CA-CondMat": {"loader": read_txt, "args": (os.path.join(BASE_DIR, "networks", "CA-CondMat.txt"),)},
    }
    # 存储所有网络的结果
    all_results = {}
    # 中心性计算函数映射
    centrality_functions = {
        "BC": calculate_bc,
        "k-shell": calculate_k_shell,
        "CC": calculate_cc,
        "DC": lambda G: dict(nx.degree_centrality(G)),
        "ILC": calculate_ILC,
        "LASPN": calculate_LASPN,
        "NHGS": calculate_NHGS,
        "DKBC": calculate_dkbc,
        "SIGM": calculate_sigms,
        "SPFC": calculate_SPFC,

    }
    methods = list(centrality_functions.keys())

    # 分析阶段：自动检测并计算缺失的中心性
    print("\n===== 开始分析阶段 =====")
    for network_name, config in networks.items():
        try:
            print(f"\n\n===== 正在处理网络: {network_name} =====")

            # 加载网络
            print(f"加载网络数据...")
            G = config["loader"](*config["args"])
            print(f"节点数: {len(G)}, 边数: {G.number_of_edges()}")
            # ------------------- 新增：预处理（去除自环和提取最大连通子图）-------------------
            # 去除自环（自环会影响中心性计算，尤其是EC）
            G.remove_edges_from(nx.selfloop_edges(G))
            print(f"已去除自环，处理后边数: {G.number_of_edges()}")

            # 确保图是连通的（针对EC等对连通性敏感的方法）
            if not nx.is_connected(G):
                print("图不连通，提取最大连通子图...")
                largest_cc = max(nx.connected_components(G), key=len)
                G = G.subgraph(largest_cc).copy()
                print(f"提取最大连通子图后，节点数: {len(G)}, 边数: {G.number_of_edges()}")
            # ------------------------------------------------------------------------------
            nodes = sorted(G.nodes())

            # 检查网络是否有效
            if len(G) == 0:
                print(f"警告: 网络 '{network_name}' 为空，跳过...")
                continue

            print(f"网络节点数: {len(G)}, 边数: {G.number_of_edges()}")

            # 计算epidemic阈值β_th
            degrees = [d for n, d in G.degree()]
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

            # 为当前网络创建专用目录
            network_dir = os.path.join(centrality_dir, network_name)
            os.makedirs(network_dir, exist_ok=True)
            print(f"计算中心性方法进度:")
            # 处理每个中心性方法
            for method in tqdm(methods, desc=f"{network_name} 中心性计算"):

                # 构建当前方法的文件路径
                method_file = os.path.join(network_dir, f"{method}.xlsx")

                if os.path.exists(method_file):
                    # 尝试加载已存在的结果
                    try:
                        print(f"加载已存在的 {method} 中心性结果...")
                        _, values, _ = load_centralities_from_excel(network_name, method, method_file)
                        centralities[method] = {node: values[i] for i, node in enumerate(nodes)}
                        continue  # 加载成功则处理下一个方法
                    except Exception as e:
                        print(f"加载 {method} 失败: {e}，将重新计算")

                # 不存在或加载失败，需要计算
                print(f"计算 {method} 中心性...")
                centralities[method] = centrality_functions[method](G)

                # 保存计算结果
                save_centralities_to_excel({method: centralities[method]}, network_name, method_file)
                print(f"已保存 {method} 中心性结果到 {method_file}")

            # 准备Kendall Tau计算数据 - 使用Excel中的排序数据
            X_data = {}
            tau_values = {}

            print(f"计算Kendall Tau系数进度:")
            for name in tqdm(methods, desc=f"{network_name} Kendall系数计算"):
                # 从Excel加载的数据已经是排序后的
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
                print(f"{method}: {tau:.5f}")

            #  计算网络拓扑属性
            avg_shortest_path = nx.average_shortest_path_length(G)
            avg_degree = 2 * G.number_of_edges() / G.number_of_nodes()
            clustering_coeff = nx.average_clustering(G)
            density = nx.density(G)

            # 打印属性
            print(f"平均最短路径长度 <d> = {avg_shortest_path:.4f}")
            print(f"平均度 k_mean = {avg_degree:.4f}")
            print(f"平均聚类系数 c = {clustering_coeff:.4f}")
            print(f"网络密度 density = {density:.4f}")

            tau_results, tau_avg_results = run_kendall_vs_beta_experiment(  #
                G, network_name, methods, network_dir, beta_th, gamma, sir_samples, tmax
            )

            # 输出当前网络的Kendall平均值
            print(f"\n{network_name} 各方法的Kendall系数（所有感染率下的平均值）：")
            for method, avg_tau in tau_avg_results.items():
                print(f"{method}: {avg_tau:.4f}")

            # 存储到总结果
            all_results[network_name]["tau_avg"] = tau_avg_results


            # Jaccard系数实验
            jaccard_results = run_jaccard_vs_topk_experiment(
                G, network_name, methods, network_dir,
                beta, gamma, sir_samples, tmax
            )

            # 不精确度分析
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
                p_range=np.linspace(0.01, 0.2, 20)
            )
        except Exception as e:
            print(f"处理网络 '{network_name}' 时出错: {str(e)}")

        continue