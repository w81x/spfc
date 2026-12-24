import os
from utils import load_centralities_from_excel, calculate_ranking_monotonicity


def calculate_monotonicity(network_name, methods, network_dir):
    """计算并返回排名单调性结果"""
    monotonicity_results = {}
    for method in methods:
        # 从Excel加载数据
        _, values, _ = load_centralities_from_excel(network_name, method,
                                                    os.path.join(network_dir, f"{method}.xlsx"))

        # 创建排序后的字典（仅用于单调性计算）
        sorted_centrality_dict = {f"node_{i}": val for i, val in enumerate(values)}
        M = calculate_ranking_monotonicity(sorted_centrality_dict)
        monotonicity_results[method] = M

    # 打印单调性结果
    print(f"\n排名单调性结果 (M(R)) for {network_name}:")
    for method, M in monotonicity_results.items():
        print(f"  {method}: {M:.6f}")

    return monotonicity_results