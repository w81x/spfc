# SPFC: 复杂网络关键节点识别方法

本仓库提供论文所提方法 **SPFC**的实现与实验代码，包含 Kendall τ、排名单调性、Jaccard 相似度、不精确度分析、SIR 传播对比、γ 敏感性分析以及运行时间/内存开销测量。

> Reference implementation and experiment scripts of the **SPFC** method for influential node identification in complex networks.

## 1. 目录结构

```
.
├── extended_centralities/
│   ├── __init__.py
│   └── calculate_SPFC.py        # 本文方法 SPFC（含 SBFC、PDC 等子算法）
├── base_centralities.py         # 经典中心性方法（BC / CC / k-shell）
├── sir_simulation.py            # SIR 传播模型与真实影响力 F
├── entropy_calculator.py        # 信息熵工具
├── utils.py                     # 网络读取、Kendall τ、单调性、CCDF、结果读写
├── experiments/
│   ├── monotonicity.py          # 排名单调性 M(R)
│   ├── kendall_vs_beta.py       # τ 随感染率 β 的变化
│   ├── Jaccard.py               # Top-k 节点集合的 Jaccard 相似度
│   ├── imprecision_analysis.py  # 不精确度分析 ε(p)
│   ├── ccdf.py                  # 中心性分布 CCDF
│   └── sir_comparison.py        # SIR 传播曲线对比
├── main.py                      # 主实验入口
├── centrality_comparison.py     # 主实验 + 运行时间/峰值内存测量
├── gamma_analysis.py            # γ 敏感性分析
└── networks/                    # 网络数据集（见第 3 节）
```

## 2. 环境

测试环境：Python 3.13（Windows 11）。

```bash
pip install -r requirements.txt
```

依赖：networkx 3.5、numpy 2.4.4、pandas 2.2.3、matplotlib 3.10.0、scipy 1.17.1、tqdm 4.67.1、openpyxl 3.1.5、psutil 5.9.0、EoN 1.2。

绘图使用 `SimHei` / `Microsoft YaHei` 显示中文标注，非 Windows 环境请改为本机已安装的中文字体。

## 3. 数据

9 个公开网络数据集均来自 **Network Repository**（<https://networkrepository.com>），已置于 `networks/`。

> **Data originated from the Network Repository (https://networkrepository.com).**

| 文件 | 网络 |
|---|---|
| `jazz_new.gml` | Jazz 音乐家合作网 |
| `NS_sub_new.gml` | 网络科学科学家合作网 |
| `email_new.gml` | 某大学邮件交流网 |
| `yeast_sub_new.gml` | 酵母蛋白互作网 |
| `facebook_combined_new.gml` | Facebook 社交圈 |
| `bio-dmela.mtx` | 果蝇蛋白互作网 |
| `bio-grid-human.txt` | 人类蛋白互作网 |
| `ca-AstroPh.mtx` | AstroPh 合著网 |
| `CA-CondMat.txt` | CondMat 合著网 |

替换数据集时同步修改三个脚本中的 `networks` 字典（GML 用 `nx.read_gml`，边列表用 `read_txt`，Matrix Market 用 `load_matrix_market`）。

## 4. 运行

```bash
python main.py                    # 中心性 + τ + 单调性 + τ-β + Jaccard + 不精确度
python centrality_comparison.py   # 同上，并测量运行时间与峰值内存
python gamma_analysis.py          # γ 敏感性分析
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `tmax` | 20 | SIR 时间步 |
| `sir_samples` / `tau_samples` | 1000 | 每个节点的 SIR 重复次数 |
| `beta` | `1.1 * beta_th` | 感染率，`beta_th = ⟨k⟩ / (⟨k²⟩ − ⟨k⟩)` |
| `gamma` | 1 | 恢复率 |

结果输出到 `centrality_data/`、`experiment_results/`、`picture1/`、`gamma_data/`（脚本自动创建）。SIR 重复 1000 次，较大网络耗时较长。

## 5. 对比方法

默认注册的方法为 DC、BC、CC、k-shell、SPFC。

论文中的对比方法 **ILC、NHGS、DKBC、SIGM、DEGC** 未随仓库发布，算法定义与参数请以论文参考文献为准。复现这些方法时，或者想换成**其他任意中心性方法**，可直接调用 `networkx` 或按文献自行实现）做对比时，在 `main.py`、`centrality_comparison.py`、`gamma_analysis.py` 的 `centrality_functions` 中按同样格式注册即可：

```python
centrality_functions = {
    "BC": calculate_bc,
    "k-shell": calculate_k_shell,
    "CC": calculate_cc,
    "DC": _compute_dc,
    # "ILC": calculate_ILC,   # 按文献实现后注册
    # "PR":  nx.pagerank,     # 也可换成任意其他中心性方法
    "SPFC": calculate_SPFC,
}
```

注册后中心性计算、结果保存及后续所有对比实验会自动适配。
