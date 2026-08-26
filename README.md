# 点云单木位置匹配算法

用于将算法自动提取的单木位置与人工RTK打点的单木定位进行匹配的Python实现。

## 项目简介

本项目实现了多种ICP（Iterative Closest Point）点云配准算法，用于林业测量中两种不同坐标系统下的单木位置数据匹配。

**应用场景：** 将激光雷达SLAM系统自动提取的树木位置与人工RTK高精度测量结果进行对应匹配。

## 算法版本

项目包含7个算法版本，按演进顺序：

| 文件                         | 算法                      | 特点                                                   |
| ---------------------------- | ------------------------- | ------------------------------------------------------ |
| `ICP_v1_basic.py`            | 基础ICP                   | 简单快速，适合初始位姿较好的情况                       |
| `ICP_v2_centered.py`         | 中心化ICP                 | 通过数据中心化处理大平移量                             |
| `ICP_v3_triangulation.py`    | 三角网RANSAC              | 基于Delaunay三角网特征匹配                             |
| `ICP_v3_1_with_report.py`    | 三角网RANSAC + 报告       | 增加数据清洗、属性合并和匹配分类输出                   |
| `ICP_v3_2_optimized.py`      | 三角网RANSAC + 二次优化   | 在V3.1基础上用匹配点对重新估计刚体变换                 |
| `ICP_v4_feature_ransac.py`   | 点级特征RANSAC            | **推荐**，基于K近邻距离特征，适合噪声和部分重叠       |
| `ICP_v5.py`                  | 点对距离RANSAC + 部分匹配 | 全局一一分配、互为最近邻锁定和交替重估，适合漏检场景 |

## 快速开始

### 环境要求

```bash
pip install pandas numpy scipy scikit-learn matplotlib
```

### 使用方法

1. **数据准备**：准备两个CSV文件，必须包含 `ID`, `X`, `Y` 列（大小写不敏感）
2. **运行匹配算法**（默认推荐V4；点数不一致或存在漏检时可试V5）：

```python
# 编辑 ICP_v4_feature_ransac.py 中的文件路径
file_arti_path = 'your_manual_data.csv'  # 人工RTK数据
file_auto_path = 'your_auto_data.csv'    # 算法提取数据

# 运行
python3 code/ICP_v4_feature_ransac.py
```

V5 的运行方式相同：编辑 `code/ICP_v5.py` 中的 `file_arti_path` 和
`file_auto_path` 后执行：

```bash
python3 code/ICP_v5.py
```

3. **可视化匹配结果**：

```bash
python3 utils/huitu.py
```

## 算法原理

**V4算法（推荐）** 采用基于局部特征描述符的鲁棒匹配策略：

- 计算每个点的K近邻距离分布作为特征
- 使用RANSAC框架进行鲁棒的特征匹配
- 两阶段优化：粗配准 + 精配准

**优势：**

- ✅ 无需初始位姿估计
- ✅ 鲁棒性强，可处理噪声和部分重叠
- ✅ 在样地G7测试中达到94.6%匹配率（35/37）

**V5算法**不再依赖Delaunay三角网，而是先用两点间距离生成二维刚体变换假设，再通过以下步骤筛选和精化：

- 优先锁定互为最近邻的匹配，减少相邻树木抢占同一目标；
- 对剩余点执行带“不匹配”选项的全局一一分配；
- 以匹配覆盖率、截尾RMSE和漏检惩罚评价RANSAC假设；
- 使用匹配点对交替执行一一匹配和Procrustes变换重估。

V5 允许源点和目标点数量不同，并显式保留未匹配点；代价是点对枚举和距离矩阵计算开销较大，`RANSAC_ITERATIONS`、`MATCH_TOLERANCE` 等参数需要结合数据规模调节。当前主程序使用绝对输入路径，迁移到其他机器前应先修改路径。

## V3、V3.1 与 V3.2 的区别

三者仍属于同一条“三角网特征 + RANSAC”路线，主要差异如下：

| 能力 | V3 | V3.1 | V3.2 |
| ---- | -- | ---- | ---- |
| Delaunay三角网特征匹配 | 有 | 有 | 有 |
| 无效坐标清理并保留原始DataFrame | 无 | 有 | 有 |
| 详细属性对比报告 | 无，仅输出ID对应表 | 有 | 有 |
| 匹配结果分类排序（匹配/仅人工/仅自动） | 无 | 有 | 有 |
| RANSAC后使用匹配点对二次估计变换 | 无 | 无 | 有 |
| 空匹配和匹配不足时的保护 | 较少 | 基本有 | 有，并在不足时回退到RANSAC结果 |

因此，V3.1 相比 V3 的核心增加是“数据处理 + 报告输出”；V3.2 再增加“用最终匹配对进行Procrustes精配准”，是三角网路线中功能最完整的版本。二者都没有改变V3的三角形边长特征和RANSAC初始配准思想。

## 输入输出

### 输入数据格式

CSV文件，必需列：

- `ID`：单木编号
- `X`：X坐标（米）
- `Y`：Y坐标（米）
- 可选：`DBH`/`dbh_cm`（胸径）、`H`（树高）等

### 输出结果

- `arti_transformed.csv`：变换后的坐标
- `comparison_report.csv`：详细对比报告（包含ID对应关系）
- 变换矩阵（控制台输出）

V3、V3.1、V3.2 通常将自动点变换到人工坐标系；V5 则将人工点变换到自动坐标系。V5 额外会在 `arti_transformed.csv` 中写入 `matched_auto_id`、`match_xy_error`、`nearest_auto_id` 和 `nearest_auto_error`，用于区分严格一一匹配结果与最近邻诊断结果。

## 参数调优

在 `ICP_v4_feature_ransac.py` 中可调整的关键参数：

```python
K_NEIGHBORS = 3                     # 局部特征的邻居数量
FEATURE_MATCH_THRESHOLD = 0.15      # 特征匹配阈值
RANSAC_INLIER_THRESHOLD = 1.0       # RANSAC内点距离（米）
RANSAC_ITERATIONS = 10000           # RANSAC迭代次数
FINAL_MATCH_THRESHOLD = 1.0         # 最终匹配距离阈值（米）
```

V5 的主要参数位于 `ICP_v5.py` 的 `main()`：

```python
MATCH_TOLERANCE = 0.5              # 最终XY匹配容差
PAIR_DISTANCE_TOLERANCE = 0.8      # 点对长度容差
MIN_MATCH_FRACTION = 0.8           # RANSAC最低覆盖比例
TRIM_FRACTION = 0.8                # 截尾RMSE使用的匹配比例
RANSAC_ITERATIONS = 100000         # 点对变换假设上限
MIN_INLIERS = 8                    # 最少有效匹配点数
MUTUAL_NEAREST_LOCK = True         # 是否优先锁定互为最近邻
```

## 可视化工具

使用 `utils/huitu.py` 可视化匹配结果：

- 人工RTK数据显示为实线圆
- 算法自动数据显示为虚线圆
- 虚线连接展示匹配关系
- 支持按胸径大小缩放圆形（可选）

详见工具内部说明。

## 项目结构

```
.
├── code/                          # 算法代码
│   ├── ICP_v1_basic.py           # V1: 基础ICP
│   ├── ICP_v2_centered.py        # V2: 中心化ICP
│   ├── ICP_v3_triangulation.py   # V3: 三角网RANSAC
│   ├── ICP_v3_1_with_report.py    # V3.1: 三角网 + 详细报告
│   ├── ICP_v3_2_optimized.py      # V3.2: 三角网 + 二次优化 + 报告
│   ├── ICP_v4_feature_ransac.py  # V4: 特征RANSAC（推荐）
│   ├── ICP_v5.py                  # V5: 点对距离RANSAC + 部分匹配
│   └── data/input                     # 测试数据
│       ├── G7art.csv            # 样地G7人工数据
│       └── genheG7.csv          # 样地G7算法数据
├── utils/                        # 工具集
│   └── huitu.py                 # 可视化绘图工具
└── README.md                     # 本文件
```

## 开发历史

- 2025年6月：初版基础ICP算法
- 2025年11月：V4算法完善，达到最佳效果
- 2026年1月：项目整理与文档完善
- 2026年8月：加入V5部分匹配算法，并补充V3.1/V3.2版本说明

## 许可证

本项目用于学术研究和林业应用。
