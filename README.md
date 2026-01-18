# 点云单木位置匹配算法

用于将算法自动提取的单木位置与人工RTK打点的单木定位进行匹配的Python实现。

## 项目简介

本项目实现了多种ICP（Iterative Closest Point）点云配准算法，用于林业测量中两种不同坐标系统下的单木位置数据匹配。

**应用场景：** 将激光雷达SLAM系统自动提取的树木位置与人工RTK高精度测量结果进行对应匹配。

## 算法版本

项目包含4个算法版本，按演进顺序：

| 文件                         | 算法         | 特点                                           |
| ---------------------------- | ------------ | ---------------------------------------------- |
| `ICP_v1_basic.py`          | 基础ICP      | 简单快速，适合初始位姿较好的情况               |
| `ICP_v2_centered.py`       | 中心化ICP    | 通过数据中心化处理大平移量                     |
| `ICP_v3_triangulation.py`  | 三角网RANSAC | 基于Delaunay三角网特征匹配                     |
| `ICP_v4_feature_ransac.py` | 特征RANSAC   | **推荐**，基于局部特征描述符，鲁棒性最强 |

## 快速开始

### 环境要求

```bash
pip install pandas numpy scipy scikit-learn matplotlib
```

### 使用方法

1. **数据准备**：准备两个CSV文件，必须包含 `ID`, `X`, `Y` 列（大小写不敏感）
2. **运行匹配算法**（推荐V4）：

```python
# 编辑 ICP_v4_feature_ransac.py 中的文件路径
file_arti_path = 'your_manual_data.csv'  # 人工RTK数据
file_auto_path = 'your_auto_data.csv'    # 算法提取数据

# 运行
python3 code/ICP_v4_feature_ransac.py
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

## 参数调优

在 `ICP_v4_feature_ransac.py` 中可调整的关键参数：

```python
K_NEIGHBORS = 3                     # 局部特征的邻居数量
FEATURE_MATCH_THRESHOLD = 0.15      # 特征匹配阈值
RANSAC_INLIER_THRESHOLD = 1.0       # RANSAC内点距离（米）
RANSAC_ITERATIONS = 10000           # RANSAC迭代次数
FINAL_MATCH_THRESHOLD = 1.0         # 最终匹配距离阈值（米）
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
│   ├── ICP_v4_feature_ransac.py  # V4: 特征RANSAC（推荐）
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

## 许可证

本项目用于学术研究和林业应用。
