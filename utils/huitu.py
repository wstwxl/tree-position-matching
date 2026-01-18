#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
科研绘图工具：可视化单木位置匹配结果

用途：
    绘制人工RTK测量数据与算法自动提取数据的位置对比图，
    并通过虚线连接展示匹配关系。

使用方法：
    python3 huitu.py

功能：
    1. 人工RTK数据：实线圆 + TreeID
    2. 算法数据：虚线圆 + TreeID  
    3. 匹配关系：虚线连接
    4. 可选：按胸径（DBH）大小绘制圆形

作者：PCL Program Team
日期：2026-01-18
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import os

# ==================== 配置区域 ====================
# 输入文件路径（请根据实际情况修改）
MANUAL_DATA_PATH = '/home/amor/PCL_program/2506匹配胸径实验/code/data/output/arti_transformed.csv'        # 人工RTK数据(转换后)
AUTO_DATA_PATH = '/home/amor/PCL_program/2506匹配胸径实验/code/data/input/genheG7.csv'        # 算法自动数据
REPORT_PATH = '/home/amor/PCL_program/2506匹配胸径实验/code/data/output/comparison_report.csv'  # 匹配关系报告

# 输出图片路径
OUTPUT_PATH = 'matching_visualization.png'

# 绘图参数
USE_DBH_SIZE = False    # 是否按胸径大小绘制圆形（默认关闭）
BASE_CIRCLE_SIZE = 0.5  # 基础圆形半径（米）
DBH_SCALE_FACTOR = 0.05 # 胸径缩放因子（米/厘米）

# 图形样式
MANUAL_COLOR = 'blue'   # 人工数据颜色
AUTO_COLOR = 'red'      # 算法数据颜色
MATCH_LINE_COLOR = 'gray'  # 匹配线颜色
MATCH_LINE_STYLE = '--'    # 匹配线样式
MATCH_LINE_WIDTH = 0.8     # 匹配线宽度

FIGURE_SIZE = (14, 10)     # 图形大小
DPI = 300                  # 输出图片分辨率
# ==================================================


def load_csv_data(filepath):
    """
    加载CSV数据，提取ID、X、Y列
    
    Args:
        filepath: CSV文件路径
        
    Returns:
        DataFrame: 包含id, x, y列的数据框
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"错误：找不到文件 '{filepath}'")
        return None
    
    # 统一列名为小写
    df.columns = df.columns.str.lower()
    
    # 检查必需列
    required_cols = ['id', 'x', 'y']
    if not all(col in df.columns for col in required_cols):
        print(f"错误：文件 '{filepath}' 必须包含 'ID', 'X', 'Y' 列")
        return None
    
    return df


def get_dbh_column(df):
    """
    从DataFrame中查找DBH列（考虑不同的命名和大小写）
    
    Args:
        df: DataFrame
        
    Returns:
        str: DBH列名，如果找不到返回None
    """
    # 可能的DBH列名
    possible_names = ['dbh', 'dbh_cm', 'diameter']
    
    for col_name in df.columns:
        if col_name.lower() in possible_names:
            return col_name
    
    return None


def calculate_circle_sizes(df_manual, df_auto, use_dbh=False):
    """
    计算每个点的圆形大小
    
    Args:
        df_manual: 人工数据DataFrame
        df_auto: 算法数据DataFrame
        use_dbh: 是否使用DBH大小
        
    Returns:
        tuple: (manual_sizes, auto_sizes) - 两个字典，key为ID，value为半径
    """
    if not use_dbh:
        # 使用固定大小
        manual_sizes = {row['id']: BASE_CIRCLE_SIZE for _, row in df_manual.iterrows()}
        auto_sizes = {row['id']: BASE_CIRCLE_SIZE for _, row in df_auto.iterrows()}
        return manual_sizes, auto_sizes
    
    # 查找DBH列
    manual_dbh_col = get_dbh_column(df_manual)
    auto_dbh_col = get_dbh_column(df_auto)
    
    if manual_dbh_col is None or auto_dbh_col is None:
        print("警告：未找到DBH列，使用固定大小绘制")
        manual_sizes = {row['id']: BASE_CIRCLE_SIZE for _, row in df_manual.iterrows()}
        auto_sizes = {row['id']: BASE_CIRCLE_SIZE for _, row in df_auto.iterrows()}
        return manual_sizes, auto_sizes
    
    # 计算两个数据集DBH中位数的平均值作为基准
    manual_median = df_manual[manual_dbh_col].median()
    auto_median = df_auto[auto_dbh_col].median()
    base_dbh = (manual_median + auto_median) / 2.0
    
    print(f"人工数据DBH中位数: {manual_median:.2f} cm")
    print(f"算法数据DBH中位数: {auto_median:.2f} cm")
    print(f"基准DBH（平均值）: {base_dbh:.2f} cm")
    
    # 按比例计算每个点的圆形大小
    manual_sizes = {}
    for _, row in df_manual.iterrows():
        dbh = row[manual_dbh_col]
        # 半径 = 基础半径 * (DBH / 基准DBH)
        radius = BASE_CIRCLE_SIZE * (dbh / base_dbh)
        manual_sizes[row['id']] = radius
    
    auto_sizes = {}
    for _, row in df_auto.iterrows():
        dbh = row[auto_dbh_col]
        radius = BASE_CIRCLE_SIZE * (dbh / base_dbh)
        auto_sizes[row['id']] = radius
    
    return manual_sizes, auto_sizes


def load_correspondence_data(filepath):
    """
    加载匹配关系数据
    
    Args:
        filepath: 匹配报告CSV文件路径
        
    Returns:
        DataFrame: 匹配关系数据
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"错误：找不到匹配报告文件 '{filepath}'")
        return None
    
    # 统一列名为小写
    df.columns = df.columns.str.lower()
    
    # 查找对应关系列（适配不同命名）
    possible_manual_cols = ['id_1', 'arti_id', 'manual_id']
    possible_auto_cols = ['corresponding_id_2', 'auto_id', 'id_2']
    
    manual_col = None
    auto_col = None
    
    for col in df.columns:
        if manual_col is None and col in possible_manual_cols:
            manual_col = col
        if auto_col is None and col in possible_auto_cols:
            auto_col = col
    
    if manual_col is None or auto_col is None:
        print("错误：匹配报告文件格式不正确")
        return None
    
    # 重命名为统一格式
    df = df.rename(columns={manual_col: 'manual_id', auto_col: 'auto_id'})
    
    # 过滤掉无匹配的记录（ID为0）
    df = df[(df['manual_id'] != 0) & (df['auto_id'] != 0)]
    
    return df


def plot_matching_result(df_manual, df_auto, df_correspondence, 
                         manual_sizes, auto_sizes, output_path):
    """
    绘制匹配结果图
    
    Args:
        df_manual: 人工数据
        df_auto: 算法数据
        df_correspondence: 匹配关系
        manual_sizes: 人工数据圆形大小字典
        auto_sizes: 算法数据圆形大小字典
        output_path: 输出图片路径
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    
    # 1. 绘制人工RTK数据（实线圆）
    for _, row in df_manual.iterrows():
        tree_id = int(row['id'])
        x, y = row['x'], row['y']
        radius = manual_sizes[tree_id]
        
        # 绘制圆形
        circle = Circle((x, y), radius, 
                       color=MANUAL_COLOR, 
                       fill=False, 
                       linestyle='-', 
                       linewidth=1.5,
                       label='Manual RTK' if _ == 0 else '')
        ax.add_patch(circle)
        
        # 添加ID标签
        ax.text(x, y, str(tree_id), 
               ha='center', va='center', 
               fontsize=8, color=MANUAL_COLOR, 
               fontweight='bold')
    
    # 2. 绘制算法自动数据（虚线圆）
    for _, row in df_auto.iterrows():
        tree_id = int(row['id'])
        x, y = row['x'], row['y']
        radius = auto_sizes[tree_id]
        
        # 绘制圆形
        circle = Circle((x, y), radius, 
                       color=AUTO_COLOR, 
                       fill=False, 
                       linestyle='--', 
                       linewidth=1.5,
                       label='Auto Algorithm' if _ == 0 else '')
        ax.add_patch(circle)
        
        # 添加ID标签
        ax.text(x, y, str(tree_id), 
               ha='center', va='center', 
               fontsize=8, color=AUTO_COLOR, 
               fontweight='bold')
    
    # 3. 绘制匹配关系连线
    if df_correspondence is not None:
        # 创建ID到坐标的映射
        manual_coords = {int(row['id']): (row['x'], row['y']) 
                        for _, row in df_manual.iterrows()}
        auto_coords = {int(row['id']): (row['x'], row['y']) 
                      for _, row in df_auto.iterrows()}
        
        for _, row in df_correspondence.iterrows():
            manual_id = int(row['manual_id'])
            auto_id = int(row['auto_id'])
            
            if manual_id in manual_coords and auto_id in auto_coords:
                x1, y1 = manual_coords[manual_id]
                x2, y2 = auto_coords[auto_id]
                
                # 绘制连线
                ax.plot([x1, x2], [y1, y2], 
                       color=MATCH_LINE_COLOR, 
                       linestyle=MATCH_LINE_STYLE, 
                       linewidth=MATCH_LINE_WIDTH,
                       alpha=0.6,
                       label='Matching' if _ == 0 else '')
    
    # 4. 设置图形属性
    ax.set_xlabel('X Coordinate (m)', fontsize=12)
    ax.set_ylabel('Y Coordinate (m)', fontsize=12)
    ax.set_title('Tree Position Matching Visualization', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle=':', linewidth=0.5)
    ax.set_aspect('equal', adjustable='datalim')
    
    # 添加图例
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), 
             loc='best', fontsize=10)
    
    # 统计信息
    total_manual = len(df_manual)
    total_auto = len(df_auto)
    matched = len(df_correspondence) if df_correspondence is not None else 0
    
    stats_text = f'Manual RTK: {total_manual} trees | Auto Algorithm: {total_auto} trees | Matched: {matched} pairs'
    ax.text(0.5, -0.08, stats_text, 
           transform=ax.transAxes, 
           ha='center', fontsize=10, 
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight')
    print(f"\n图片已保存至: {output_path}")
    
    # 显示图片
    plt.show()


def main():
    """主程序"""
    print("=" * 60)
    print("单木位置匹配结果可视化工具")
    print("=" * 60)
    
    # 1. 加载数据
    print("\n步骤 1/4: 加载数据...")
    
    df_manual = load_csv_data(MANUAL_DATA_PATH)
    df_auto = load_csv_data(AUTO_DATA_PATH)
    
    if df_manual is None or df_auto is None:
        print("错误：数据加载失败，程序终止")
        return
    
    print(f"  - 人工RTK数据: {len(df_manual)} 棵树")
    print(f"  - 算法自动数据: {len(df_auto)} 棵树")
    
    # 2. 加载匹配关系
    print("\n步骤 2/4: 加载匹配关系...")
    df_correspondence = load_correspondence_data(REPORT_PATH)
    
    if df_correspondence is None:
        print("  警告：未找到匹配关系文件，将只绘制点位")
    else:
        print(f"  - 成功匹配: {len(df_correspondence)} 对")
    
    # 3. 计算圆形大小
    print("\n步骤 3/4: 计算圆形大小...")
    if USE_DBH_SIZE:
        print("  - 模式：按胸径（DBH）大小绘制圆形")
    else:
        print("  - 模式：使用固定大小圆形")
    
    manual_sizes, auto_sizes = calculate_circle_sizes(
        df_manual, df_auto, use_dbh=USE_DBH_SIZE
    )
    
    # 4. 绘制图形
    print("\n步骤 4/4: 绘制图形...")
    plot_matching_result(df_manual, df_auto, df_correspondence,
                        manual_sizes, auto_sizes, OUTPUT_PATH)
    
    print("\n" + "=" * 60)
    print("绘图完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
