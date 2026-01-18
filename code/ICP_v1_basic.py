import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors

def load_data_from_csv(filepath):
    """
    从CSV文件加载点云数据。
    自动处理'X', 'Y', 'ID'列名的大小写。
    """
    df = pd.read_csv(filepath)
    # 将列名统一转为小写以便匹配
    df.columns = df.columns.str.lower()
    
    # 检查必需的列是否存在
    required_cols = ['x', 'y', 'id']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"文件 {filepath} 必须包含 'X', 'Y', 'ID' 列 (大小写不敏感)。")
        
    points = df[['x', 'y']].values
    ids = df['id'].values
    return points, ids

def icp_2d(source_points, target_points, max_iterations=100, tolerance=1e-6):
    """
    实现2D ICP算法。
    
    Args:
        source_points (np.array): 源点云 (Mx2)，即需要被变换的点云。
        target_points (np.array): 目标点云 (Nx2)。
        max_iterations (int): 最大迭代次数。
        tolerance (float): 收敛阈值。
        
    Returns:
        R (np.array): 最终的2x2旋转矩阵。
        t (np.array): 最终的2x1平移向量。
        transformed_points (np.array): 变换后的源点云。
    """
    # 初始化
    transformed_source = np.copy(source_points)
    prev_error = 0

    for i in range(max_iterations):
        # 1. 寻找最近邻
        neighbors = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(target_points)
        distances, indices = neighbors.kneighbors(transformed_source)
        
        # 得到对应的目标点云子集
        corresponding_target = target_points[indices.ravel()]

        # 2. 计算最佳变换 (Procrustes Analysis)
        # a. 计算质心
        centroid_source = np.mean(transformed_source, axis=0)
        centroid_target = np.mean(corresponding_target, axis=0)

        # b. 去中心化
        centered_source = transformed_source - centroid_source
        centered_target = corresponding_target - centroid_target

        # c. 计算协方差矩阵 H
        H = centered_source.T @ centered_target

        # d. SVD分解
        U, S, Vt = np.linalg.svd(H)

        # e. 计算旋转矩阵 R
        R = Vt.T @ U.T
        
        # 处理可能的反射情况 (特殊情况，保证是旋转矩阵)
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        # f. 计算平移向量 t
        t = centroid_target - R @ centroid_source

        # 3. 应用变换到原始源点云
        transformed_source = (R @ source_points.T).T + t
        
        # 4. 检查收敛
        mean_error = np.mean(distances)
        if abs(prev_error - mean_error) < tolerance:
            print(f"算法在第 {i+1} 次迭代后收敛。")
            break
        prev_error = mean_error
        
    print(f"ICP完成。最终平均对应点距离: {prev_error:.4f}")
    return R, t, transformed_source

def find_final_correspondences(points1, ids1, points2_aligned, ids2, distance_threshold):
    """
    在对齐后，根据距离阈值寻找最终的ID对应关系。
    
    Args:
        points1 (np.array): 表1的点 (目标点云)。
        ids1 (np.array): 表1的ID。
        points2_aligned (np.array): 对齐后的表2的点。
        ids2 (np.array): 表2的ID。
        distance_threshold (float): 判断是否为匹配对的最大距离。
        
    Returns:
        pd.DataFrame: 包含ID对应关系的DataFrame。
    """
    neighbors = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(points1)
    distances, indices = neighbors.kneighbors(points2_aligned)
    
    # 初始化表1 ID到表2 ID的映射，默认为0 (无匹配)
    id1_to_id2_map = {id1: 0 for id1 in ids1}
    
    # 遍历表2的每个点，如果找到足够近的匹配，则更新映射
    for i in range(len(ids2)):
        if distances[i][0] < distance_threshold:
            matched_id1 = ids1[indices[i][0]]
            
            # 如果表1的这个点还没被匹配，或者当前这个点更近，则匹配
            # 这里简化处理：我们允许一个表1的点被多个表2的点匹配，只记录最后一个
            # 一个更严格的逻辑可以检查是否已经匹配，并选择距离更近的。
            # 为了简单起见，我们直接赋值。
            id1_to_id2_map[matched_id1] = ids2[i]

    # 转换为DataFrame格式
    correspondence_list = []
    for id1, id2 in id1_to_id2_map.items():
        correspondence_list.append({'ID_1': id1, 'Corresponding_ID_2': id2})
        
    return pd.DataFrame(correspondence_list)

# --- 主程序 ---
def main():
    # 1. 输入文件路径和参数
    # 请在这里修改为您的文件路径
    file1_path = '/home/amor/PCL_program/20250612匹配/code/data/G7art.csv'
    file2_path = '/home/amor/PCL_program/20250612匹配/code/data/genheG7.csv'
    
    # 这是一个关键参数，您需要根据数据的噪声水平来调整。
    # 它代表了在对齐后，我们认为两个点是同一个点的最大距离。
    # 单位与您CSV文件中的坐标单位一致。
    DISTANCE_THRESHOLD = 5.0 

    # --- 创建示例数据（如果文件不存在）---
    try:
        pd.read_csv(file1_path)
        pd.read_csv(file2_path)
    except FileNotFoundError:
        print("未找到CSV文件，正在创建示例数据...")
        # 表1数据
        data1 = {
            'ID': [101, 102, 103, 104, 105],
            'X': [10.0, 20.0, 20.0, 10.0, 15.0],
            'Y': [10.0, 10.0, 20.0, 20.0, 15.0],
            'Z': [1, 1, 1, 1, 1],
            'OtherData': ['a', 'b', 'c', 'd', 'e']
        }
        pd.DataFrame(data1).to_csv(file1_path, index=False)
        
        # 表2数据，基于表1旋转和平移，并加入噪声和增删点
        angle = np.deg2rad(30)
        R_true = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        t_true = np.array([50, 25])
        
        points_to_transform = np.array([[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [30.0, 30.0]]) # ID 101, 102, 104和一个新点
        transformed = (R_true @ points_to_transform.T).T + t_true + np.random.randn(4, 2) * 0.5 # 加噪声
        
        data2 = {
            'ID': [201, 202, 204, 206], # ID对应101, 102, 104, 和新点206
            'X': transformed[:, 0],
            'Y': transformed[:, 1],
            'SomeValue': [1.1, 2.2, 4.4, 6.6]
        }
        pd.DataFrame(data2).to_csv(file2_path, index=False)

    # 2. 加载数据
    print("加载数据...")
    points1, ids1 = load_data_from_csv(file1_path)
    points2, ids2 = load_data_from_csv(file2_path)
    print(f"从 {file1_path} 加载了 {len(points1)} 个点。")
    print(f"从 {file2_path} 加载了 {len(points2)} 个点。")

    # 3. 执行ICP算法
    print("\n开始执行ICP算法...")
    R, t, points2_aligned = icp_2d(points2, points1)

    # 4. 输出位姿矩阵
    # 创建3x3齐次变换矩阵 T = [[R, t], [0, 1]]
    transformation_matrix = np.identity(3)
    transformation_matrix[:2, :2] = R
    transformation_matrix[:2, 2] = t
    
    print("\n--- 输出结果 ---")
    print("1. 位姿变换矩阵 (表2到表1):")
    print("这个3x3矩阵可以将表2的齐次坐标（x, y, 1）变换到表1的坐标系下。")
    print(transformation_matrix)

    # 5. 输出变换后的表2点云
    output_path_transformed = '/home/amor/PCL_program/20250612匹配/code/data/table2_1.csv'
    df_transformed = pd.DataFrame({
        'ID': ids2,
        'new_x': points2_aligned[:, 0],
        'new_y': points2_aligned[:, 1]
    })
    df_transformed.to_csv(output_path_transformed, index=False)
    print(f"\n2. 变换后的表2点云已保存至: {output_path_transformed}")

    # 6. 输出ID对应结果
    print(f"\n3. 寻找ID对应关系 (距离阈值 = {DISTANCE_THRESHOLD})...")
    df_correspondences = find_final_correspondences(points1, ids1, points2_aligned, ids2, DISTANCE_THRESHOLD)
    output_path_correspondences = '/home/amor/PCL_program/20250612匹配/code/data/id_correspondences.csv'
    df_correspondences.to_csv(output_path_correspondences, index=False)
    print(f"   ID对应结果已保存至: {output_path_correspondences}")
    print("\n对应关系预览:")
    print(df_correspondences)

if __name__ == '__main__':
    main()
