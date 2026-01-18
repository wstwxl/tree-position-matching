import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors

def load_data_from_csv(filepath):
    """
    从指定的CSV文件路径加载点云数据。
    自动处理'X', 'Y', 'ID'列名的大小写。
    如果文件不存在或缺少列，则返回None。
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"错误：无法找到文件 '{filepath}'。请检查路径和文件名是否正确。")
        return None, None
        
    df.columns = df.columns.str.lower()
    required_cols = ['x', 'y', 'id']
    if not all(col in df.columns for col in required_cols):
        print(f"错误：文件 '{filepath}' 必须包含 'X', 'Y', 'ID' 列 (大小写不敏感)。")
        return None, None
        
    points = df[['x', 'y']].values
    ids = df['id'].values
    return points, ids

def procrustes_2d(source, target):
    """使用SVD计算两个对应点集之间的最佳2D旋转和平移。"""
    centroid_source = np.mean(source, axis=0)
    centroid_target = np.mean(target, axis=0)
    
    centered_source = source - centroid_source
    centered_target = target - centroid_target
    
    H = centered_source.T @ centered_target
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
        
    t = centroid_target - R @ centroid_source
    return R, t

def icp_2d_centered(source_points, target_points, max_iterations=100, tolerance=1e-6):
    """改进的2D ICP算法，先对数据进行中心化处理以应对大的平移。"""
    # 1. 中心化
    centroid_source = np.mean(source_points, axis=0)
    centroid_target = np.mean(target_points, axis=0)
    
    source_centered = source_points - centroid_source
    target_centered = target_points - centroid_target
    
    # 初始化
    current_source_centered = np.copy(source_centered)
    total_R = np.identity(2)
    prev_error = float('inf')
    
    # 在中心化的空间中进行ICP迭代
    for i in range(max_iterations):
        neighbors = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(target_centered)
        distances, indices = neighbors.kneighbors(current_source_centered)
        corresponding_target_centered = target_centered[indices.ravel()]
        
        R_iter, t_iter = procrustes_2d(current_source_centered, corresponding_target_centered)
        
        current_source_centered = (R_iter @ current_source_centered.T).T + t_iter
        total_R = R_iter @ total_R
        
        mean_error = np.mean(distances)
        if abs(prev_error - mean_error) < tolerance:
            print(f"算法在第 {i+1} 次迭代后收敛。")
            break
        prev_error = mean_error
    else:
        print(f"算法达到最大迭代次数 {max_iterations}。")


    print(f"ICP完成。最终中心化空间平均距离: {prev_error:.4f}")
    
    # 2. 重建完整变换
    R_final = total_R
    t_final = centroid_target - R_final @ centroid_source
    
    return R_final, t_final

def find_final_correspondences(points1, ids1, points2_aligned, ids2, distance_threshold):
    """在对齐后，根据距离阈值寻找最终的ID对应关系。"""
    neighbors = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(points1)
    distances, indices = neighbors.kneighbors(points2_aligned)
    
    id1_to_id2_map = {id1: 0 for id1 in ids1}
    
    possible_matches = []
    for i in range(len(ids2)):
        if distances[i][0] < distance_threshold:
            matched_id1 = ids1[indices[i][0]]
            dist = distances[i][0]
            possible_matches.append((dist, matched_id1, ids2[i]))
            
    possible_matches.sort()
    
    matched1 = set()
    matched2 = set()
    
    for dist, id1, id2 in possible_matches:
        if id1 not in matched1 and id2 not in matched2:
            id1_to_id2_map[id1] = id2
            matched1.add(id1)
            matched2.add(id2)

    correspondence_list = [{'ID_1': id1, 'Corresponding_ID_2': id2} for id1, id2 in sorted(id1_to_id2_map.items())]
    return pd.DataFrame(correspondence_list)

# --- 主程序 ---
def main():
    # ==================== 用户配置区域 ====================
    # 1. 请在这里输入您的两个CSV文件的准确路径
    file1_path = '/home/amor/PCL_program/20250612匹配/code/data/G7art.csv'
    file2_path = '/home/amor/PCL_program/20250612匹配/code/data/genheG7.csv'
    
    # 2. 距离阈值：对齐后，两点距离小于此值才被认为是匹配对
    # 单位与您表1的坐标单位一致 (例如，如果坐标是米，5.0代表5米)
    DISTANCE_THRESHOLD = 5.0 
    # ======================================================

    # --- 数据加载 ---
    print("步骤 1/4: 加载数据...")
    points1, ids1 = load_data_from_csv(file1_path)
    points2, ids2 = load_data_from_csv(file2_path)
    
    # 如果任何一个文件加载失败，则终止程序
    if points1 is None or points2 is None:
        print("\n程序因文件加载失败而终止。")
        return
        
    print(f"  - 从 '{file1_path}' 加载了 {len(points1)} 个点。")
    print(f"  - 从 '{file2_path}' 加载了 {len(points2)} 个点。")

    # --- 算法执行 ---
    print("\n步骤 2/4: 开始执行中心化ICP算法...")
    R, t = icp_2d_centered(points2, points1)

    # --- 结果生成与输出 ---
    print("\n步骤 3/4: 生成结果...")
    
    # 1. 生成4x4位姿矩阵
    transformation_matrix_4x4 = np.identity(4)
    transformation_matrix_4x4[0, 0] = R[0, 0]
    transformation_matrix_4x4[0, 1] = R[0, 1]
    transformation_matrix_4x4[1, 0] = R[1, 0]
    transformation_matrix_4x4[1, 1] = R[1, 1]
    transformation_matrix_4x4[0, 3] = t[0]
    transformation_matrix_4x4[1, 3] = t[1]
    
    # 2. 计算变换后的表2点云
    points2_aligned = (R @ points2.T).T + t
    output_path_transformed = '/home/amor/PCL_program/20250612匹配/code/data/table2_1.csv'
    df_transformed = pd.DataFrame({
        'ID': ids2,
        'new_x': points2_aligned[:, 0],
        'new_y': points2_aligned[:, 1]
    })
    
    # 3. 寻找ID对应关系
    df_correspondences = find_final_correspondences(points1, ids1, points2_aligned, ids2, DISTANCE_THRESHOLD)
    output_path_correspondences = '/home/amor/PCL_program/20250612匹配/code/data/id_correspondences.csv'

    # --- 结果保存与打印 ---
    print("\n步骤 4/4: 保存并显示输出...")
    print("--------------------------------------------------")
    
    print("\n(1) 位姿变换矩阵 (4x4):")
    print("    这个矩阵可以将表2的三维齐次坐标 (x, y, z, 1) 变换到表1的坐标系下。")
    np.set_printoptions(suppress=True, precision=6)
    print(transformation_matrix_4x4)
    
    df_transformed.to_csv(output_path_transformed, index=False)
    print(f"\n(2) 变换后的表2点云已保存至: '{output_path_transformed}'")

    df_correspondences.to_csv(output_path_correspondences, index=False)
    print(f"\n(3) ID对应结果已保存至: '{output_path_correspondences}'")
    print("\n对应关系预览:")
    print(df_correspondences.to_string())
    print("--------------------------------------------------")

if __name__ == '__main__':
    main()
