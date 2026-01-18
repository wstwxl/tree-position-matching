import pandas as pd
import numpy as np
from scipy.spatial import Delaunay
from sklearn.neighbors import NearestNeighbors
import time

def load_data_from_csv(filepath):
    """从CSV文件加载点云数据。"""
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"错误：无法找到文件 '{filepath}'。")
        return None, None
    df.columns = df.columns.str.lower()
    required_cols = ['x', 'y', 'id']
    if not all(col in df.columns for col in required_cols):
        print(f"错误：文件 '{filepath}' 必须包含 'X', 'Y', 'ID' 列。")
        return None, None
    return df[['x', 'y']].values, df['id'].values

def get_triangle_features(points, delaunay):
    """为每个三角形计算一个由三条边排序后的长度组成的特征向量。"""
    features = []
    for tri_indices in delaunay.simplices:
        p0, p1, p2 = points[tri_indices[0]], points[tri_indices[1]], points[tri_indices[2]]
        lengths = sorted([
            np.linalg.norm(p0 - p1),
            np.linalg.norm(p1 - p2),
            np.linalg.norm(p2 - p0)
        ])
        features.append(lengths)
    return np.array(features)

def find_transform_from_triangles(src_tri, dst_tri):
    """根据一对匹配的三角形计算变换矩阵。"""
    # 使用 Procrustes 分析 (SVD)
    centroid_src = np.mean(src_tri, axis=0)
    centroid_dst = np.mean(dst_tri, axis=0)
    src_centered = src_tri - centroid_src
    dst_centered = dst_tri - centroid_dst
    
    H = src_centered.T @ dst_centered
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    
    if np.linalg.det(R) < 0:
        Vt[-1,:] *= -1
        R = Vt.T @ U.T
        
    t = centroid_dst - R @ centroid_src
    return R, t

def ransac_triangulation_matching(source_points, target_points, ransac_iterations=1000, inlier_threshold=2.0, feature_tolerance=0.1):
    """
    通过匹配Delaunay三角网的特征，并使用RANSAC来找到最佳变换。
    """
    print("  - 阶段1: Delaunay三角剖分与特征提取...")
    # 1. 三角剖分
    delaunay_source = Delaunay(source_points)
    delaunay_target = Delaunay(target_points)

    # 2. 提取特征
    features_source = get_triangle_features(source_points, delaunay_source)
    features_target = get_triangle_features(target_points, delaunay_target)

    # 3. 寻找候选匹配对
    nn_features = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(features_target)
    distances, indices = nn_features.kneighbors(features_source)

    candidate_matches = []
    for i, dist in enumerate(distances):
        # 特征距离需要归一化，这里用一个相对简单的容忍度
        if dist[0] < feature_tolerance * np.mean(features_source[i]):
            candidate_matches.append((i, indices[i][0]))

    if len(candidate_matches) < 1:
        raise ValueError("没有找到任何候选匹配的三角形。请尝试放宽 'feature_tolerance'。")
    print(f"  - 找到 {len(candidate_matches)} 对候选匹配的三角形。")

    print("  - 阶段2: RANSAC 投票寻找最佳变换...")
    best_R, best_t = None, None
    max_inliers = -1
    
    nn_points = NearestNeighbors(n_neighbors=1).fit(target_points)

    for i in range(ransac_iterations):
        # a. 随机抽样
        src_idx, dst_idx = candidate_matches[np.random.randint(len(candidate_matches))]
        
        src_tri_pts = source_points[delaunay_source.simplices[src_idx]]
        dst_tri_pts = target_points[delaunay_target.simplices[dst_idx]]

        # b. 计算变换假说
        try:
            R_hyp, t_hyp = find_transform_from_triangles(src_tri_pts, dst_tri_pts)
        except np.linalg.LinAlgError:
            continue # 如果三角形共线等问题导致SVD失败，则跳过

        # c. 验证与评分
        source_transformed = (R_hyp @ source_points.T).T + t_hyp
        distances_pts, _ = nn_points.kneighbors(source_transformed)
        inliers = np.sum(distances_pts < inlier_threshold)

        if inliers > max_inliers:
            max_inliers = inliers
            best_R, best_t = R_hyp, t_hyp

    print(f"  - RANSAC完成。找到的最佳模型有 {max_inliers} 个内点。")
    return best_R, best_t

def find_final_correspondences(points1, ids1, points2_aligned, ids2, distance_threshold):
    # 此函数保持不变
    neighbors = NearestNeighbors(n_neighbors=1).fit(points1)
    distances, indices = neighbors.kneighbors(points2_aligned)
    id1_to_id2_map = {id1: 0 for id1 in ids1}
    possible_matches = []
    for i in range(len(ids2)):
        if distances[i][0] < distance_threshold:
            matched_id1 = ids1[indices[i][0]]
            dist = distances[i][0]
            possible_matches.append((dist, matched_id1, ids2[i]))
    possible_matches.sort()
    matched1, matched2 = set(), set()
    for dist, id1, id2 in possible_matches:
        if id1 not in matched1 and id2 not in matched2:
            id1_to_id2_map[id1] = id2
            matched1.add(id1); matched2.add(id2)
    return pd.DataFrame([{'ID_1': id1, 'Corresponding_ID_2': id2} for id1, id2 in sorted(id1_to_id2_map.items())])


def main():
    # --- 用户配置 ---
    file1_path = '/home/amor/PCL_program/20250612匹配/code/data/G7art.csv'
    file2_path = '/home/amor/PCL_program/20250612匹配/code/data/genheG7.csv'
    DISTANCE_THRESHOLD = 2.0 
    RANSAC_INLIER_THRESHOLD = 2.0 # RANSAC投票时，多近算一个内点
    FEATURE_TOLERANCE = 0.05     # 两个三角形边长相似度容忍度 (5%)

    # --- 执行流程 ---
    print("步骤 1/3: 加载数据...")
    points1, ids1 = load_data_from_csv(file1_path)
    points2, ids2 = load_data_from_csv(file2_path)
    if points1 is None or points2 is None: return
    print(f"  - '目标' ({file1_path}): {len(points1)} 点")
    print(f"  - '源' ({file2_path}): {len(points2)} 点")

    print("\n步骤 2/3: 执行基于三角网的匹配算法...")
    try:
        R_final, t_final = ransac_triangulation_matching(points2, points1, 
                                                         inlier_threshold=RANSAC_INLIER_THRESHOLD, 
                                                         feature_tolerance=FEATURE_TOLERANCE)
    except ValueError as e:
        print(f"错误: {e}")
        return

    print("\n步骤 3/3: 生成、保存并显示结果...")
    transformation_matrix_4x4 = np.identity(4)
    transformation_matrix_4x4[:2, :2] = R_final
    transformation_matrix_4x4[:2, 3] = t_final
    
    points2_aligned = (R_final @ points2.T).T + t_final
    pd.DataFrame({'ID': ids2, 'new_x': points2_aligned[:, 0], 'new_y': points2_aligned[:, 1]}).to_csv('table2_1.csv', index=False)
    print("  - 变换后的表2点云已保存至: 'table2_1.csv'")
    
    df_correspondences = find_final_correspondences(points1, ids1, points2_aligned, ids2, DISTANCE_THRESHOLD)
    df_correspondences.to_csv('id_correspondences.csv', index=False)
    print("  - ID对应结果已保存至: 'id_correspondences.csv'")

    print("\n" + "="*50)
    print("\n(1) 4x4 位姿变换矩阵 (表2到表1):")
    np.set_printoptions(suppress=True, precision=6)
    print(transformation_matrix_4x4)
    print("\n(2) ID对应关系预览:")
    print(df_correspondences.to_string())
    print("="*50)

if __name__ == '__main__':
    main()
