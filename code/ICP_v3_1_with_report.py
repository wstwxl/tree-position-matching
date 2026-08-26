
#* ok 第一版可用，基于原来的ICP-3计算得到
import pandas as pd
import numpy as np
from scipy.spatial import Delaunay
from sklearn.neighbors import NearestNeighbors

# --- 1. 数据加载与准备 (来自我们之前的版本，功能更全) ---
def load_and_prepare_data(filepath):
    """
    从CSV文件加载数据，清理无效行，并返回DataFrame、点坐标和ID。
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"错误：无法找到文件 '{filepath}'。")
        return None, None, None
        
    df.columns = df.columns.str.lower()
    
    required_cols = ['x', 'y', 'id']
    if not all(col in df.columns for col in required_cols):
        print(f"错误：文件 '{filepath}' 必须包含 'X', 'Y', 'ID' 列。")
        return None, None, None

    original_count = len(df)
    df.dropna(subset=['x', 'y'], inplace=True)
    cleaned_count = len(df)
    
    if original_count > cleaned_count:
        print(f"警告: 从 {filepath} 中移除了 {original_count - cleaned_count} 行，因为它们的X或Y坐标无效。")
        
    points = df[['x', 'y']].values
    ids = df['id'].values
    return df, points, ids

# --- 2. 核心匹配算法 (完全采纳您提供的新方法) ---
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
    """通过匹配Delaunay三角网的特征，并使用RANSAC来找到最佳变换。"""
    print("  - 阶段1: Delaunay三角剖分与特征提取...")
    delaunay_source = Delaunay(source_points)
    delaunay_target = Delaunay(target_points)

    features_source = get_triangle_features(source_points, delaunay_source)
    features_target = get_triangle_features(target_points, delaunay_target)

    nn_features = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(features_target)
    distances, indices = nn_features.kneighbors(features_source)

    candidate_matches = []
    for i, dist in enumerate(distances):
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
        src_idx, dst_idx = candidate_matches[np.random.randint(len(candidate_matches))]
        src_tri_pts = source_points[delaunay_source.simplices[src_idx]]
        dst_tri_pts = target_points[delaunay_target.simplices[dst_idx]]

        try:
            R_hyp, t_hyp = find_transform_from_triangles(src_tri_pts, dst_tri_pts)
        except np.linalg.LinAlgError:
            continue

        source_transformed = (R_hyp @ source_points.T).T + t_hyp
        distances_pts, _ = nn_points.kneighbors(source_transformed)
        inliers = np.sum(distances_pts < inlier_threshold)

        if inliers > max_inliers:
            max_inliers = inliers
            best_R, best_t = R_hyp, t_hyp

    print(f"  - RANSAC完成。找到的最佳模型有 {max_inliers} 个内点。")
    if best_R is None:
        raise ValueError("RANSAC未能找到一个有效的变换模型。")
    return best_R, best_t

# --- 3. 报告生成与处理 (来自我们之前的版本) ---
def create_comparison_report(df_arti, df_auto, df_correspondences):
    """根据原始数据和ID对应关系，生成详细的对比报告。"""
    df_arti_renamed = df_arti.rename(columns={'id': 'arti_id', 'dbh': 'arti_DBH', 'h': 'arti_H', 'canopyns_m': 'arti_canopy_NS', 'canopyew_m': 'arti_canopy_EW'})
    df_auto_renamed = df_auto.rename(columns={'id': 'auto_id', 'dbh_cm': 'auto_DBH', 'risklevel': 'auto_risk', 'height_m': 'auto_H', 'canopyns_m': 'auto_canopy_NS', 'canopyew_m': 'auto_canopy_EW'})

    merged_df = pd.merge(df_arti_renamed, df_correspondences, on='arti_id', how='outer')
    final_df = pd.merge(merged_df, df_auto_renamed, on='auto_id', how='outer')

    final_df['arti_id'] = final_df['arti_id'].fillna(0).astype(int)
    final_df['auto_id'] = final_df['auto_id'].fillna(0).astype(int)
    
    output_columns = ['arti_id', 'auto_id', 'arti_DBH', 'auto_DBH', 'auto_risk', 'arti_H', 'auto_H', 'arti_canopy_NS', 'arti_canopy_EW', 'auto_canopy_NS', 'auto_canopy_EW']
    
    for col in output_columns:
        if col not in final_df.columns:
            final_df[col] = pd.NA
            
    return final_df[output_columns]

def sort_report(df_report):
    """根据指定的多级规则对报告DataFrame进行排序。"""
    matched = df_report[(df_report['arti_id'] != 0) & (df_report['auto_id'] != 0)].sort_values(by='arti_id')
    arti_only = df_report[(df_report['arti_id'] != 0) & (df_report['auto_id'] == 0)].sort_values(by='arti_id')
    auto_only = df_report[(df_report['auto_id'] != 0) & (df_report['arti_id'] == 0)].sort_values(by='auto_id')
    
    sorted_df = pd.concat([matched, arti_only, auto_only], ignore_index=True)
    return sorted_df

# --- 4. 主程序 (整合所有部分) ---
def main():
    # --- 用户配置 ---
    file_arti_path = 'G14_arti.csv'
    file_auto_path = 'G14_auto.csv'
    
    # 最终的对应关系阈值
    DISTANCE_THRESHOLD = 5.0 
    # RANSAC参数
    RANSAC_INLIER_THRESHOLD = 5.0 # RANSAC投票时，多近算一个内点 (单位与坐标一致)
    FEATURE_TOLERANCE = 0.05     # 两个三角形边长相似度容忍度 (5%)

    # --- 1. 加载数据 ---
    print("步骤 1/4: 加载并准备数据...")
    df_arti, points_arti, ids_arti = load_and_prepare_data(file_arti_path)
    df_auto, points_auto, ids_auto = load_and_prepare_data(file_auto_path)
    
    if df_arti is None or df_auto is None: return
    print(f"  - '人工' ({file_arti_path}): {len(points_arti)} 个有效点")
    print(f"  - '自动' ({file_auto_path}): {len(points_auto)} 个有效点")

    # --- 2. 执行核心匹配算法 ---
    print("\n步骤 2/4: 执行基于三角网的RANSAC匹配算法...")
    try:
        # 注意：ransac(源, 目标)
        R_final, t_final = ransac_triangulation_matching(points_auto, points_arti, 
                                                         inlier_threshold=RANSAC_INLIER_THRESHOLD, 
                                                         feature_tolerance=FEATURE_TOLERANCE)
    except ValueError as e:
        print(f"匹配算法失败: {e}")
        return

    # --- 3. 应用变换并生成文件 ---
    print("\n步骤 3/4: 应用变换并生成输出文件...")
    # 计算变换后的点云
    points_auto_aligned = (R_final @ points_auto.T).T + t_final
    
    # (a) 生成变换后的auto文件 (覆盖XY, 保持ID为整数)
    output_path_transformed = 'auto_transformed.csv'
    df_auto_transformed = df_auto.copy()
    df_auto_transformed['x'] = points_auto_aligned[:, 0]
    df_auto_transformed['y'] = points_auto_aligned[:, 1]
    
    int_columns = ['id', 'risklevel']
    for col in int_columns:
        if col in df_auto_transformed.columns:
            df_auto_transformed[col] = df_auto_transformed[col].fillna(0).astype(int)

    df_auto_transformed.to_csv(output_path_transformed, index=False)
    print(f"  - 变换后的'自动'点云已保存至: {output_path_transformed}")

    # (b) 寻找最终的一对一ID对应关系
    neighbors = NearestNeighbors(n_neighbors=1).fit(points_arti)
    distances, indices = neighbors.kneighbors(points_auto_aligned)
    
    # 使用严格的一对一匹配逻辑
    id1_to_id2_map = {id1: 0 for id1 in ids_arti}
    possible_matches = []
    for i in range(len(ids_auto)):
        if distances[i][0] < DISTANCE_THRESHOLD:
            matched_id1 = ids_arti[indices[i][0]]
            dist = distances[i][0]
            possible_matches.append((dist, matched_id1, ids_auto[i]))
    
    possible_matches.sort()
    matched1, matched2 = set(), set()
    for dist, id1, id2 in possible_matches:
        if id1 not in matched1 and id2 not in matched2:
            id1_to_id2_map[id1] = id2
            matched1.add(id1)
            matched2.add(id2)
            
    # 将对应关系格式化为报告函数所需的DataFrame
    correspondence_list = [{'arti_id': id1, 'auto_id': id2} for id1, id2 in id1_to_id2_map.items()]
    df_correspondences = pd.DataFrame(correspondence_list)
    # 过滤掉未匹配的行，以便于后续合并
    df_correspondences = df_correspondences[df_correspondences['auto_id'] != 0]
    print(f"  - 找到了 {len(df_correspondences)} 个唯一的匹配对。")

    # (c) 生成并排序综合报告
    df_report = create_comparison_report(df_arti, df_auto, df_correspondences)
    df_report_sorted = sort_report(df_report)
    
    output_path_report = 'comparison_report.csv'
    df_report_sorted.to_csv(output_path_report, index=False)
    print(f"  - 综合对比报告已保存至: {output_path_report}")
    
    # --- 4. 在控制台显示最终结果 ---
    print("\n步骤 4/4: 显示最终结果...")
    transformation_matrix_3x3 = np.identity(3)
    transformation_matrix_3x3[:2, :2] = R_final
    transformation_matrix_3x3[:2, 2] = t_final
    
    print("\n(1) 3x3 位姿变换矩阵 (从'自动'到'人工'):")
    np.set_printoptions(suppress=True, precision=6)
    print(transformation_matrix_3x3)
    
    print("\n(2) 综合报告预览 (前10行):")
    print(df_report_sorted.head(10).to_string())

if __name__ == '__main__':
    main()