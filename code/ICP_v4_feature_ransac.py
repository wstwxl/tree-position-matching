
#* V4 基于局部特征描述符的匹配
import pandas as pd
import numpy as np
from scipy.spatial import KDTree # 使用KDTree进行快速最近邻搜索
from sklearn.neighbors import NearestNeighbors

# --- 1. 数据加载与准备 (不变) ---
def load_and_prepare_data(filepath):
    """从CSV文件加载数据，清理无效行，并返回DataFrame、点坐标和ID。"""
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

# --- 2. 新的核心匹配算法 ---

# 步骤 2.1: 计算局部特征描述符
def compute_local_features(points, k_neighbors=5):
    """
    为每个点计算一个简单的局部特征描述符。
    特征是该点到其k个最近邻的距离的排序列表。
    这种特征对于旋转和平移是不变的。
    """
    features = []
    kdtree = KDTree(points)
    for point in points:
        # 查询k+1个最近邻，因为第一个总是点本身
        distances, _ = kdtree.query(point, k=k_neighbors + 1)
        # 忽略第一个距离(为0)，并排序
        sorted_distances = np.sort(distances[1:])
        features.append(sorted_distances)
    return np.array(features)

# 步骤 2.2: 使用RANSAC进行鲁棒的粗匹配
def ransac_point_matching(source_points, target_points, source_features, target_features, 
                          ransac_iterations=2000, inlier_threshold=1.0, feature_match_threshold=0.1):
    """
    使用基于特征的RANSAC来找到初始变换。
    """
    print("  - 阶段1: 寻找候选匹配对...")
    # 使用NearestNeighbors寻找特征空间中的匹配
    nn_features = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(target_features)
    distances, indices = nn_features.kneighbors(source_features)

    # 筛选出特征距离足够近的候选匹配对
    candidate_matches = []
    for i in range(len(distances)):
        if distances[i][0] < feature_match_threshold:
            candidate_matches.append((i, indices[i][0])) # (source_idx, target_idx)
    
    if len(candidate_matches) < 3:
        raise ValueError(f"找到的候选匹配对不足 ({len(candidate_matches)}个)。请尝试放宽 'FEATURE_MATCH_THRESHOLD'。")
    print(f"  - 找到 {len(candidate_matches)} 对候选匹配点。")

    print("  - 阶段2: RANSAC 投票寻找最佳变换...")
    best_R, best_t, max_inliers = None, None, -1
    
    # 构建目标点的KDTree用于快速内点计数
    target_kdtree = KDTree(target_points)

    for _ in range(ransac_iterations):
        # 随机选择3个候选匹配对来计算一个假设的变换
        sample_indices = np.random.choice(len(candidate_matches), 3, replace=False)
        sample_src_indices = [candidate_matches[i][0] for i in sample_indices]
        sample_tgt_indices = [candidate_matches[i][1] for i in sample_indices]

        src_sample = source_points[sample_src_indices]
        tgt_sample = target_points[sample_tgt_indices]

        # 从这3个点计算变换 (使用 Procrustes 分析)
        try:
            R_hyp, t_hyp = refine_transformation(src_sample, tgt_sample)
        except np.linalg.LinAlgError:
            continue

        # 将此变换应用于所有源点
        source_transformed = (R_hyp @ source_points.T).T + t_hyp
        
        # 计算内点数量：有多少变换后的源点在目标点云中有足够近的邻居
        distances_to_target, _ = target_kdtree.query(source_transformed)
        inliers = np.sum(distances_to_target < inlier_threshold)

        # 更新最佳模型
        if inliers > max_inliers:
            max_inliers = inliers
            best_R = R_hyp
            best_t = t_hyp
            
    print(f"  - RANSAC完成。找到的最佳模型有 {max_inliers} 个内点。")
    if best_R is None:
        raise ValueError("RANSAC未能找到一个有效的变换模型。")
    return best_R, best_t

# --- 3. 优化与变换函数 (Procrustes分析，现在也被RANSAC内部使用) ---
def refine_transformation(source_points, target_points):
    """
    根据给定的匹配点对，计算最优的旋转和平移（Procrustes分析）。
    """
    if source_points.shape[0] < 2:
        # 如果点数不够，返回一个单位变换
        return np.identity(2), np.zeros(2)
        
    centroid_source = np.mean(source_points, axis=0)
    centroid_target = np.mean(target_points, axis=0)
    
    source_centered = source_points - centroid_source
    target_centered = target_points - centroid_target
    
    H = source_centered.T @ target_centered
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    
    if np.linalg.det(R) < 0:
        Vt[-1,:] *= -1
        R = Vt.T @ U.T
        
    t = centroid_target - R @ centroid_source
    return R, t

# --- 4. 报告生成 (不变) ---
def create_comparison_report(df_arti, df_auto, df_correspondences):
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
    matched = df_report[(df_report['arti_id'] != 0) & (df_report['auto_id'] != 0)].sort_values(by='arti_id')
    arti_only = df_report[(df_report['arti_id'] != 0) & (df_report['auto_id'] == 0)].sort_values(by='arti_id')
    auto_only = df_report[(df_report['auto_id'] != 0) & (df_report['arti_id'] == 0)].sort_values(by='auto_id')
    return pd.concat([matched, arti_only, auto_only], ignore_index=True)

# --- 5. 主程序 (已更新为新流程) ---
def main():
    # --- 用户配置 ---
    file_arti_path = '/home/amor/PCL_program/2506匹配胸径实验/code/data/G7art.csv'
    file_auto_path = '/home/amor/PCL_program/2506匹配胸径实验/code/data/genheG7.csv'
    
    # --- 新的、更直观的参数 ---
    # 描述局部几何形状时考虑多少个邻居
    K_NEIGHBORS = 3 
    # 特征“指纹”的相似度阈值，越小要求越严苛
    FEATURE_MATCH_THRESHOLD = 0.15
    # RANSAC认为一个点是“内点”的最大距离 (应该略大于0.6m的噪声)
    RANSAC_INLIER_THRESHOLD = 1.0 
    # RANSAC迭代次数
    RANSAC_ITERATIONS = 10000
    # 最终匹配对的最大距离
    FINAL_MATCH_THRESHOLD = 1.0

    # --- 1. 加载数据 ---
    print("步骤 1/5: 加载并准备数据...")
    df_arti, points_arti, ids_arti = load_and_prepare_data(file_arti_path)
    df_auto, points_auto, ids_auto = load_and_prepare_data(file_auto_path)
    if df_arti is None or df_auto is None: return
    print(f"  - '人工' ({file_arti_path}): {len(points_arti)} 个有效点 (源)")
    print(f"  - '自动' ({file_auto_path}): {len(points_auto)} 个有效点 (目标)")

    # --- 2. 计算特征并用RANSAC寻找初始变换 ---
    print("\n步骤 2/5: 计算局部特征并执行RANSAC粗匹配...")
    features_arti = compute_local_features(points_arti, k_neighbors=K_NEIGHBORS)
    features_auto = compute_local_features(points_auto, k_neighbors=K_NEIGHBORS)

    try:
        R_ransac, t_ransac = ransac_point_matching(
            points_arti, points_auto, features_arti, features_auto,
            ransac_iterations=RANSAC_ITERATIONS,
            inlier_threshold=RANSAC_INLIER_THRESHOLD,
            feature_match_threshold=FEATURE_MATCH_THRESHOLD
        )
    except ValueError as e:
        print(f"匹配算法失败: {e}"); return

    # --- 3. 基于粗对齐结果，寻找所有匹配对以进行精细优化 ---
    print("\n步骤 3/5: 寻找最终匹配对用于优化...")
    points_arti_aligned_coarse = (R_ransac @ points_arti.T).T + t_ransac
    
    # 寻找变换后的arti点在auto点云中的最近邻
    neighbors = NearestNeighbors(n_neighbors=1).fit(points_auto)
    distances, indices = neighbors.kneighbors(points_arti_aligned_coarse)

    # 建立一一对应的匹配关系
    possible_matches = []
    for i in range(len(ids_arti)):
        dist = distances[i][0]
        if dist < FINAL_MATCH_THRESHOLD:
            arti_id = ids_arti[i]
            auto_id = ids_auto[indices[i][0]]
            possible_matches.append((dist, arti_id, auto_id))

    possible_matches.sort()
    
    matched_arti, matched_auto = set(), set()
    correspondence_list = []
    for dist, arti_id, auto_id in possible_matches:
        if arti_id not in matched_arti and auto_id not in matched_auto:
            correspondence_list.append({'arti_id': arti_id, 'auto_id': auto_id})
            matched_arti.add(arti_id)
            matched_auto.add(auto_id)
            
    if not correspondence_list:
        df_correspondences = pd.DataFrame(columns=['arti_id', 'auto_id'])
    else:
        df_correspondences = pd.DataFrame(correspondence_list)
    print(f"  - 找到 {len(df_correspondences)} 个唯一的匹配对用于最终优化。")

    # --- 4. 优化变换矩阵 (精匹配) ---
    if len(df_correspondences) < 3:
        print("警告：最终匹配对不足 (<3)，无法进行优化。将使用RANSAC的粗略结果。")
        R_final, t_final = R_ransac, t_ransac
    else:
        print("\n步骤 4/5: 使用所有匹配对优化变换矩阵...")
        auto_indexed = df_auto.set_index('id')
        arti_indexed = df_arti.set_index('id')
        
        matched_points_auto = auto_indexed.loc[df_correspondences['auto_id']][['x', 'y']].values
        matched_points_arti = arti_indexed.loc[df_correspondences['arti_id']][['x', 'y']].values
        
        R_final, t_final = refine_transformation(matched_points_arti, matched_points_auto)
        print("  - 变换矩阵优化完成。")

    # --- 5. 生成最终结果 ---
    print("\n步骤 5/5: 生成最终输出文件和报告...")
    points_arti_aligned_final = (R_final @ points_arti.T).T + t_final
    
    output_path_transformed = 'arti_transformed.csv'
    df_arti_transformed = df_arti.copy()
    df_arti_transformed['x'], df_arti_transformed['y'] = points_arti_aligned_final[:, 0], points_arti_aligned_final[:, 1]
    df_arti_transformed['id'] = df_arti_transformed['id'].fillna(0).astype(int)
    df_arti_transformed.to_csv(output_path_transformed, index=False)
    print(f"  - 变换后的'人工'点云已保存至: {output_path_transformed}")

    df_report = create_comparison_report(df_arti, df_auto, df_correspondences)
    df_report_sorted = sort_report(df_report)
    output_path_report = 'comparison_report.csv'
    df_report_sorted.to_csv(output_path_report, index=False)
    print(f"  - 综合对比报告已保存至: {output_path_report}")
    
    transformation_matrix = np.identity(3); transformation_matrix[:2, :2], transformation_matrix[:2, 2] = R_final, t_final
    print("\n" + "="*50)
    print("最终结果:")
    print("\n(1) 优化后的 3x3 位姿变换矩阵 (从'人工'到'自动'):")
    np.set_printoptions(suppress=True, precision=6); print(transformation_matrix)
    print("\n(2) 综合报告预览 (前10行):")
    print(df_report_sorted.head(10).to_string())
    print("="*50)
    
if __name__ == '__main__':
    main()