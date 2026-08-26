
#* V5 基于 XY 点对假设、互为最近邻锁定和部分匹配的鲁棒配准
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment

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

# --- 2. 基于 XY 的部分匹配 ---
def assign_unique_matches(source_transformed, target_points, tolerance,
                          mutual_lock=True):
    """优先锁定互为最近邻的点，再对剩余点做全局一一分配。"""
    if len(source_transformed) == 0 or len(target_points) == 0:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=float)

    deltas = source_transformed[:, None, :] - target_points[None, :, :]
    distances = np.linalg.norm(deltas, axis=2)
    locked_rows, locked_cols = [], []
    if mutual_lock:
        source_nearest = np.argmin(distances, axis=1)
        target_nearest = np.argmin(distances, axis=0)
        for source_index, target_index in enumerate(source_nearest):
            # a-A 若同时是 a 的最近目标和 A 的最近源点，则先锁定，
            # 不允许旁边的 b 通过全局代价交换掉这个局部明确匹配。
            if (target_nearest[target_index] == source_index and
                    distances[source_index, target_index] < tolerance):
                locked_rows.append(source_index)
                locked_cols.append(target_index)

    locked_rows = np.asarray(locked_rows, dtype=int)
    locked_cols = np.asarray(locked_cols, dtype=int)
    used_rows, used_cols = set(locked_rows.tolist()), set(locked_cols.tolist())
    remaining_rows = np.asarray([i for i in range(len(source_transformed)) if i not in used_rows], dtype=int)
    remaining_cols = np.asarray([j for j in range(len(target_points)) if j not in used_cols], dtype=int)

    assigned_rows = [*locked_rows]
    assigned_cols = [*locked_cols]
    if len(remaining_rows) and len(remaining_cols):
        remaining_distances = distances[np.ix_(remaining_rows, remaining_cols)]
        unmatched_cost = float(tolerance)
        invalid_cost = unmatched_cost * 10.0 + 1.0
        # 添加 dummy 列，使剩余源点可以选择“不匹配”。
        costs = np.full((len(remaining_rows), len(remaining_cols) + len(remaining_rows)), unmatched_cost)
        costs[:, :len(remaining_cols)] = np.where(remaining_distances < tolerance, remaining_distances, invalid_cost)
        local_rows, local_cols = linear_sum_assignment(costs)
        valid = (local_cols < len(remaining_cols)) & (costs[local_rows, local_cols] < unmatched_cost)
        assigned_rows.extend(remaining_rows[local_rows[valid]])
        assigned_cols.extend(remaining_cols[local_cols[valid]])

    rows = np.asarray(assigned_rows, dtype=int)
    cols = np.asarray(assigned_cols, dtype=int)
    if len(rows) == 0:
        return rows, cols, np.array([], dtype=float)
    order = np.argsort(rows)
    rows, cols = rows[order], cols[order]
    return rows, cols, distances[rows, cols]


def score_transform(source_points, target_points, rotation, translation, tolerance,
                    min_match_fraction, trim_fraction, unmatched_penalty, min_inliers,
                    mutual_lock):
    """按多数覆盖、截尾残差和漏检惩罚评价一个变换。"""
    transformed = (rotation @ source_points.T).T + translation
    rows, cols, distances = assign_unique_matches(
        transformed, target_points, tolerance, mutual_lock=mutual_lock
    )
    required = max(min_inliers, int(np.ceil(len(source_points) * min_match_fraction)))
    if len(rows) < required:
        return None

    keep_count = max(min_inliers, int(np.ceil(len(distances) * trim_fraction)))
    trimmed = np.sort(distances)[:keep_count]
    trimmed_rmse = float(np.sqrt(np.mean(trimmed ** 2)))
    missing_ratio = (len(source_points) - len(rows)) / max(len(source_points), 1)
    score = trimmed_rmse + unmatched_penalty * missing_ratio
    return score, rows, cols, distances, trimmed_rmse


def _pair_hypotheses(source_points, target_points, pair_tolerance, max_hypotheses, rng):
    """按 XY 点对距离筛选 RANSAC 假设，允许 target 是更大的点集。"""
    if len(source_points) < 2 or len(target_points) < 2:
        return []

    src_pairs = np.column_stack(np.triu_indices(len(source_points), k=1))
    tgt_pairs = np.column_stack(np.triu_indices(len(target_points), k=1))
    src_lengths = np.linalg.norm(source_points[src_pairs[:, 0]] - source_points[src_pairs[:, 1]], axis=1)
    tgt_lengths = np.linalg.norm(target_points[tgt_pairs[:, 0]] - target_points[tgt_pairs[:, 1]], axis=1)

    hypotheses = []
    for src_pair, src_length in zip(src_pairs, src_lengths):
        compatible = np.flatnonzero(np.abs(tgt_lengths - src_length) <= pair_tolerance)
        for target_index in compatible:
            tgt_pair = tgt_pairs[target_index]
            hypotheses.append((src_pair[0], src_pair[1], tgt_pair[0], tgt_pair[1]))
            hypotheses.append((src_pair[0], src_pair[1], tgt_pair[1], tgt_pair[0]))

    if len(hypotheses) > max_hypotheses:
        selected = rng.choice(len(hypotheses), size=max_hypotheses, replace=False)
        hypotheses = [hypotheses[i] for i in selected]
    return hypotheses


def _transform_from_two_pairs(source_a, source_b, target_a, target_b):
    source_vector = source_b - source_a
    target_vector = target_b - target_a
    source_length = np.linalg.norm(source_vector)
    target_length = np.linalg.norm(target_vector)
    if source_length < 1e-8 or target_length < 1e-8:
        raise ValueError("退化点对")

    angle = np.arctan2(target_vector[1], target_vector[0]) - np.arctan2(source_vector[1], source_vector[0])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    translation = target_a - rotation @ source_a
    return rotation, translation


def ransac_point_matching(source_points, target_points, ransac_iterations=30000,
                          inlier_threshold=1.0, pair_distance_threshold=2.0,
                          min_inliers=3, min_match_fraction=0.75,
                          trim_fraction=0.8, unmatched_penalty=0.5,
                          mutual_lock=True,
                          random_seed=42):
    """用点对距离生成二维刚体假设，再以多数覆盖和残差质量评分。"""
    rng = np.random.default_rng(random_seed)
    hypotheses = _pair_hypotheses(
        source_points, target_points, pair_distance_threshold,
        max_hypotheses=max(ransac_iterations, 1), rng=rng
    )
    if not hypotheses:
        raise ValueError("没有找到满足点对距离容差的 RANSAC 假设，请增大 PAIR_DISTANCE_TOLERANCE。")

    print(f"  - 生成 {len(hypotheses)} 个 XY 点对变换假设...")
    best = None
    best_result = None
    best_score = float('inf')
    for src_a, src_b, tgt_a, tgt_b in hypotheses:
        try:
            rotation, translation = _transform_from_two_pairs(
                source_points[src_a], source_points[src_b],
                target_points[tgt_a], target_points[tgt_b]
            )
        except ValueError:
            continue

        result = score_transform(
            source_points, target_points, rotation, translation,
            inlier_threshold, min_match_fraction, trim_fraction,
            unmatched_penalty, min_inliers, mutual_lock
        )
        if result is None:
            continue
        score, rows, cols, distances, trimmed_rmse = result
        if score < best_score:
            best_score = score
            best = (rotation, translation)
            best_result = (len(rows), trimmed_rmse, float(np.sqrt(np.mean(distances ** 2))))

    if best is None:
        raise ValueError("RANSAC 未找到达到最小内点数的二维变换。请增大 MATCH_TOLERANCE 或检查坐标范围。")
    print(f"  - RANSAC 完成：{best_result[0]} 个唯一内点，"
          f"截尾 RMSE={best_result[1]:.4f}，全部匹配 RMSE={best_result[2]:.4f}。")
    return best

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


def refine_with_partial_matches(source_points, target_points, rotation, translation,
                                tolerance, max_rounds=6, mutual_lock=True):
    """交替执行一一分配和刚体重估，始终允许点不匹配。"""
    rows = np.array([], dtype=int)
    cols = np.array([], dtype=int)
    distances = np.array([], dtype=float)
    for _ in range(max_rounds):
        transformed = (rotation @ source_points.T).T + translation
        new_rows, new_cols, new_distances = assign_unique_matches(
            transformed, target_points, tolerance, mutual_lock=mutual_lock
        )
        if len(new_rows) < 2:
            break

        new_rotation, new_translation = refine_transformation(
            source_points[new_rows], target_points[new_cols]
        )
        rows, cols, distances = new_rows, new_cols, new_distances
        delta = np.linalg.norm(new_translation - translation) + np.linalg.norm(new_rotation - rotation)
        rotation, translation = new_rotation, new_translation
        if delta < 1e-7:
            break

    # 用最终变换重新计算残差，报告中的距离对应最终结果。
    transformed = (rotation @ source_points.T).T + translation
    rows, cols, distances = assign_unique_matches(
        transformed, target_points, tolerance, mutual_lock=mutual_lock
    )
    return rotation, translation, rows, cols, distances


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
    file_arti_path = '/home/amor/A_论文数据收集整理/喷泉广场-三角/喷泉1_arti.csv'
    file_auto_path = '/home/amor/A_论文数据收集整理/喷泉广场-三角/喷泉1_auto.csv'
    
    # --- XY 部分匹配参数 ---
    MATCH_TOLERANCE = 0.5  # arti 点与 auto 树心之间允许的最大平面误差，单位与 CSV 坐标相同。
    PAIR_DISTANCE_TOLERANCE = 0.8  # RANSAC 点对长度允许的误差；逐树偏移会放大点对长度误差。
    MIN_MATCH_FRACTION = 0.8  # 至少需要多少比例的 arti 找到 auto，低于该比例的变换直接淘汰。
    TRIM_FRACTION = 0.8  # 计算模型质量时只使用残差最小的这一比例匹配，降低少量错误/漏检的影响。
    UNMATCHED_PENALTY = 0.5  # 每漏掉一个 arti 点的归一化惩罚；越大越偏向覆盖更多 arti。
    RANSAC_ITERATIONS = 100000  # RANSAC 生成和评估的点对变换假设数量上限；数据较大时会明显变慢。
    MIN_INLIERS = 8  # RANSAC 至少需要的有效匹配点数量。
    RANDOM_SEED = 42  # RANSAC 随机种子；固定后便于复现实验，改为 None 可每次随机。
    MUTUAL_NEAREST_LOCK = True  # 是否优先锁定互为最近邻的匹配，防止邻近点通过全局分配互相抢占目标。

    # --- 1. 加载数据 ---
    print("步骤 1/5: 加载并准备数据...")
    df_arti, points_arti, ids_arti = load_and_prepare_data(file_arti_path)
    df_auto, points_auto, ids_auto = load_and_prepare_data(file_auto_path)
    if df_arti is None or df_auto is None: return
    print(f"  - '人工' ({file_arti_path}): {len(points_arti)} 个有效点 (源)")
    print(f"  - '自动' ({file_auto_path}): {len(points_auto)} 个有效点 (目标)")

    # --- 2. 仅用 XY 点对距离执行部分匹配 RANSAC ---
    print("\n步骤 2/5: 使用 XY 点对距离执行部分匹配 RANSAC...")
    try:
        R_ransac, t_ransac = ransac_point_matching(
            points_arti, points_auto,
            ransac_iterations=RANSAC_ITERATIONS,
            inlier_threshold=MATCH_TOLERANCE,
            pair_distance_threshold=PAIR_DISTANCE_TOLERANCE,
            min_inliers=MIN_INLIERS,
            min_match_fraction=MIN_MATCH_FRACTION,
            trim_fraction=TRIM_FRACTION,
            unmatched_penalty=UNMATCHED_PENALTY,
            mutual_lock=MUTUAL_NEAREST_LOCK,
            random_seed=RANDOM_SEED
        )
    except ValueError as e:
        print(f"匹配算法失败: {e}"); return

    # --- 3/4. 一一分配、允许未匹配，并交替重估变换 ---
    print("\n步骤 3/5: 使用误差容差进行全局一一匹配...")
    R_final, t_final, matched_src, matched_tgt, matched_distances = refine_with_partial_matches(
        points_arti, points_auto, R_ransac, t_ransac, MATCH_TOLERANCE,
        mutual_lock=MUTUAL_NEAREST_LOCK
    )
    final_transformed = (R_final @ points_arti.T).T + t_final
    matched_src, matched_tgt, matched_distances = assign_unique_matches(
        final_transformed, points_auto, MATCH_TOLERANCE,
        mutual_lock=MUTUAL_NEAREST_LOCK
    )
    points_arti_aligned_final = final_transformed
    print(f"  - 最终匹配 {len(matched_src)} 对，XY RMSE="
          f"{np.sqrt(np.mean(matched_distances ** 2)) if len(matched_distances) else float('nan'):.4f}。")
    nearest_diagnostic_distances = np.min(np.linalg.norm(
        final_transformed[:, None, :] - points_auto[None, :, :], axis=2
    ), axis=1)
    nearest_diagnostic_rmse = np.sqrt(np.mean(nearest_diagnostic_distances ** 2))
    print(f"  - 最近邻诊断 RMSE={nearest_diagnostic_rmse:.4f}。")

    correspondence_list = [
        {'arti_id': ids_arti[src_idx], 'auto_id': ids_auto[tgt_idx]}
        for src_idx, tgt_idx in zip(matched_src, matched_tgt)
    ]
    df_correspondences = pd.DataFrame(correspondence_list, columns=['arti_id', 'auto_id'])
    print("\n步骤 4/5: 使用部分匹配结果生成对应关系...")

    # --- 5. 生成最终结果 ---
    print("\n步骤 5/5: 生成最终输出文件和报告...")
    output_path_transformed = 'arti_transformed.csv'
    df_arti_transformed = df_arti.copy()
    df_arti_transformed['x'], df_arti_transformed['y'] = points_arti_aligned_final[:, 0], points_arti_aligned_final[:, 1]
    df_arti_transformed['id'] = df_arti_transformed['id'].fillna(0).astype(int)
    matched_auto_ids = np.full(len(points_arti), np.nan)
    matched_errors = np.full(len(points_arti), np.nan)
    nearest_auto_ids = ids_auto[np.argmin(np.linalg.norm(
        points_arti_aligned_final[:, None, :] - points_auto[None, :, :], axis=2
    ), axis=1)]
    nearest_auto_errors = np.min(np.linalg.norm(
        points_arti_aligned_final[:, None, :] - points_auto[None, :, :], axis=2
    ), axis=1)
    matched_auto_ids[matched_src] = ids_auto[matched_tgt]
    matched_errors[matched_src] = matched_distances
    df_arti_transformed['matched_auto_id'] = matched_auto_ids
    df_arti_transformed['match_xy_error'] = matched_errors
    df_arti_transformed['nearest_auto_id'] = nearest_auto_ids
    df_arti_transformed['nearest_auto_error'] = nearest_auto_errors
    df_arti_transformed.to_csv(output_path_transformed, index=False)
    print(f"  - 变换后的'人工'点云已保存至: {output_path_transformed}")

    df_report = create_comparison_report(df_arti, df_auto, df_correspondences)
    df_report_sorted = sort_report(df_report)
    output_path_report = 'comparison_report.csv'
    df_report_sorted.to_csv(output_path_report, index=False)
    print(f"  - 综合对比报告已保存至: {output_path_report}")
    
    transformation_matrix = np.identity(3)
    transformation_matrix[:2, :2], transformation_matrix[:2, 2] = R_final, t_final
    print("\n" + "="*50)
    print("最终结果:")
    print("\n(1) 优化后的 3x3 位姿变换矩阵 (从'人工'到'自动'):")
    np.set_printoptions(suppress=True, precision=6); print(transformation_matrix)
    print("\n(2) 综合报告预览 (前10行):")
    print(df_report_sorted.head(10).to_string())
    print("="*50)
    
if __name__ == '__main__':
    main()
