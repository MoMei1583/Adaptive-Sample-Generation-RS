"""
空间样本生成服务 - 基于马氏距离的逐像素检索 + 空间采样
对应 notebook 3-3: 极速空间抽样 (Stage 2)
"""

import numpy as np
import time
from scipy.spatial.distance import cdist
from scipy import ndimage
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
import warnings

warnings.filterwarnings("ignore")


class SpatialSampleGenerator:
    """逐像素马氏距离检索 + 空间约束采样"""

    def __init__(self, img_data: np.ndarray, std_data: list,
                 y: np.ndarray, X_real: np.ndarray,
                 band_indices: list = None, texture_window: int = 3):
        self.img_data = img_data  # (bands, rows, cols)
        self.std_data = std_data  # list of texture arrays
        self.y = y
        self.X_real = X_real
        self.bands = img_data.shape[0]
        self.rows = img_data.shape[1]
        self.cols = img_data.shape[2]
        self.n_tex = len(std_data)
        self.classes = np.unique(y)
        self.valid_mask = (img_data.sum(axis=0) > 0)

    def build_models(self, ridge_penalty: float = 0.01,
                     class_multipliers: dict = None):
        """为每个类构建马氏距离模型"""
        models = []
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(self.X_real)
        for c in self.classes:
            X_c = X_scaled[self.y == c]
            if len(X_c) < 3:
                continue
            centroid = np.median(X_c, axis=0)
            cov = np.cov(X_c, rowvar=False) + np.eye(X_c.shape[1]) * ridge_penalty
            inv_cov = np.linalg.pinv(cov)
            radius = np.percentile(
                cdist(X_c, [centroid], metric='mahalanobis', VI=inv_cov).flatten(), 90)
            mult = (class_multipliers or {}).get(int(c), 1.0)
            models.append({
                'class': int(c), 'centroid': centroid, 'inv_cov': inv_cov,
                'threshold': radius * mult,
            })
        return models, scaler

    def compute_pixel_distances(self, models, scaler, safety_threshold: float = 0.85):
        """逐像素计算到每个类的最小马氏距离"""
        valid_idx = np.where(self.valid_mask.flatten())[0]
        # 提取有效像素特征
        feat_list = [self.img_data[i][self.valid_mask].astype(np.float32)
                     for i in range(self.bands)]
        feat_list += [s[self.valid_mask].astype(np.float32) for s in self.std_data]
        X_pixels = np.column_stack(feat_list)
        X_pixels_scaled = scaler.transform(X_pixels)

        n_pixels = X_pixels_scaled.shape[0]
        n_models = len(models)
        all_dists = np.zeros((n_pixels, n_models))
        for i, m in enumerate(models):
            all_dists[:, i] = cdist(X_pixels_scaled, [m['centroid']],
                                     metric='mahalanobis', VI=m['inv_cov']).flatten()

        # 每个像素到每类的距离 = 该类所有模型的最小距离
        class_dists = np.zeros((n_pixels, len(self.classes)))
        for j, c in enumerate(self.classes):
            sub = [i for i, m in enumerate(models) if m['class'] == c]
            class_dists[:, j] = np.min(all_dists[:, sub], axis=1) if sub else np.inf

        closest_class = np.argmin(class_dists, axis=1)
        closest_dist = np.min(class_dists, axis=1)
        sorted_dists = np.sort(class_dists, axis=1)

        # 安全掩码: 排斥锁 γ < ζ + 绝对阈值约束
        gamma = np.min(class_dists, axis=1) / (sorted_dists[:, 1] + 1e-8)
        margin_mask = gamma < safety_threshold

        closest_model_idx = np.argmin(all_dists, axis=1)
        abs_thresholds = np.array([m['threshold'] for m in models])
        abs_mask = all_dists[np.arange(n_pixels), closest_model_idx] < abs_thresholds[closest_model_idx]

        safe_mask = margin_mask & abs_mask
        return valid_idx, closest_class, closest_dist, class_dists, safe_mask

    def spatial_sample(self, valid_idx, closest_class, class_dists,
                       safe_mask, target_per_class: int = 500,
                       min_dist_pixels: int = 15, min_patch_size: int = 5):
        """空间约束采样：每个类采样 target_per_class 个点"""
        all_selected = []
        for c in self.classes:
            c_mask = (closest_class == c) & safe_mask
            candidates = np.where(c_mask)[0]
            if len(candidates) < min_patch_size:
                continue

            # 最小斑块过滤
            mask_2d = np.zeros((self.rows, self.cols), dtype=bool)
            global_idx = valid_idx[candidates]
            cr, cc = np.unravel_index(global_idx, (self.rows, self.cols))
            mask_2d[cr, cc] = True
            labeled, n_feat = ndimage.label(mask_2d, structure=np.ones((3, 3), dtype=int))
            patch_sizes = ndimage.sum(mask_2d, labeled, range(n_feat + 1))
            valid_patches = np.where(patch_sizes >= min_patch_size)[0]
            homo_mask = np.isin(labeled, valid_patches)
            homo_1d = homo_mask.flatten()[valid_idx]
            final_mask = c_mask & homo_1d
            candidates = np.where(final_mask)[0]
            if len(candidates) < min_patch_size:
                continue

            # MD 分层采样：分为4层，每层等量抽取（论文方法）
            c_dists = class_dists[candidates, int(c)]
            n_strata = 4
            strata_per_class = max(1, target_per_class // n_strata)
            # 按 MD 分位数分桶
            strata_bins = np.percentile(c_dists, np.linspace(0, 100, n_strata + 1))
            strata_bins[-1] += 1e-8  # 确保最后一层包含边界值
            
            selected = []
            min_dist_sq = min_dist_pixels ** 2
            for si in range(n_strata):
                s_mask = (c_dists >= strata_bins[si]) & (c_dists < strata_bins[si + 1])
                s_cand = candidates[s_mask]
                s_dists = c_dists[s_mask]
                if len(s_cand) == 0:
                    continue
                # 层内按 MD 升序（最近的优先，确保层内也取最干净的）
                s_order = np.argsort(s_dists)
                s_idx = s_cand[s_order]; s_d = s_dists[s_order]
                g_idx = valid_idx[s_idx]
                rs, cs = np.unravel_index(g_idx, (self.rows, self.cols))
                s_target = min(strata_per_class, len(s_idx))
                taken = 0
                for r, col, dist in zip(rs, cs, s_d):
                    if taken >= s_target:
                        break
                    if not selected:
                        selected.append((r, col, int(c), float(dist)))
                        taken += 1
                    elif np.all((np.array([[s[0], s[1]] for s in selected])[:, 0] - r) ** 2 +
                                (np.array([[s[0], s[1]] for s in selected])[:, 1] - col) ** 2 >= min_dist_sq):
                        selected.append((r, col, int(c), float(dist)))
                        taken += 1
            all_selected.extend(selected)

        return all_selected  # [(row, col, class, dist), ...]
