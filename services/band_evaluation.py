"""
波段组合评价服务 - OIF & J-M 距离穷举寻优
对应 notebook 3-1: 全局特征穷举寻优引擎
"""

import numpy as np
import pandas as pd
import itertools
from scipy.linalg import pinv
from sklearn.covariance import LedoitWolf
import warnings

warnings.filterwarnings("ignore")


class BandEvaluator:
    """使用 OIF + J-M Distance 评价所有波段组合 (支持任意 combo_size)"""

    def __init__(self, X_spec: np.ndarray, X_tex: np.ndarray, y: np.ndarray,
                 band_names: list = None):
        self.X_spec = X_spec
        self.X_tex = X_tex
        self.y = y
        self.n_bands = X_spec.shape[1]
        self.band_names = band_names or [f"B{i+1}" for i in range(self.n_bands)]
        self.classes = np.unique(y)
        self.class_pairs = list(itertools.combinations(self.classes, 2))
        self.results_df = None

    # ---------------- J-M 距离计算 ----------------
    @staticmethod
    def calculate_jm_distance(mu1, cov1, mu2, cov2) -> float:
        diff = mu1 - mu2
        cov_pool = (cov1 + cov2) / 2.0
        inv_cov_pool = pinv(cov_pool)
        _, logdet_pool = np.linalg.slogdet(cov_pool)
        _, logdet1 = np.linalg.slogdet(cov1)
        _, logdet2 = np.linalg.slogdet(cov2)
        term1 = 0.125 * np.dot(diff.T, np.dot(inv_cov_pool, diff))
        term2 = 0.5 * (logdet_pool - 0.5 * (logdet1 + logdet2))
        B = term1 + term2
        return 2.0 * (1.0 - np.exp(-B))

    def get_average_jm(self, X: np.ndarray) -> float:
        """平均 J-M 距离 (所有类对均值)"""
        jm_total, vv = 0.0, 0
        for c1, c2 in self.class_pairs:
            X1, X2 = X[self.y == c1], X[self.y == c2]
            if len(X1) < 5 or len(X2) < 5:
                continue
            lw1 = LedoitWolf().fit(X1)
            lw2 = LedoitWolf().fit(X2)
            jm_total += self.calculate_jm_distance(
                np.mean(X1, axis=0), lw1.covariance_,
                np.mean(X2, axis=0), lw2.covariance_,
            )
            vv += 1
        return jm_total / vv if vv > 0 else 0.0

    # ---------------- 辅助：评估单个组合 (泛化版) ----------------
    def _eval_one(self, combo, stds, corr_matrix, target_tuple):
        cb = list(combo)
        n = len(cb)
        # OIF = sum(stds) / sum(pairwise |corr|)
        sum_stds = sum(stds[b] for b in cb)
        sum_corr = sum(corr_matrix[cb[a], cb[b]]
                       for a in range(n) for b in range(a + 1, n))
        oif_val = sum_stds / (sum_corr + 1e-8)
        # 3D 光谱 / 6D 光谱+纹理
        X_3D = self.X_spec[:, cb]
        jm_3d = self.get_average_jm(X_3D)
        X_6D = np.hstack([X_3D, self.X_tex[:, cb]])
        jm_6d = self.get_average_jm(X_6D)
        name = "-".join(self.band_names[b] for b in combo)
        idx_str = ",".join(str(b + 1) for b in combo)
        return {
            "Band_Combination": name,
            "Band_Indices": idx_str,
            "OIF_Score": round(oif_val, 4),
            "JM_3D_Spectral": round(jm_3d, 4),
            "JM_6D_SpectralTexture": round(jm_6d, 4),
            "JM_Improvement": round(jm_6d - jm_3d, 4),
            "Is_Target": bool(combo == target_tuple) if target_tuple else False,
        }

    # ---------------- 穷举评价 ----------------
    def evaluate_all(self, combo_size: int = 3,
                     target_indices: list = None) -> pd.DataFrame:
        """穷举所有 combo_size 波段组合"""
        stds = np.std(self.X_spec, axis=0)
        corr_matrix = np.abs(np.corrcoef(self.X_spec, rowvar=False))
        target_tuple = tuple(sorted(target_indices)) if target_indices else None

        results = []
        for combo in itertools.combinations(range(self.n_bands), combo_size):
            results.append(self._eval_one(combo, stds, corr_matrix, target_tuple))

        self.results_df = pd.DataFrame(results).sort_values(
            "OIF_Score", ascending=False
        ).reset_index(drop=True)
        self.results_df.insert(0, "Rank", range(1, len(self.results_df) + 1))
        return self.results_df

    def evaluate_all_with_progress(self, combo_size: int = 3,
                                    target_indices: list = None,
                                    progress_callback=None) -> pd.DataFrame:
        """与 evaluate_all 相同，带进度回调"""
        combos_list = list(itertools.combinations(range(self.n_bands), combo_size))
        total = len(combos_list)
        stds = np.std(self.X_spec, axis=0)
        corr_matrix = np.abs(np.corrcoef(self.X_spec, rowvar=False))
        target_tuple = tuple(sorted(target_indices)) if target_indices else None

        results = []
        for idx, combo in enumerate(combos_list):
            if progress_callback and idx % 10 == 0:
                progress_callback(idx + 1, total, f"评价 {idx+1}/{total} 组合")
            results.append(self._eval_one(combo, stds, corr_matrix, target_tuple))

        self.results_df = pd.DataFrame(results).sort_values(
            "OIF_Score", ascending=False
        ).reset_index(drop=True)
        self.results_df.insert(0, "Rank", range(1, len(self.results_df) + 1))
        return self.results_df

    # ---------------- 成对 J-M 对比 ----------------
    def get_pairwise_jm(self, indices_3d: list, indices_6d: list = None,
                        label_names: dict = None) -> pd.DataFrame:
        """计算指定波段组合的成对类间 J-M 距离"""
        indices_6d = indices_6d or indices_3d
        X_3D = self.X_spec[:, indices_3d]
        X_6D = np.hstack([self.X_spec[:, indices_6d], self.X_tex[:, indices_6d]])

        rows = []
        for c1, c2 in self.class_pairs:
            name1 = label_names.get(c1, str(c1)) if label_names else str(c1)
            name2 = label_names.get(c2, str(c2)) if label_names else str(c2)

            X1, X2 = X_3D[self.y == c1], X_3D[self.y == c2]
            if len(X1) >= 5 and len(X2) >= 5:
                lw1, lw2 = LedoitWolf().fit(X1), LedoitWolf().fit(X2)
                jm3 = self.calculate_jm_distance(np.mean(X1, axis=0), lw1.covariance_,
                                                 np.mean(X2, axis=0), lw2.covariance_)
            else:
                jm3 = np.nan

            X1, X2 = X_6D[self.y == c1], X_6D[self.y == c2]
            if len(X1) >= 5 and len(X2) >= 5:
                lw1, lw2 = LedoitWolf().fit(X1), LedoitWolf().fit(X2)
                jm6 = self.calculate_jm_distance(np.mean(X1, axis=0), lw1.covariance_,
                                                 np.mean(X2, axis=0), lw2.covariance_)
            else:
                jm6 = np.nan

            rows.append({
                "Class_Pair": f"{name1} vs {name2}",
                "JM_3D": round(jm3, 4) if not np.isnan(jm3) else None,
                "JM_6D": round(jm6, 4) if not np.isnan(jm6) else None,
            })

        return pd.DataFrame(rows)

    def get_top_combinations(self, n: int = 5, by: str = "OIF_Score") -> list:
        """获取 Top-N 组合"""
        if self.results_df is None:
            return []
        return self.results_df.nlargest(n, by)[
            ["Rank", "Band_Combination", "Band_Indices",
             "OIF_Score", "JM_3D_Spectral", "JM_6D_SpectralTexture"]
        ].to_dict(orient="records")
