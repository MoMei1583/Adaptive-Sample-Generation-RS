"""
样本自动生成服务 - 马氏距离空间抽样
对应 notebook 3-3: 极速空间抽样 (Stage 2)
"""

import numpy as np
import geopandas as gpd
import rasterio
from scipy.spatial.distance import mahalanobis
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, cohen_kappa_score
from sklearn.ensemble import RandomForestClassifier
import warnings

warnings.filterwarnings("ignore")


class SampleGenerator:
    """基于马氏距离的自动样本生成器"""

    def __init__(self, X: np.ndarray, y: np.ndarray,
                 raster_path: str = None,
                 band_names: list = None):
        self.X = X
        self.y = y
        self.raster_path = raster_path
        self.band_names = band_names or [f"B{i+1}" for i in range(X.shape[1])]
        self.classes = np.unique(y)
        self.n_classes = len(self.classes)
        self.class_stats = {}
        for c in self.classes:
            Xc = X[y == c]
            if len(Xc) >= 5:
                mean = np.mean(Xc, axis=0)
                cov = np.cov(Xc, rowvar=False)
                cov_reg = cov + np.eye(cov.shape[0]) * 1e-6
                try:
                    inv_cov = np.linalg.inv(cov_reg)
                except np.linalg.LinAlgError:
                    inv_cov = np.linalg.pinv(cov_reg)
                self.class_stats[c] = {"mean": mean, "cov": cov_reg, "inv_cov": inv_cov}
            else:
                self.class_stats[c] = None

    def mahalanobis_distance(self, x: np.ndarray, class_id: int) -> float:
        stats = self.class_stats.get(class_id)
        if stats is None:
            return np.inf
        return mahalanobis(x, stats["mean"], stats["inv_cov"])

    def generate(self, n_per_class: int = 500,
                 train_pool_ratio: float = 0.30,
                 random_state: int = 42,
                 perturbation_scale: float = 1.0,
                 mahalanobis_threshold_sigma: float = 2.5,
                 pool_strategy: str = "random") -> dict:
        """
        主生成方法

        Parameters:
        - n_per_class: 每类生成多少个样本
        - train_pool_ratio: 从人工样本池中使用多大比例作为种子
        - random_state: 随机种子
        - perturbation_scale: 高斯扰动协方差缩放 (0.1~1.0, 越小越保守)
        - mahalanobis_threshold_sigma: 马氏距离接受阈值 (sigma 倍数, 越大越宽松)
        - pool_strategy: 种子选择策略 "random" | "stratified"
        """
        rng = np.random.RandomState(random_state)
        generated_X, generated_y, info = [], [], []

        for c in self.classes:
            Xc = self.X[self.y == c]
            n_real = len(Xc)
            if n_real < 5:
                info.append({"class": int(c), "n_real": n_real, "n_gen": 0,
                             "n_seed": 0, "warning": "样本太少"})
                continue

            stats = self.class_stats[c]
            n_seeds = max(1, int(n_real * train_pool_ratio))

            if pool_strategy == "stratified" and n_seeds >= 3:
                # 分层抽样：按距离分桶均匀取种
                md_all = np.array([self.mahalanobis_distance(x, c) for x in Xc])
                bins = np.percentile(md_all, np.linspace(0, 100, n_seeds + 1))
                seed_indices = []
                for bi in range(n_seeds):
                    mask = (md_all >= bins[bi]) & (md_all < bins[bi + 1])
                    pool = np.where(mask)[0]
                    if len(pool) > 0:
                        seed_indices.append(rng.choice(pool))
                seed_indices = np.array(seed_indices[:n_seeds])
            else:
                seed_indices = rng.choice(n_real, size=n_seeds, replace=False)

            seeds = Xc[seed_indices]
            md_vals = np.array([self.mahalanobis_distance(s, c) for s in seeds])
            md_mean, md_std = np.mean(md_vals), np.std(md_vals)

            gen_points = []
            total_attempts = 0
            max_attempts = n_per_class * 20

            while len(gen_points) < n_per_class and total_attempts < max_attempts:
                total_attempts += 1
                seed = seeds[rng.randint(0, n_seeds)]
                perturbation = rng.multivariate_normal(
                    np.zeros(self.X.shape[1]),
                    stats["cov"] * perturbation_scale,
                )
                candidate = seed + perturbation
                md = self.mahalanobis_distance(candidate, c)
                if md < md_mean + mahalanobis_threshold_sigma * md_std:
                    gen_points.append(candidate)

            gen_points = np.array(gen_points) if gen_points else np.empty((0, self.X.shape[1]))
            generated_X.append(gen_points)
            generated_y.append(np.full(len(gen_points), c))
            info.append({
                "class": int(c), "n_real": n_real, "n_seed": n_seeds,
                "n_gen": len(gen_points),
                "acceptance_rate": round(len(gen_points) / max(1, total_attempts), 4),
                "mahalanobis_mean": round(float(md_mean), 4),
                "mahalanobis_std": round(float(md_std), 4),
            })

        gen_X = np.vstack(generated_X) if generated_X else np.empty((0, self.X.shape[1]))
        gen_y = np.concatenate(generated_y) if generated_y else np.array([], dtype=int)

        # ── 检索精度评估 ──
        retrieval = self._retrieval_eval(gen_X, gen_y)

        return {
            "n_total_generated": len(gen_X),
            "per_class": info,
            "X": gen_X, "y": gen_y,
            "retrieval": retrieval,
        }

    def generate_with_progress(self, n_per_class: int = 500,
                                train_pool_ratio: float = 0.30,
                                random_state: int = 42,
                                perturbation_scale: float = 1.0,
                                mahalanobis_threshold_sigma: float = 2.5,
                                pool_strategy: str = "random",
                                progress_callback=None) -> dict:
        """与 generate 相同，带进度回调"""
        rng = np.random.RandomState(random_state)
        generated_X, generated_y, info = [], [], []

        for ci, c in enumerate(self.classes):
            if progress_callback:
                progress_callback(ci + 1, len(self.classes),
                                  f"生成类别 {ci+1}/{len(self.classes)}")

            Xc = self.X[self.y == c]
            n_real = len(Xc)
            if n_real < 5:
                info.append({"class": int(c), "n_real": n_real, "n_gen": 0,
                             "n_seed": 0, "warning": "样本太少"})
                continue

            stats = self.class_stats[c]
            n_seeds = max(1, int(n_real * train_pool_ratio))
            if pool_strategy == "stratified" and n_seeds >= 3:
                md_all = np.array([self.mahalanobis_distance(x, c) for x in Xc])
                bins = np.percentile(md_all, np.linspace(0, 100, n_seeds + 1))
                seed_indices = []
                for bi in range(n_seeds):
                    mask = (md_all >= bins[bi]) & (md_all < bins[bi + 1])
                    pool = np.where(mask)[0]
                    if len(pool) > 0:
                        seed_indices.append(rng.choice(pool))
                seed_indices = np.array(seed_indices[:n_seeds])
            else:
                seed_indices = rng.choice(n_real, size=n_seeds, replace=False)

            seeds = Xc[seed_indices]
            md_vals = np.array([self.mahalanobis_distance(s, c) for s in seeds])
            md_mean, md_std = np.mean(md_vals), np.std(md_vals)

            gen_points = []
            total_attempts = 0
            while len(gen_points) < n_per_class and total_attempts < n_per_class * 20:
                total_attempts += 1
                seed = seeds[rng.randint(0, n_seeds)]
                perturbation = rng.multivariate_normal(
                    np.zeros(self.X.shape[1]), stats["cov"] * perturbation_scale)
                candidate = seed + perturbation
                md = self.mahalanobis_distance(candidate, c)
                if md < md_mean + mahalanobis_threshold_sigma * md_std:
                    gen_points.append(candidate)

            gen_points = np.array(gen_points) if gen_points else np.empty((0, self.X.shape[1]))
            generated_X.append(gen_points)
            generated_y.append(np.full(len(gen_points), c))
            info.append({
                "class": int(c), "n_real": n_real, "n_seed": n_seeds,
                "n_gen": len(gen_points),
                "acceptance_rate": round(len(gen_points) / max(1, total_attempts), 4),
                "mahalanobis_mean": round(float(md_mean), 4),
                "mahalanobis_std": round(float(md_std), 4),
            })

        gen_X = np.vstack(generated_X) if generated_X else np.empty((0, self.X.shape[1]))
        gen_y = np.concatenate(generated_y) if generated_y else np.array([], dtype=int)

        retrieval = self._retrieval_eval(gen_X, gen_y)
        return {
            "n_total_generated": len(gen_X), "per_class": info,
            "X": gen_X, "y": gen_y, "retrieval": retrieval,
        }

    # ── 检索精度评估 ──
    def _retrieval_eval(self, gen_X: np.ndarray, gen_y: np.ndarray) -> dict:
        """用真实样本做小分类器，测生成样本的检索精度"""
        if len(gen_X) < 10 or len(self.X) < 10:
            return None
        try:
            # 真实数据拆分：训练 / 测试
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=0.3, random_state=42, stratify=self.y
            )
            clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            clf.fit(X_train, y_train)
            # 真实测试集精度
            real_pred = clf.predict(X_test)
            real_acc = float(accuracy_score(y_test, real_pred))
            real_kappa = float(cohen_kappa_score(y_test, real_pred))
            # 生成样本检索精度
            gen_pred = clf.predict(gen_X)
            cm = confusion_matrix(gen_y, gen_pred)
            gen_acc = float(accuracy_score(gen_y, gen_pred))
            gen_kappa = float(cohen_kappa_score(gen_y, gen_pred))
            return {
                "real_OA": round(real_acc, 4), "real_Kappa": round(real_kappa, 4),
                "gen_OA": round(gen_acc, 4), "gen_Kappa": round(gen_kappa, 4),
                "confusion_matrix": cm.tolist(),
                "class_labels": sorted(self.classes.astype(int).tolist()),
            }
        except Exception:
            return None

    @staticmethod
    def split_train_test(X, y, test_size: float = 0.30, random_state: int = 42):
        return train_test_split(
            range(len(y)), test_size=test_size,
            random_state=random_state, stratify=y,
        )
