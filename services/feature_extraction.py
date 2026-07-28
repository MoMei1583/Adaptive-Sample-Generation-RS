"""
特征提取服务 - 从遥感影像和样本点提取光谱+纹理特征
对应 notebook 3-1 Cell 1 和 3-3 Stage 1
"""

import numpy as np
import geopandas as gpd
import rasterio
from scipy import ndimage
import warnings

warnings.filterwarnings("ignore")


class FeatureExtractor:
    """从 Sentinel-2 / 多波段遥感影像中提取样点特征"""

    S2_MAPPING = {
        "B1": "Aerosols", "B2": "Blue", "B3": "Green", "B4": "Red",
        "B5": "RE1", "B6": "RE2", "B7": "RE3", "B8": "NIR",
        "B8A": "RE4", "B9": "Water-vapor", "B11": "SWIR1", "B12": "SWIR2",
    }

    def __init__(self, raster_path: str, sample_path: str, label_col: str = "class",
                 texture_window: int = 3):
        self.raster_path = raster_path
        self.sample_path = sample_path
        self.label_col = label_col
        self.texture_window = texture_window
        self.gdf = None
        self.src = None
        self.total_bands = 0
        self.band_names = []
        self.X_spec = None
        self.X_tex = None
        self.y = None
        self.valid_mask = None

    @staticmethod
    def calc_local_std(data_band: np.ndarray, size: int) -> np.ndarray:
        data_band_float = data_band.astype(np.float64)
        invalid_mask = ~np.isfinite(data_band_float)
        data_band_float[invalid_mask] = 0.0
        local_mean = ndimage.uniform_filter(data_band_float, size=size)
        local_sqr_mean = ndimage.uniform_filter(data_band_float ** 2, size=size)
        local_var = np.clip(local_sqr_mean - local_mean ** 2, 0, None)
        std_result = np.sqrt(local_var)
        std_result[invalid_mask] = np.nan
        return std_result

    @classmethod
    def get_band_physical_name(cls, band_name: str) -> str:
        return cls.S2_MAPPING.get(band_name, band_name)

    def _read_shp(self, path):
        """读取 shapefile，自动探测中文编码"""
        for enc in ['utf-8', 'gbk', 'gb2312', 'gb18030']:
            try:
                gdf = gpd.read_file(path, encoding=enc)
                if len(gdf.columns) > 1:
                    return gdf
            except Exception:
                continue
        return gpd.read_file(path)

    # ---------------- 加载样本 ----------------
    def load_samples(self) -> dict:
        import fiona
        with fiona.Env(SHAPE_RESTORE_SHX="YES"):
            self.gdf = self._read_shp(self.sample_path)
        if self.label_col not in self.gdf.columns:
            for col in self.gdf.columns:
                if self.gdf[col].dtype in ("int64", "int32", "float64") and 2 <= self.gdf[col].nunique() <= 50:
                    self.label_col = col
                    break
            else:
                for col in self.gdf.columns:
                    if 2 <= self.gdf[col].nunique() <= 50:
                        self.label_col = col
                        break
                else:
                    self.label_col = self.gdf.columns[0]
        labels = self.gdf[self.label_col].value_counts().to_dict()
        return {
            "total": len(self.gdf),
            "crs": str(self.gdf.crs) if hasattr(self.gdf, 'crs') else "unknown",
            "classes": labels,
            "label_col": self.label_col,
        }

    # ---------------- 特征提取 ----------------
    def extract(self, max_bands: int = None) -> dict:
        if self.gdf is None:
            self.gdf = self._read_shp(self.sample_path)
        self.src = rasterio.open(self.raster_path)
        try:
            if hasattr(self.gdf, 'crs') and self.gdf.crs and self.gdf.crs != self.src.crs:
                self.gdf = self.gdf.to_crs(self.src.crs)
            max_bands = max_bands or self.src.count
            self.total_bands = min(self.src.count, max_bands)
            desc = self.src.descriptions or ('',) * self.src.count
            self.band_names = []
            for i in range(self.total_bands):
                d = desc[i].strip() if i < len(desc) and desc[i] else ''
                self.band_names.append(d if d else f'B{i+1}')
            n_samples = len(self.gdf)
            X_spec = np.zeros((n_samples, self.total_bands))
            X_tex = np.zeros((n_samples, self.total_bands))
            for i in range(self.total_bands):
                band_data = self.src.read(i + 1)
                tex_data = self.calc_local_std(band_data, self.texture_window)
                for j, geom in enumerate(self.gdf.geometry):
                    try:
                        r, c = self.src.index(geom.centroid.x, geom.centroid.y)
                        X_spec[j, i] = band_data[r, c]
                        X_tex[j, i] = tex_data[r, c]
                    except IndexError:
                        X_spec[j, i] = np.nan
                        X_tex[j, i] = np.nan
                del band_data, tex_data
            self.valid_mask = ~np.isnan(X_spec).any(axis=1) & ~np.isnan(X_tex).any(axis=1)
            self.X_spec = X_spec[self.valid_mask]
            self.X_tex = X_tex[self.valid_mask]
            self.y = self.gdf[self.label_col].values.astype(int)[self.valid_mask]
            band_physical = self.band_names
            return {
                "total_samples": int(n_samples),
                "valid_samples": int(self.valid_mask.sum()),
                "removed": int((~self.valid_mask).sum()),
                "total_bands": self.total_bands,
                "band_names": self.band_names,
                "band_physical_names": band_physical,
                "classes": sorted(np.unique(self.y).tolist()),
                "spec_shape": list(self.X_spec.shape),
                "tex_shape": list(self.X_tex.shape),
            }
        finally:
            if self.src is not None:
                self.src.close()

    def extract_with_progress(self, max_bands: int = None, progress_callback=None) -> dict:
        if self.gdf is None:
            self.gdf = self._read_shp(self.sample_path)
        self.src = rasterio.open(self.raster_path)
        try:
            if hasattr(self.gdf, 'crs') and self.gdf.crs and self.gdf.crs != self.src.crs:
                self.gdf = self.gdf.to_crs(self.src.crs)
            max_bands = max_bands or self.src.count
            self.total_bands = min(self.src.count, max_bands)
            desc = self.src.descriptions or ('',) * self.src.count
            self.band_names = []
            for i in range(self.total_bands):
                d = desc[i].strip() if i < len(desc) and desc[i] else ''
                self.band_names.append(d if d else f'B{i+1}')
            n_samples = len(self.gdf)
            X_spec = np.zeros((n_samples, self.total_bands))
            X_tex = np.zeros((n_samples, self.total_bands))
            for i in range(self.total_bands):
                if progress_callback:
                    progress_callback(i + 1, self.total_bands, f"提取波段 {i+1}/{self.total_bands}")
                band_data = self.src.read(i + 1)
                tex_data = self.calc_local_std(band_data, self.texture_window)
                for j, geom in enumerate(self.gdf.geometry):
                    try:
                        r, c = self.src.index(geom.centroid.x, geom.centroid.y)
                        X_spec[j, i] = band_data[r, c]
                        X_tex[j, i] = tex_data[r, c]
                    except IndexError:
                        X_spec[j, i] = np.nan
                        X_tex[j, i] = np.nan
                del band_data, tex_data
            self.valid_mask = ~np.isnan(X_spec).any(axis=1) & ~np.isnan(X_tex).any(axis=1)
            self.X_spec = X_spec[self.valid_mask]
            self.X_tex = X_tex[self.valid_mask]
            self.y = self.gdf[self.label_col].values.astype(int)[self.valid_mask]
            band_physical = self.band_names
            return {
                "total_samples": int(n_samples),
                "valid_samples": int(self.valid_mask.sum()),
                "removed": int((~self.valid_mask).sum()),
                "total_bands": self.total_bands,
                "band_names": self.band_names,
                "band_physical_names": band_physical,
                "classes": sorted(np.unique(self.y).tolist()),
                "spec_shape": list(self.X_spec.shape),
                "tex_shape": list(self.X_tex.shape),
            }
        finally:
            if self.src is not None:
                self.src.close()

    def close(self):
        if self.src is not None:
            self.src.close()
