"""
Flask 主应用 - 遥感样本自动生成策略 Web 平台
"""

import os
import json, time, traceback, uuid, zipfile, shutil, csv, io, tempfile, re, base64
import tkinter as tk
from tkinter import filedialog
import numpy as np, pandas as pd
from flask import Flask, render_template, request, jsonify, session, send_file, Response
from werkzeug.utils import secure_filename
import rasterio
import geopandas as gpd

from services.feature_extraction import FeatureExtractor
from services.band_evaluation import BandEvaluator
from services.sample_generation import SampleGenerator
from services.modeling import ModelTrainer, train_rf_single
from services.visualization import Visualizer

app = Flask(__name__)
app.secret_key = "rs_sample_gen_2025"
# 2GB 上传限制
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# 多用户会话
SESSIONS = {}
PROGRESS = {}  # {sid: {step, current, total, message}}


def _get_state():
    sid = session.get("sid") or str(uuid.uuid4())
    session["sid"] = sid
    if sid not in SESSIONS:
        SESSIONS[sid] = {"_ts": time.time()}
    return SESSIONS[sid]


def _set_progress(sid, step, current, total, message=""):
    PROGRESS[sid] = {"step": step, "current": current, "total": total, "message": message}


def _clean_state():
    now = time.time()
    for k in list(SESSIONS):
        if now - SESSIONS[k].get("_ts", now) > 7200:
            del SESSIONS[k]
    for k in list(PROGRESS):
        if k not in SESSIONS:
            del PROGRESS[k]


def make_response(ok: bool, **kwargs):
    return jsonify({"ok": ok, **kwargs})


# ============ 原生系统弹窗 API ============
@app.route("/api/utils/select_file")
def api_select_file():
    ext = request.args.get("ext", "")
    root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
    ft = [("All Files", "*.*")]
    if ext == "csv": ft = [("CSV Files", "*.csv")]
    elif ext == "tif": ft = [("GeoTIFF Files", "*.tif;*.tiff")]
    fp = filedialog.askopenfilename(filetypes=ft); root.destroy()
    return jsonify({"ok": True, "path": fp})

@app.route("/api/utils/select_dir")
def api_select_dir():
    root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
    dp = filedialog.askdirectory(); root.destroy()
    return jsonify({"ok": True, "path": dp})


# ============ 页面路由 ============
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/step/<int:n>")
def step(n):
    pages = {1: "step1_extract", 2: "step2_evaluate", 3: "step3_generate",
             4: "step4_model", 5: "step5_visualize"}
    return render_template(f"{pages.get(n, 'index')}.html", step=n)


# ============ 进度轮询 ============
@app.route("/api/progress")
def api_progress():
    sid = session.get("sid")
    if sid and sid in PROGRESS:
        return jsonify(PROGRESS[sid])
    return jsonify({"step": "", "current": 0, "total": 0, "message": ""})


# ============ 预览字段分布 ==========
# @app.route("/api/preview_field", methods=["POST"])
# def api_preview_field():
#     """预览模式：仅读取矢量某个字段的值分布"""
#     try:
#         samples_f = request.files.get("samples")
#         field = request.form.get("preview_field", "")
#         if not samples_f or not field:
#             return make_response(False, error="请上传样本并选择字段")
#         ts = str(int(time.time()))
#         work_dir = app.config["UPLOAD_FOLDER"]
#         sname = secure_filename(samples_f.filename)
#         spath = os.path.join(work_dir, f"field_{ts}_{sname}")
#         samples_f.save(spath)
#         try:
#             import fiona
#             with fiona.Env(SHAPE_RESTORE_SHX="YES"):
#                 # 🚀 优先尝试 utf-8，失败则尝试 gb18030
#                 gdf = None
#                 for enc in ['utf-8', 'gb18030']:
#                     try:
#                         gdf = gpd.read_file(spath, encoding=enc)
#                         break
#                     except Exception:
#                         continue
                
#                 # 如果都失败，回退到默认
#                 if gdf is None:
#                     gdf = gpd.read_file(spath)
#             if field not in gdf.columns:
#                 return make_response(False, error=f"字段 '{field}' 不存在")
#             vc = gdf[field].value_counts().sort_index()
#             dist = [{"value": str(k), "count": int(v)} for k, v in vc.items()]
#             return make_response(True, distribution=dist, field=field, total=len(gdf))
#         finally:
#             try: os.remove(spath)
#             except: pass
#     except Exception as e:
#         return make_response(False, error=str(e))

# ============ 预览字段分布 ==========
@app.route("/api/preview_field", methods=["POST"])
def api_preview_field():
    """预览模式：仅读取矢量某个字段的值分布"""
    try:
        body = request.get_json(silent=True) or {}
        sample_path = body.get("sample_path", "")
        field = body.get("preview_field", request.form.get("preview_field", ""))
        if not field:
            return make_response(False, error="请选择字段")
        if sample_path:
            if not os.path.exists(sample_path):
                return make_response(False, error=f"文件不存在: {sample_path}")
            gdf = gpd.read_file(sample_path)
            if field not in gdf.columns:
                return make_response(False, error=f"字段 '{field}' 不存在")
            vc = gdf[field].value_counts().sort_index()
            dist = [{"value": str(k), "count": int(v)} for k, v in vc.items()]
            return make_response(True, distribution=dist, field=field, total=len(gdf))

        all_sf = request.files.getlist("samples")
        if not all_sf:
            return make_response(False, error="请上传样本或输入路径")

        ts = str(int(time.time()))
        work_dir = app.config["UPLOAD_FOLDER"]
        spath = ""
        saved_files = []

        # 🚀 修复 2：保存所有伴随文件，并动态寻找 .shp 作为读取入口
        for f in all_sf:
            if not f.filename: continue
            fname = secure_filename(f.filename)
            dest = os.path.join(work_dir, f"field_{ts}_{fname}")
            f.save(dest)
            saved_files.append(dest)
            if fname.lower().endswith(".shp") or fname.lower().endswith(".zip"):
                spath = dest
        
        # 极端情况兜底
        if not spath:
            spath = saved_files[0] if saved_files else ""

        try:
            import fiona
            with fiona.Env(SHAPE_RESTORE_SHX="YES"):
                # 🚀 附带防乱码处理
                gdf = None
                for enc in ['utf-8', 'gb18030']:
                    try:
                        gdf = gpd.read_file(spath, encoding=enc)
                        break
                    except Exception:
                        continue
                if gdf is None:
                    gdf = gpd.read_file(spath)
                    
            if field not in gdf.columns:
                return make_response(False, error=f"字段 '{field}' 不存在")
            vc = gdf[field].value_counts().sort_index()
            dist = [{"value": str(k), "count": int(v)} for k, v in vc.items()]
            return make_response(True, distribution=dist, field=field, total=len(gdf))
        finally:
            # 清理刚才保存的所有临时文件
            for fpath in saved_files:
                try: os.remove(fpath)
                except: pass
    except Exception as e:
        traceback.print_exc()
        return make_response(False, error=str(e))

# ============ 完整预览 ============
# ============ 完整预览 ============
@app.route("/api/preview", methods=["POST"])
def api_preview():
    """预览：读取影像元数据和矢量字段"""
    try:
        raster_f = request.files.get("raster")
        samples_f = request.files.get("samples")
        body = request.get_json(silent=True) or {}
        raster_path = body.get("raster_path", "")
        sample_path = body.get("sample_path", "")

        if not raster_f and not samples_f and not raster_path and not sample_path:
            return make_response(False, error="请上传文件或输入路径")
            return make_response(False, error="请上传文件")

        result = {"raster": None, "samples": None}
        session_id = uuid.uuid4().hex

        # ---- 辅助：安全序列化浮点数 (NaN/Inf → None) ----
        def _sf(v):
            try:
                if v is None: return None
                f = float(v)
                if np.isnan(f) or np.isinf(f): return None
                return round(f, 6)
            except: 
                return None

        with tempfile.TemporaryDirectory(dir=app.config["UPLOAD_FOLDER"]) as tmpdir:

            # ==========================================
            #               预览影像逻辑
            # ==========================================
            if raster_f or raster_path:
                if raster_path:
                    rname = os.path.basename(raster_path)
                    rpath = os.path.join(tmpdir, f"raster_{session_id}_{rname}")
                    shutil.copy2(raster_path, rpath)
                else:
                    rname = secure_filename(raster_f.filename)
                    rpath = os.path.join(tmpdir, f"raster_{session_id}_{rname}")
                    raster_f.save(rpath)
                
                try:
                    import rasterio
                    from rasterio.enums import Resampling
                    import numpy as np
                    
                    with rasterio.open(rpath) as src:
                        descs = src.descriptions or tuple([""] * src.count)
                        
                        result["raster"] = {
                            "bands": int(src.count), 
                            "width": int(src.width), 
                            "height": int(src.height),
                            "crs": str(src.crs).strip() if src.crs else "unknown",
                            "dtype": str(src.dtypes[0]) if src.dtypes else "unknown",
                            "nodata": _sf(src.nodata),
                            "bounds": {"left": _sf(src.bounds.left), "bottom": _sf(src.bounds.bottom),
                                       "right": _sf(src.bounds.right), "top": _sf(src.bounds.top)},
                            "filename": rname,
                        }
                        
                        s2_map = {1:"Aerosols", 2:"Blue", 3:"Green", 4:"Red", 5:"RE1", 6:"RE2", 
                                  7:"RE3", 8:"NIR", 9:"WaterVapor", 10:"Cirrus", 11:"SWIR1", 12:"SWIR2"}
                        
                        band_info_list = []
                        
                        for i in range(1, src.count + 1): 
                            idx_0 = i - 1
                            d = descs[idx_0] if idx_0 < len(descs) else None
                            name = str(d).strip() if d else ""
                            if not name:
                                name = s2_map.get(i, f"Band_{i}")
                                
                            tags = src.tags(i)
                            b_min = tags.get('STATISTICS_MINIMUM')
                            b_max = tags.get('STATISTICS_MAXIMUM')
                            
                            # 🚀 优化：极速获取极值
                            if b_min is None or b_max is None:
                                try:
                                    overviews = src.overviews(i)
                                    if overviews:
                                        # 策略 A：利用影像自带的金字塔(Overviews)，读取最低分辨率层，速度极快
                                        ovr_level = overviews[-1]
                                        out_shape = (max(1, src.height // ovr_level), max(1, src.width // ovr_level))
                                        arr = src.read(i, out_shape=out_shape)
                                    else:
                                        # 策略 B：如果没有金字塔，进一步压榨读取分辨率至 256x256 (仅作预览估算，无需 1024)
                                        scale = min(1.0, 256.0 / max(src.width, src.height))
                                        out_shape = (max(1, int(src.height * scale)), max(1, int(src.width * scale)))
                                        arr = src.read(i, out_shape=out_shape, resampling=Resampling.nearest)
                                        
                                    arr = arr.astype(float)
                                    if src.nodata is not None:
                                        arr[arr == src.nodata] = np.nan
                                        
                                    with np.errstate(all='ignore'): 
                                        b_min = np.nanmin(arr)
                                        b_max = np.nanmax(arr)
                                except Exception:
                                    b_min, b_max = None, None
                            
                            band_info_list.append({
                                "index": i,
                                "name": name,
                                "min": _sf(b_min),
                                "max": _sf(b_max)
                            })
                            
                        result["raster"]["band_names"] = [b["name"] for b in band_info_list]
                        result["raster"]["bands_info"] = band_info_list

                except Exception as e:
                    result["raster"] = {"error": f"影像解析失败: {str(e)}"}


            # ==========================================
            #               预览矢量逻辑 (极速版)
            # ==========================================
            if samples_f or sample_path:
                if sample_path:
                    sname = os.path.basename(sample_path)
                    is_zip = sname.lower().endswith(".zip")
                    # 复制 shp 及其伴随文件
                    base = os.path.splitext(sample_path)[0]
                    for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg"]:
                        fp = base + ext
                        if os.path.exists(fp):
                            shutil.copy2(fp, os.path.join(tmpdir, f"{session_id}_{os.path.basename(fp)}"))
                    spath = os.path.join(tmpdir, f"{session_id}_{sname}")
                else:
                    all_sf = request.files.getlist("samples")
                    sname = secure_filename(samples_f.filename)
                    for f in all_sf:
                        fn = secure_filename(f.filename)
                        dest = os.path.join(tmpdir, f"{session_id}_{fn}")
                        f.save(dest)
                        if fn.lower().endswith(".shp") or fn.lower().endswith(".zip"):
                            spath = dest
                
                # Fallback
                if not spath:
                    spath = os.path.join(tmpdir, f"{session_id}_{sname}")

                if is_zip:
                    extract_dir = os.path.join(tmpdir, f"extract_{session_id}")
                    os.makedirs(extract_dir, exist_ok=True)
                    import zipfile
                    with zipfile.ZipFile(spath, "r") as zf: 
                        zf.extractall(extract_dir)
                    
                    valid_exts = (".shp", ".geojson", ".gpkg", ".json")
                    sf = [f for f in os.listdir(extract_dir) if f.lower().endswith(valid_exts)]
                    if sf: 
                        spath = os.path.join(extract_dir, sf[0])

                try:
                    import os as _os
                    import fiona as _fio
                    total_count = 0
                    crs_str = "unknown"
                    geom_type = "Unknown"
                    props = {}
                    encodings = [ 'utf-8','gbk', 'gb2312', 'gb18030']
                    for _enc in encodings:
                        try:
                            with _fio.open(spath, encoding=_enc) as _src:
                                total_count = len(_src)
                                crs_str = str(_src.crs).strip() if _src.crs else "unknown"
                                geom_type = str(_src.schema.get("geometry", "Unknown"))
                                props = {}
                                if total_count > 0:
                                    first = next(iter(_src))
                                    props = first.get('properties', {})
                                if not props:
                                    props = _src.schema.get('properties', {})
                            if props:
                                break
                        except Exception:
                            continue
                    
                    if not props:
                        try:
                            with _fio.open(spath) as _src:
                                total_count = len(_src)
                                crs_str = str(_src.crs).strip() if _src.crs else "unknown"
                                geom_type = str(_src.schema.get("geometry", "Unknown"))
                                if total_count > 0:
                                    first = next(iter(_src))
                                    props = first.get('properties', {})
                                if not props:
                                    props = _src.schema.get('properties', {})
                        except Exception:
                            pass
                    
                    # 🚀 修复2：正确处理 Schema 返回的类型声明
                    if not props:
                        try:
                            with _fio.open(spath) as _src:
                                schema_props = _src.schema.get('properties', {})
                                fields = list(schema_props.keys())
                                dtypes = []
                                for k, v in schema_props.items():
                                    v_str = str(v).lower()
                                    if 'int' in v_str:
                                        dtypes.append("int")
                                    elif 'float' in v_str:
                                        dtypes.append("float")
                                    else:
                                        dtypes.append("str")
                        except Exception:
                            fields = []
                            dtypes = []
                    else:
                        fields = list(props.keys())
                        dtypes = []
                        for k in fields:
                            v = props[k]
                            if isinstance(v, int):
                                dtypes.append("int")
                            elif isinstance(v, float):
                                dtypes.append("float")
                            else:
                                # Fallback 处理包含类型的字符串描述 (如 'int:10')
                                v_str = str(v).lower()
                                if 'int' in v_str:
                                    dtypes.append("int")
                                elif 'float' in v_str:
                                    dtypes.append("float")
                                else:
                                    dtypes.append("str")

                    # 再读一次完整 GeoDataFrame (用于候选计算和提取预览)
                    gdf_meta = None
                    for _enc in ['utf-8', 'gb18030', None]:
                        try:
                            gdf_meta = gpd.read_file(spath, encoding=_enc)
                            if len(gdf_meta.columns) > 1:
                                break
                        except Exception:
                            continue
                    if gdf_meta is None:
                        gdf_meta = gpd.read_file(spath)
                    
                    valid_cols, ncols, tcols, field_details = [], [], [], []
                    
                    for col_name, col_dtype in zip(fields, dtypes):
                        dt_str = str(col_dtype).lower()
                        if 'int' in dt_str:
                            readable_type = 'Integer'
                            ncols.append(col_name)
                        elif 'float' in dt_str:
                            readable_type = 'Float'
                            ncols.append(col_name)
                        elif 'date' in dt_str or 'time' in dt_str:
                            readable_type = 'Date'
                        else:
                            readable_type = 'String'
                            tcols.append(col_name)
                            
                        valid_cols.append(col_name)
                        field_details.append({
                            "name": col_name,
                            "type": readable_type,
                            "raw_type": dt_str
                        })
                    
                    result["samples"] = {
                        "total": total_count, 
                        "crs": crs_str,
                        "geom_type": geom_type,
                        "fields": valid_cols, 
                        "numeric_fields": ncols, 
                        "text_fields": tcols,
                        "field_details": field_details,
                        "filename": sname,
                    }
                    
                    if total_count > 0:
                        cand = []
                        df_sub = gdf_meta.head(2000)
                        for c in (tcols + ncols):
                            if c in df_sub.columns:
                                vc = int(df_sub[c].nunique(dropna=True))
                                if 2 <= vc <= 50:
                                    cand.append({"field": str(c), "unique": vc})
                        result["samples"]["category_candidates"] = cand
                        
                except Exception as e:
                    result["samples"] = {"error": f"矢量解析失败: {str(e)}"}

            # ========================================================
            # ── 当影像+矢量都有时：提取前 10 个点的栅格值预览 (已修复编码) ──
            # ========================================================
            if raster_f and samples_f and result.get("raster") and not result["raster"].get("error") \
                    and result.get("samples") and not result["samples"].get("error"):
                try:
                    rpath2 = os.path.join(tmpdir, f"raster_{session_id}_{rname}")
                    if not os.path.exists(rpath2):
                        raster_f.seek(0); raster_f.save(rpath2)
                    with rasterio.open(rpath2) as src:
                        
                        # 🚀 修复：不再从硬盘错误读取，直接复用上方已经正确解码的 gdf_meta
                        if gdf_meta is not None:
                            gdf_prev = gdf_meta.copy()
                        else:
                            # 极端降级防错
                            gdf_prev = gpd.read_file(spath, encoding='utf-8')
                            
                        if hasattr(gdf_prev, 'crs') and gdf_prev.crs and src.crs and gdf_prev.crs != src.crs:
                            gdf_prev = gdf_prev.to_crs(src.crs)
                        
                        n_show = min(10, len(gdf_prev))
                        n_bands = min(src.count, result["raster"]["bands"])
                        col_names = [result["raster"]["band_names"][i] if i < len(result["raster"]["band_names"]) else f"B{i+1}" for i in range(n_bands)]
                        rows = []
                        for pi in range(n_show):
                            geom = gdf_prev.geometry.iloc[pi]
                            try:
                                rc, cc = src.index(geom.centroid.x, geom.centroid.y)
                                vals = [float(src.read(b+1, window=((rc,rc+1),(cc,cc+1)))[0,0]) for b in range(n_bands)]
                            except Exception:
                                vals = [None] * n_bands
                            row = {"_id": pi + 1}
                            for fn in result["samples"]["fields"][:4]:
                                row[fn] = str(gdf_prev.iloc[pi][fn])[:20]
                            for bi, v in enumerate(vals):
                                row[col_names[bi]] = _sf(v)
                            rows.append(row)
                        result["extracted_preview"] = {
                            "columns": ["_id"] + list(result["samples"]["fields"][:4]) + col_names,
                            "rows": rows, "total_points": len(gdf_prev), "bands_read": n_bands,
                        }
                except Exception as e:
                    result["extracted_preview"] = {"error": str(e)}

        return make_response(True, **result)

    except Exception as e:
        traceback.print_exc()
        return make_response(False, error=str(e))



# ============ 下载导出 ============
@app.route("/api/download/<what>")
def api_download(what):
    """导出数据"""
    st = _get_state()
    sid = session.get("sid")

    if what == "extracted":
        ext = st.get("extractor")
        if ext is None:
            return make_response(False, error="未提取特征")
        # 构建 DataFrame: 光谱 + 纹理 + 标签
        spec_cols = ext.band_names
        tex_cols = [f"{n}_tex" for n in ext.band_names]
        lbl_col = getattr(ext, 'label_col', 'label')
        all_cols = spec_cols + tex_cols + [lbl_col]
        data = np.hstack([ext.X_spec, ext.X_tex, ext.y.reshape(-1, 1)])
        df = pd.DataFrame(data, columns=all_cols)

        # 如果有原始矢量数据，加上经纬度
        if hasattr(ext, "gdf") and ext.gdf is not None:
            try:
                gdf_valid = ext.gdf.iloc[ext.valid_mask].copy()
                if gdf_valid.crs and gdf_valid.crs.to_string() != "EPSG:4326":
                    gdf_valid = gdf_valid.to_crs("EPSG:4326")
                df["lon"] = gdf_valid.geometry.x.values
                df["lat"] = gdf_valid.geometry.y.values
            except Exception:
                pass

        buf = io.BytesIO()
        df.to_csv(buf, index=False, encoding="utf-8-sig")
        buf.seek(0)
        return send_file(buf, mimetype="text/csv", as_attachment=True,
                         download_name="extracted_features.csv")

    elif what == "extracted_shp":
        ext = st.get("extractor")
        if ext is None or ext.gdf is None:
            return make_response(False, error="未提取特征")
        # 构建带特征的 GeoDataFrame
        gdf_out = ext.gdf.iloc[ext.valid_mask].copy()
        for i in range(ext.total_bands):
            nm = ext.band_names[i] if i < len(ext.band_names) else f"B{i+1}"
            gdf_out[nm] = ext.X_spec[:, i]
            gdf_out[f"{nm}_tex"] = ext.X_tex[:, i]
        # 导出为 zipped shapefile
        shp_zip = io.BytesIO()
        with zipfile.ZipFile(shp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            tmp_dir = os.path.join(app.config["UPLOAD_FOLDER"], f"export_{int(time.time())}")
            os.makedirs(tmp_dir, exist_ok=True)
            try:
                shp_base = os.path.join(tmp_dir, "extracted_features.shp")
                gdf_out.to_file(shp_base, encoding="utf-8")
                for fname in os.listdir(tmp_dir):
                    zf.write(os.path.join(tmp_dir, fname), fname)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        shp_zip.seek(0)
        return send_file(shp_zip, mimetype="application/zip", as_attachment=True,
                         download_name="extracted_features_shp.zip")

    elif what == "evaluation":
        records = st.get("eval_results")
        if not records:
            return make_response(False, error="未评价波段")
        df = pd.DataFrame(records)
        buf = io.BytesIO()
        df.to_csv(buf, index=False, encoding="utf-8-sig")
        buf.seek(0)
        return send_file(buf, mimetype="text/csv", as_attachment=True,
                         download_name="band_evaluation.csv")

    elif what == "generated":
        gen = st.get("gen_result")
        if not gen or gen.get("n_total_generated", 0) == 0:
            return make_response(False, error="未生成样本")
        n_feats = gen["X"].shape[1]
        cols = [f"F{i+1}" for i in range(n_feats)] + ["label"]
        data = np.hstack([gen["X"], gen["y"].reshape(-1, 1)])
        df = pd.DataFrame(data, columns=cols)
        buf = io.BytesIO()
        df.to_csv(buf, index=False, encoding="utf-8-sig")
        buf.seek(0)
        return send_file(buf, mimetype="text/csv", as_attachment=True,
                         download_name="generated_samples.csv")

    elif what == "results":
        results = st.get("train_results")
        if not results:
            return make_response(False, error="未训练")
        df = pd.DataFrame(results)
        buf = io.BytesIO()
        df.to_csv(buf, index=False, encoding="utf-8-sig")
        buf.seek(0)
        return send_file(buf, mimetype="text/csv", as_attachment=True,
                         download_name="training_results.csv")

    elif what == "report":
        # 综合报告 JSON
        report = {
            "step1": {"valid_samples": st.get("extract_result", {}).get("valid_samples"),
                       "total_bands": st.get("extract_result", {}).get("total_bands")},
            "step2": {"n_combos": len(st.get("eval_results", []))},
            "step3": {"n_generated": st.get("gen_result", {}).get("n_total_generated")},
            "step4": st.get("train_results"),
        }
        buf = io.BytesIO()
        buf.write(json.dumps(report, indent=2, ensure_ascii=False, default=str).encode("utf-8"))
        buf.seek(0)
        return send_file(buf, mimetype="application/json", as_attachment=True,
                         download_name="pipeline_report.json")

    return make_response(False, error=f"未知导出类型: {what}")


# ============ 数据统计 ============
@app.route("/api/statistics")
def api_statistics():
    """返回各步骤的统计数据用于仪表板"""
    st = _get_state()
    stats = {}

    # Step 1 统计
    ext = st.get("extractor")
    if ext is not None:
        # 类别分布
        unique, counts = np.unique(ext.y, return_counts=True)
        stats["class_distribution"] = [{"class": int(u), "count": int(c)} for u, c in zip(unique, counts)]
        # 每波段统计
        band_stats = []
        for i in range(ext.total_bands):
            col = ext.X_spec[:, i]
            band_stats.append({
                "band": f"B{i+1}",
                "mean": round(float(np.nanmean(col)), 4),
                "std": round(float(np.nanstd(col)), 4),
                "min": round(float(np.nanmin(col)), 4),
                "max": round(float(np.nanmax(col)), 4),
                "p5": round(float(np.percentile(col, 5)), 4),
                "p95": round(float(np.percentile(col, 95)), 4),
            })
        stats["band_statistics"] = band_stats
        # 相关系数矩阵 (取上三角)
        corr = np.corrcoef(ext.X_spec, rowvar=False)
        corr_flat = []
        for i in range(min(ext.total_bands, 14)):
            for j in range(i + 1, min(ext.total_bands, 14)):
                corr_flat.append({"b1": f"B{i+1}", "b2": f"B{j+1}", "r": round(float(corr[i, j]), 4)})
        stats["correlation_top"] = sorted(corr_flat, key=lambda x: -abs(x["r"]))[:30]

        # 分布直方图 (base64)
        stats["chart_class_pie"] = Visualizer.class_pie_chart(unique, counts)

    # Step 2 统计
    eval_records = st.get("eval_results")
    if eval_records:
        df = pd.DataFrame(eval_records)
        stats["eval_summary"] = {
            "n_combos": len(df),
            "oif_max": round(float(df["OIF_Score"].max()), 4),
            "oif_mean": round(float(df["OIF_Score"].mean()), 4),
            "jm6_max": round(float(df["JM_6D_SpectralTexture"].max()), 4),
            "jm6_mean": round(float(df["JM_6D_SpectralTexture"].mean()), 4),
        }
        # OIF / JM 柱状分布数据
        stats["eval_histogram"] = {
            "oif": pd.cut(df["OIF_Score"], bins=15).value_counts().sort_index().reset_index().apply(
                lambda r: {"bin": str(r["index"]), "count": int(r["OIF_Score"])}, axis=1
            ).tolist(),
            "jm6": pd.cut(df["JM_6D_SpectralTexture"], bins=15).value_counts().sort_index().reset_index().apply(
                lambda r: {"bin": str(r["index"]), "count": int(r["JM_6D_SpectralTexture"])}, axis=1
            ).tolist(),
        }

    # Step 3 统计
    gen = st.get("gen_result")
    if gen:
        stats["generation_summary"] = {
            "n_total": gen.get("n_total_generated", 0),
            "per_class": gen.get("per_class", []),
        }

    # Step 4 统计
    train_results = st.get("train_results")
    if train_results:
        stats["training_summary"] = {
            "experiments": len(train_results),
            "best_combined_oa": max(r.get("combined_oa") or 0 for r in train_results),
        }

    return make_response(True, stats=stats)


# ============ Step 1: 上传 + 特征提取 (带进度) ============
# @app.route("/api/upload", methods=["POST"])
# def api_upload():
#     try:
#         raster = request.files.get("raster")
#         samples = request.files.get("samples")
#         if not raster:
#             return make_response(False, error="请上传影像(.tif)")
#         if not samples:
#             return make_response(False, error="请上传样本(.shp 或 .zip)")

#         sid = session.get("sid") or str(uuid.uuid4())
#         session["sid"] = sid
#         _set_progress(sid, "upload", 0, 3, "正在保存文件...")

#         ts = str(int(time.time()))
#         work_dir = app.config["UPLOAD_FOLDER"]

#         # 保存影像
#         rpath = os.path.join(work_dir, f"{ts}_{secure_filename(raster.filename)}")
#         raster.save(rpath)
#         _set_progress(sid, "upload", 1, 3, "影像已保存")

#         # 处理样本 ZIP/附属文件
#         sname = secure_filename(samples.filename)
#         spath = os.path.join(work_dir, f"{ts}_{sname}")
#         samples.save(spath)

#         is_zip = sname.lower().endswith(".zip")
#         if is_zip:
#             extract_dir = os.path.join(work_dir, f"{ts}_shp")
#             os.makedirs(extract_dir, exist_ok=True)
#             with zipfile.ZipFile(spath, "r") as zf:
#                 zf.extractall(extract_dir)
#             shp_files = [f for f in os.listdir(extract_dir) if f.lower().endswith(".shp")]
#             if not shp_files:
#                 return make_response(False, error="ZIP 中未找到 .shp 文件")
#             spath = os.path.join(extract_dir, shp_files[0])
#         else:
#             # 保存所有样本文件 (multiple input 共用 name)
#             all_sf = request.files.getlist("samples")
#             for f in all_sf:
#                 f.save(os.path.join(work_dir, f"{ts}_" + secure_filename(f.filename)))
#         _set_progress(sid, "upload", 2, 3, "矢量已保存")

#         # 参数
#         label_col = request.form.get("label_col", "class")
#         texture_window = int(request.form.get("texture_window", 3))
#         max_bands = request.form.get("max_bands")
#         max_bands = int(max_bands) if max_bands else None

#         # 提取特征（带进度）
#         extractor = FeatureExtractor(rpath, spath, label_col, texture_window)
#         info = extractor.load_samples()
#         result = extractor.extract_with_progress(
#             max_bands=max_bands,
#             progress_callback=lambda cur, tot, msg: _set_progress(sid, "extract", cur, tot, msg),
#         )

#         # 样本检查
#         if result["valid_samples"] < 10:
#             return make_response(False,
#                 error=f"有效样本过少 ({result['valid_samples']}), 至少需要 10 个")

#         class_counts = {}
#         for lbl in extractor.y:
#             class_counts[int(lbl)] = class_counts.get(int(lbl), 0) + 1
#         if min(class_counts.values()) < 3:
#             return make_response(False,
#                 error=f"每类至少 3 个样本, 当前最少仅 {min(class_counts.values())}")

#         st = _get_state()
#         st["_ts"] = time.time()
#         st["extractor"] = extractor
#         st["raster_path"] = rpath
#         st["sample_path"] = spath
#         st["label_col"] = label_col
#         st["extract_result"] = result

#         _set_progress(sid, "done", 1, 1, "特征提取完成")
#         _clean_state()
#         return make_response(True, sample_info=info, extract_result=result)
#     except Exception as e:
#         traceback.print_exc()
#         return make_response(False, error=str(e))

@app.route("/api/upload", methods=["POST"])
def api_upload():
    try:
        raster = request.files.get("raster")
        samples = request.files.get("samples")
        body = request.get_json(silent=True) or {}
        raster_path_body = body.get("raster_path", "")
        sample_path_body = body.get("sample_path", "")
        if not raster and not raster_path_body:
            return make_response(False, error="请上传影像(.tif)")
        if not samples and not sample_path_body:
            return make_response(False, error="请上传样本或输入路径")

        sid = session.get("sid") or str(uuid.uuid4())
        session["sid"] = sid
        _set_progress(sid, "upload", 0, 3, "正在保存文件...")

        ts = str(int(time.time()))
        work_dir = app.config["UPLOAD_FOLDER"]

        # 保存影像
        if raster_path_body:
            rpath = raster_path_body
        else:
            rpath = os.path.join(work_dir, f"{ts}_{secure_filename(raster.filename)}")
            raster.save(rpath)
        _set_progress(sid, "upload", 1, 3, "影像已保存")

        # ==========================================
        #        处理样本 ZIP/附属多文件 (已修复)
        # ==========================================
        if sample_path_body:
            sname = os.path.basename(sample_path_body)
            spath = sample_path_body
            is_zip = sname.lower().endswith(".zip")
        else:
            all_sf = request.files.getlist("samples")
            spath = ""
            is_zip = False

            for f in all_sf:
                if not f.filename: continue
                fname = secure_filename(f.filename)
                dest = os.path.join(work_dir, f"{ts}_{fname}")
                f.save(dest)

                if fname.lower().endswith(".shp") or fname.lower().endswith(".zip"):
                    spath = dest
                    is_zip = fname.lower().endswith(".zip")

            if not spath:
                spath = os.path.join(work_dir, f"{ts}_{secure_filename(all_sf[0].filename)}")
            # 如果没抓取到特征后缀，强制 fallback
            spath = os.path.join(work_dir, f"{ts}_{secure_filename(all_sf[0].filename)}")
            
            if is_zip:
                extract_dir = os.path.join(work_dir, f"{ts}_shp")
                os.makedirs(extract_dir, exist_ok=True)
                with zipfile.ZipFile(spath, "r") as zf:
                    zf.extractall(extract_dir)
                shp_files = [f for f in os.listdir(extract_dir) if f.lower().endswith(".shp")]
            if not shp_files:
                return make_response(False, error="ZIP 中未找到 .shp 文件")
            spath = os.path.join(extract_dir, shp_files[0])
            
        _set_progress(sid, "upload", 2, 3, "矢量已保存")

        # ==========================================

        # 参数
        label_col = request.form.get("label_col", "class")
        texture_window = int(request.form.get("texture_window", 3))
        max_bands = request.form.get("max_bands")
        max_bands = int(max_bands) if max_bands else None

        # 提取特征（带进度）
        extractor = FeatureExtractor(rpath, spath, label_col, texture_window)
        info = extractor.load_samples()
        result = extractor.extract_with_progress(
            max_bands=max_bands,
            progress_callback=lambda cur, tot, msg: _set_progress(sid, "extract", cur, tot, msg),
        )

        # 样本检查
        if result["valid_samples"] < 10:
            return make_response(False,
                error=f"有效样本过少 ({result['valid_samples']}), 至少需要 10 个")

        class_counts = {}
        for lbl in extractor.y:
            class_counts[int(lbl)] = class_counts.get(int(lbl), 0) + 1
        if min(class_counts.values()) < 3:
            return make_response(False,
                error=f"每类至少 3 个样本, 当前最少仅 {min(class_counts.values())}")

        st = _get_state()
        st["_ts"] = time.time()
        st["extractor"] = extractor
        st["raster_path"] = rpath
        st["sample_path"] = spath
        st["label_col"] = label_col
        st["extract_result"] = result

        _set_progress(sid, "done", 1, 1, "特征提取完成")
        _clean_state()
        return make_response(True, sample_info=info, extract_result=result)
    except Exception as e:
        traceback.print_exc()
        return make_response(False, error=str(e))

# ============ Step 2: 加载特征 CSV ============
@app.route("/api/load_features", methods=["POST"])
def api_load_features():
    """上传之前导出的特征 CSV，恢复 Step 1 提取结果，供 Step 2-5 使用"""
    try:
        csv_file = request.files.get("csv")
        body = request.get_json(silent=True) or {}
        csv_path = body.get("path", "")
        if not csv_file and not csv_path:
            return make_response(False, error="请上传CSV文件或输入路径")

        if csv_path:
            if not os.path.exists(csv_path):
                return make_response(False, error=f"文件不存在: {csv_path}")
            df = pd.read_csv(csv_path, encoding="utf-8-sig")
        else:
            df = pd.read_csv(csv_file, encoding="utf-8-sig")

        # 检测 CSV 列：B1, B2, ... 或 Band_5 或物理名
        spec_cols = [c for c in df.columns 
                     if ((re.match(r'^B(and_)?\d+$', c) or c.startswith('B'))
                         and not c.endswith("_tex") and '_tex' not in c)]
        if not spec_cols:
            # 如果没有 B 前缀，尝试按数值列检测
            num_cols = [c for c in df.columns if df[c].dtype in ('float64','int64') 
                       and not c.endswith('_tex') and c.lower() not in ('lon','lat','class','label','x','y')]
            if num_cols and len(num_cols) >= 3:
                spec_cols = num_cols
        tex_cols = [c for c in df.columns if c.startswith("B") and c.endswith("_tex")]
        label_col = None
        for c in ["class", "Class", "CLASS", "label", "Label"]:
            if c in df.columns:
                label_col = c
                break
        if not label_col:
            for c in df.columns:
                if df[c].dtype in ('int64','int32','float64') and 2 <= df[c].nunique() <= 50:
                    label_col = c
                    break
        if not label_col:
            return make_response(False, error="CSV 中未找到 class/label 列")
        if not spec_cols:
            return make_response(False, error="CSV 中未找到波段列 (如 B1, B2...)")

        n_bands = len(spec_cols)
        X_spec = df[spec_cols].values.astype(np.float64)
        X_tex = df[tex_cols].values.astype(np.float64) if tex_cols else np.zeros_like(X_spec)
        y = df[label_col].values.astype(np.int64)

        # 检测 NaN 行
        nan_mask = np.isnan(X_spec).any(axis=1) | np.isnan(X_tex).any(axis=1)
        valid_count = int((~nan_mask).sum())
        total_count = len(y)
        class_counts = {int(c): int((y[~nan_mask] == c).sum()) for c in np.unique(y)}

        if valid_count < 10:
            return make_response(False, error=f"有效样本过少 ({valid_count})，至少需要 10 个")
        if min(class_counts.values()) < 3:
            return make_response(False, error=f"每类至少 3 个样本，当前最少仅 {min(class_counts.values())}")

        # 检测坐标列
        lon_list = None; lat_list = None
        if "lon" in df.columns and "lat" in df.columns:
            lon_list = [float(v) if pd.notna(v) else None for v in df["lon"].values[~nan_mask]]
            lat_list = [float(v) if pd.notna(v) else None for v in df["lat"].values[~nan_mask]]

        # 构建轻量 extractor 镜像
        sid = session.get("sid") or str(uuid.uuid4())
        session["sid"] = sid

        from services.feature_extraction import FeatureExtractor
        # 创建空 shell extractor，手动设置属性
        class ProxyExtractor:
            pass
        ext = ProxyExtractor()
        ext.total_bands = n_bands
        ext.band_names = [c for c in spec_cols]
        ext.X_spec = X_spec[~nan_mask]
        ext.X_tex = X_tex[~nan_mask]
        ext.y = y[~nan_mask]
        ext.valid_mask = ~nan_mask

        st = _get_state()
        st["_ts"] = time.time()
        st["extractor"] = ext
        st["sample_lons"] = lon_list
        st["sample_lats"] = lat_list
        st["extract_result"] = {
            "total_samples": total_count,
            "valid_samples": valid_count,
            "removed": total_count - valid_count,
            "total_bands": n_bands,
            "band_names": spec_cols,
            "band_physical_names": spec_cols,
            "classes": sorted([int(c) for c in np.unique(y)]),
            "label_col": label_col,
        }

        return make_response(True,
            message=f"成功加载 {valid_count}/{total_count} 有效样本",
            total_bands=n_bands,
            valid_samples=valid_count,
            total_samples=total_count,
            classes=class_counts,
            band_names=spec_cols,
            has_coords=lon_list is not None,
            lons=lon_list,
            lats=lat_list,
            labels=y[~nan_mask].astype(int).tolist() if lon_list else None,
        )
    except Exception as e:
        traceback.print_exc()
        return make_response(False, error=str(e))


# ============ 样本坐标 ============
@app.route("/api/sample_coords")
def api_sample_coords():
    st = _get_state()
    lons = st.get("sample_lons")
    lats = st.get("sample_lats")
    if lons and lats:
        return jsonify({"ok": True, "lons": lons, "lats": lats, "count": len(lons)})
    return jsonify({"ok": False})


# ============ Step 2-3: 样本点 GeoJSON ============
@app.route("/api/sample_geojson")
def api_sample_geojson():
    """返回原始样本点的 GeoJSON (WGS84)，用于 WebGIS 地图展示"""
    try:
        st = _get_state()
        ext = st.get("extractor")
        if ext is None:
            return make_response(False, error="请先加载数据")
        if not hasattr(ext, "gdf") or ext.gdf is None:
            return make_response(False, error="当前数据无地理坐标（请通过 Step1 上传 shp）")

        gdf = ext.gdf.copy()
        # 只保留有效样本
        if hasattr(ext, "valid_mask") and ext.valid_mask is not None:
            gdf = gdf.iloc[ext.valid_mask]
        # 添加标签列
        if ext.y is not None:
            gdf["label"] = ext.y.astype(int)

        # 裁剪列数，减小传输体积
        keep_cols = ["geometry", "label"]
        for c in gdf.columns:
            if c.lower() in ("class", "class_name", "name"):
                keep_cols.append(c)
        gdf = gdf[[c for c in keep_cols if c in gdf.columns]]

        # 重投影到 WGS84
        if hasattr(gdf, 'crs') and gdf.crs and gdf.crs.to_string() != "EPSG:4326":
            gdf = gdf.to_crs("EPSG:4326")
        elif not hasattr(gdf, 'crs') or gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326", allow_override=True)

        geojson_str = gdf.to_json()
        return Response(geojson_str, mimetype="application/json")
    except Exception as e:
        traceback.print_exc()
        return make_response(False, error=str(e))


# ============ Step 2: 波段评价 (带进度) ============
@app.route("/api/evaluate", methods=["POST"])
def api_evaluate():
    try:
        st = _get_state()
        ext = st.get("extractor")
        if ext is None:
            return make_response(False, error="请先加载CSV或完成Step1")

        sid = session.get("sid")
        body = request.get_json(silent=True) or {}
        combo_size = int(body.get("combo_size", 3))

        evaluator = BandEvaluator(ext.X_spec, ext.X_tex, ext.y, ext.band_names)

        df = evaluator.evaluate_all_with_progress(
            combo_size=combo_size,
            progress_callback=lambda cur, tot, msg: _set_progress(sid, "evaluate", cur, tot, msg),
        )

        top5_oif = evaluator.get_top_combinations(5, "OIF_Score")
        top5_jm6 = evaluator.get_top_combinations(5, "JM_6D_SpectralTexture")

        best_idx = top5_oif[0]["Band_Indices"].split(",") if top5_oif else ["0", "1", "2"]
        default_idx = [int(x) - 1 for x in best_idx]
        df_pair = evaluator.get_pairwise_jm(default_idx)

        st["evaluator"] = evaluator
        st["eval_results"] = df.to_dict(orient="records")

        _set_progress(sid, "done", 1, 1, "评价完成")
        return make_response(True,
            total_combos=len(df), top5_oif=top5_oif, top5_jm6=top5_jm6,
            full_results=df.to_dict(orient="records"),
            pairwise=df_pair.to_dict(orient="records"),
        )
    except Exception as e:
        traceback.print_exc()
        return make_response(False, error=str(e))


# ============ Step 3: 样本生成 (带进度) ============
@app.route("/api/generate", methods=["POST"])
def api_generate():
    try:
        st = _get_state()
        ext = st.get("extractor")
        if ext is None:
            return make_response(False, error="请先加载CSV或完成Step1")

        sid = session.get("sid")
        body = request.get_json(silent=True) or {}
        n_per_class = int(body.get("n_per_class", 500))
        train_pool_ratio = float(body.get("train_pool_ratio", 0.30))
        perturbation_scale = float(body.get("perturbation_scale", 1.0))
        md_std_multiplier = float(body.get("md_std_multiplier", body.get("mahalanobis_threshold_sigma", 2.5)))

        X_full = np.hstack([ext.X_spec, ext.X_tex])
        band_names_full = ext.band_names + [f"{b}_tex" for b in ext.band_names]

        gen = SampleGenerator(X_full, ext.y, raster_path=getattr(ext, "raster_path", None),
                              band_names=band_names_full)
        result = gen.generate_with_progress(
            n_per_class=n_per_class, train_pool_ratio=train_pool_ratio,
            perturbation_scale=perturbation_scale,
            mahalanobis_threshold_sigma=md_std_multiplier,
            progress_callback=lambda cur, tot, msg: _set_progress(sid, "generate", cur, tot, msg),
        )

        st["generator"] = gen
        # 补全 gen_result，使 Step4 可直接读取
        n_bands = ext.total_bands
        gen_X = result.get("X", np.zeros((0, n_bands * 2)))
        result["n_bands"] = n_bands
        result["band_names"] = ext.band_names
        result["X_spec"] = gen_X[:, :n_bands] if gen_X.shape[1] >= n_bands else gen_X
        result["X_tex"] = gen_X[:, n_bands:2*n_bands] if gen_X.shape[1] >= 2*n_bands else np.zeros((gen_X.shape[0], n_bands))
        result["y"] = result.get("y", np.array([], dtype=int))
        st["gen_result"] = result

        # PCA 可视化数据
        pca_data = None
        try:
            n_spec = ext.total_bands
            X_orig = ext.X_spec.copy()
            X_gen_spec = result["X"][:, :n_spec] if result["n_total_generated"] > 0 else np.zeros((0, n_spec))
            X_all = np.vstack([X_orig, X_gen_spec]) if X_gen_spec.shape[0] > 0 else X_orig
            X_all = X_all - X_all.mean(axis=0)
            U, S, Vt = np.linalg.svd(X_all, full_matrices=False)
            pca_all = X_all @ Vt[:2].T
            pca_data = {
                "pc1": pca_all[:, 0].tolist(),
                "pc2": pca_all[:, 1].tolist(),
                "n_original": int(len(X_orig)),
                "n_generated": int(len(X_gen_spec)),
                "labels_orig": ext.y.tolist(),
                "labels_gen": result["y"][:len(X_gen_spec)].tolist() if X_gen_spec.shape[0] > 0 else [],
            }
        except Exception:
            pass

        # === Save feature-space generation results to disk ===
        out_dir_feat = os.path.join("outputs", f"feature_{sid[:8]}")
        os.makedirs(out_dir_feat, exist_ok=True)
        csv_ok_feat = False
        try:
            hbands = ext.band_names if hasattr(ext, 'band_names') else [f'B{i+1}' for i in range(n_bands)]
            htc = [f'{c}_tex' for c in hbands]
            with open(os.path.join(out_dir_feat, "Human_Samples.csv"), 'w') as fh:
                fh.write("class," + ",".join(hbands + htc) + "\n")
                for i in range(len(ext.y)):
                    fh.write(f"{int(ext.y[i])}," + ",".join(str(ext.X_spec[i,j]) for j in range(n_bands))
                             + "," + ",".join(str(ext.X_tex[i,j]) for j in range(n_bands)) + "\n")
            gX = result.get("X_spec", result.get("X", np.zeros((0, n_bands))))
            gT = result.get("X_tex", np.zeros((gX.shape[0], n_bands)))
            gy_arr = result.get("y", np.array([], dtype=int))
            with open(os.path.join(out_dir_feat, "Generated_Samples.csv"), 'w') as fh:
                fh.write("class," + ",".join(hbands + htc) + "\n")
                for i in range(len(gy_arr)):
                    fh.write(f"{int(gy_arr[i])}," + ",".join(str(gX[i,j]) for j in range(min(n_bands,gX.shape[1])))
                             + "," + ",".join(str(gT[i,j]) for j in range(min(n_bands,gT.shape[1]))) + "\n")
            csv_ok_feat = True
        except Exception as e:
            print(f"[WARN] Feature-space CSV error: {e}")
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            if pca_data and pca_data["n_generated"] > 0:
                fig, ax = plt.subplots(figsize=(10,8))
                no = pca_data["n_original"]
                for ci in range(len(np.unique(ext.y))):
                    ox=[pca_data["pc1"][j] for j in range(no) if pca_data["labels_orig"][j]==ci]
                    oy=[pca_data["pc2"][j] for j in range(no) if pca_data["labels_orig"][j]==ci]
                    gx=[pca_data["pc1"][no+j] for j in range(pca_data["n_generated"]) if pca_data["labels_gen"][j]==ci]
                    gy=[pca_data["pc2"][no+j] for j in range(pca_data["n_generated"]) if pca_data["labels_gen"][j]==ci]
                    if ox: ax.scatter(ox,oy,s=20,alpha=0.6,label=f'Class {ci} (Human)')
                    if gx: ax.scatter(gx,gy,s=18,marker='^',alpha=0.5,label=f'Class {ci} (Gen)')
                ax.set_title('PCA: Human vs Generated',fontweight='bold');ax.set_xlabel('PC1');ax.set_ylabel('PC2')
                ax.legend(fontsize=8,loc='upper right');fig.tight_layout()
                fig.savefig(os.path.join(out_dir_feat,"PCA_Sample_Distribution.png"),dpi=150);plt.close(fig)
            pc=result.get("per_class",[])
            if pc and any(p.get("distances") for p in pc):
                fig,ax=plt.subplots(figsize=(10,6))
                colors=['#e41a1c','#377eb8','#4daf4a','#984ea3','#ff7f00','#a65628']
                for i,pci in enumerate(pc):
                    ds=pci.get("distances",[])
                    if ds: ax.hist(ds,bins=min(30,max(8,int(np.sqrt(len(ds))))),alpha=0.6,color=colors[i%6],label=f'Class {pci["class"]}')
                ax.set_title('MD Distribution',fontweight='bold')
                ax.set_xlabel('MD');ax.set_ylabel('Count');ax.legend(fontsize=9);fig.tight_layout()
                fig.savefig(os.path.join(out_dir_feat,"MD_Distribution.png"),dpi=150);plt.close(fig)
        except Exception as e:
            print(f"[WARN] Feature-space chart error: {e}")
        result["out_dir"] = out_dir_feat
        result["csv_ok"] = csv_ok_feat
        st["gen_result"] = result

        _set_progress(sid, "done", 1, 1, "样本生成完成")
        return make_response(True,
            n_total_generated=result["n_total_generated"],
            per_class=result["per_class"],
            pca=pca_data,
        )
    except Exception as e:
        traceback.print_exc()
        return make_response(False, error=str(e))


# ============ Step 3: 上传影像 ============
@app.route("/api/upload_raster", methods=["POST"])
def api_upload_raster():
    try:
        r = request.files.get("raster")
        body = request.get_json(silent=True) or {}
        path = body.get("path", "")
        if not r and not path:
            return make_response(False, error="请上传影像或输入路径")
        if path:
            if not os.path.exists(path): return make_response(False, error=f"文件不存在: {path}")
            rpath = path
        else:
            ts = str(int(time.time()))
            rpath = os.path.join(app.config["UPLOAD_FOLDER"], f"{ts}_{secure_filename(r.filename)}")
            r.save(rpath)
        st = _get_state()
        st["raster_path"] = rpath
        ext = st.get("extractor")
        if ext is not None:
            ext.raster_path = rpath
        with rasterio.open(rpath) as src:
            return make_response(True, bands=src.count, width=src.width, height=src.height, crs=str(src.crs))
    except Exception as e:
        traceback.print_exc()
        return make_response(False, error=str(e))


# ============ Step 3.5: 空间采样生成 (带坐标) ============
@app.route("/api/generate_spatial", methods=["POST"])
def api_generate_spatial():
    """基于马氏距离逐像素检索 + 空间采样，产出带坐标的样本"""
    try:
        st = _get_state()
        ext = st.get("extractor")
        if ext is None:
            return make_response(False, error="请先加载数据")
        raster_path = getattr(ext, "raster_path", None) or st.get("raster_path")
        if not raster_path or not os.path.exists(raster_path):
            return make_response(False, error="请先加载影像 (.tif)，或通过 Step1 上传")

        sid = session.get("sid")
        body = request.get_json(silent=True) or {}
        target_per_class = int(body.get("gen_n", body.get("target_per_class", 500)))
        min_dist_pixels = int(body.get("min_dist_pixels", 15))
        min_patch_size = int(body.get("min_patch_size", 5))
        margin_ratio = float(body.get("margin_ratio", 0.85))
        ridge_penalty = float(body.get("ridge_penalty", 0.01))
        bands_idx = body.get("bands_idx", [5, 7, 11])
        texture_window = int(body.get("texture_window", 3))
        use_downgrade = body.get("use_downgrade", False)

        from services.spatial_sample import SpatialSampleGenerator
        from services.feature_extraction import FeatureExtractor
        import rasterio

        with rasterio.open(raster_path) as src:
            img_data = src.read()
            src_crs = src.crs
            src_transform = src.transform
            src_meta = src.meta.copy()

        bands = img_data.shape[0]
        tex_bands = [b - 1 for b in bands_idx]
        std_data = [FeatureExtractor.calc_local_std(img_data[b], texture_window) for b in tex_bands]

        # 只取选定波段的光谱+纹理特征（对齐像元特征维度）
        spec_idx = [b - 1 for b in bands_idx]
        X_spec_sel = ext.X_spec[:, spec_idx]
        X_tex_sel = ext.X_tex[:, spec_idx]
        X_full = np.hstack([X_spec_sel, X_tex_sel])
        y = ext.y.astype(np.int64)

        # 同样只取选定波段的像元数据
        img_sel = img_data[spec_idx]  # (n_sel, rows, cols)

        gen = SpatialSampleGenerator(img_sel, std_data, y, X_full,
                                      band_indices=bands_idx,
                                      texture_window=texture_window)

        _set_progress(sid, "generate", 0, 5, "构建马氏距离模型...")
        class_mult_raw = body.get("class_multipliers", [])
        if isinstance(class_mult_raw, list):
            class_mult = {i: v for i, v in enumerate(class_mult_raw)}
        else:
            class_mult = class_mult_raw
        models, scaler = gen.build_models(ridge_penalty=ridge_penalty,
                                            class_multipliers=class_mult)

        _set_progress(sid, "generate", 1, 5, "逐像素计算距离...")
        valid_idx, closest_class, closest_dist, class_dists, safe_mask = \
            gen.compute_pixel_distances(models, scaler, safety_threshold=margin_ratio)

        _set_progress(sid, "generate", 2, 5, f"空间采样 (目标 {target_per_class}/类)...")
        results = gen.spatial_sample(valid_idx, closest_class, class_dists, safe_mask,
                                      target_per_class=target_per_class,
                                      min_dist_pixels=min_dist_pixels,
                                      min_patch_size=min_patch_size)

        # PCA: 用选定波段的光谱特征
        _set_progress(sid, "generate", 4, 5, "计算 PCA...")
        pca_data = None
        try:
            X_orig = X_full
            n_gen = len(results)
            if n_gen > 0:
                # 提取生成点的特征 (从像元)
                gen_feats = []
                for r, c, lbl, dist in results:
                    spec = [float(img_sel[b, r, c]) for b in range(len(spec_idx))]
                    tex = [float(std_data[b][r, c]) for b in range(len(tex_bands))]
                    gen_feats.append(spec + tex)
                X_gen_spec = np.array(gen_feats)
                X_all = np.vstack([X_orig, X_gen_spec])
                X_all = X_all - X_all.mean(axis=0)
                U, S, Vt = np.linalg.svd(X_all, full_matrices=False)
                pca_all = X_all @ Vt[:2].T
                pca_data = {
                    "pc1": pca_all[:, 0].tolist(), "pc2": pca_all[:, 1].tolist(),
                    "n_original": int(len(X_orig)), "n_generated": int(n_gen),
                    "labels_orig": y.tolist(),
                    "labels_gen": [r[2] for r in results],
                }
        except Exception:
            pass

        # 坐标转换
        lons, lats = [], []
        for r, c, lbl, dist in results:
            x, y_wgs = src_transform * (c + 0.5, r + 0.5)
            lons.append(float(x))
            lats.append(float(y_wgs))

        # Per-class stats
        per_class = []
        for c in gen.classes:
            cd = [r[3] for r in results if r[2] == c]
            per_class.append({
                "class": int(c),
                "n_gen": len(cd),
                "avg_dist": round(float(np.mean(cd)), 4) if cd else 0,
                "distances": cd,
            })

        # 保存 Mahalanobis 图 (TIF) 到用户指定目录
        _set_progress(sid, "generate", 5, 5, "保存结果...")
        out_dir = body.get("out_dir", "")
        if not out_dir:
            out_dir = os.path.join("outputs", f"spatial_{sid[:8]}")
        os.makedirs(out_dir, exist_ok=True)
        # 人工样本 CSV（如有坐标则包含 lon/lat）
        try:
            human_csv = os.path.join(out_dir, "Human_Samples.csv")
            human_bands = ext.band_names if hasattr(ext, 'band_names') else [f'B{i+1}' for i in range(ext.total_bands)]
            human_tex_cols = [f'{c}_tex' for c in human_bands]
            s_lons = st.get("sample_lons", [])
            s_lats = st.get("sample_lats", [])
            has_coords = s_lons and s_lats and len(s_lons) == len(ext.y)
            with open(human_csv, 'w') as fh:
                hdr = "class"
                if has_coords: hdr = "lon,lat," + hdr
                fh.write(hdr + "," + ",".join(human_bands + human_tex_cols) + "\n")
                for i in range(len(ext.y)):
                    row = f"{s_lons[i]},{s_lats[i]}," if has_coords else ""
                    row += f"{int(ext.y[i])}"
                    row += "," + ",".join(str(ext.X_spec[i, j]) for j in range(ext.total_bands))
                    row += "," + ",".join(str(ext.X_tex[i, j]) for j in range(ext.total_bands))
                    fh.write(row + "\n")
        except Exception as e:
            print(f"[WARN] Human_Samples.csv 写入失败: {e}")
        # PCA & MD 图表保存为 PNG
        pca_png_b64 = ""
        try:
            import matplotlib; matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            n_gen = len(results)
            if n_gen > 0 and pca_data:
                fig, ax = plt.subplots(figsize=(10, 8))
                no = pca_data["n_original"]
                for ci in range(len(np.unique(ext.y))):
                    ox = [pca_data["pc1"][j] for j in range(no) if pca_data["labels_orig"][j]==ci]
                    oy = [pca_data["pc2"][j] for j in range(no) if pca_data["labels_orig"][j]==ci]
                    gx = [pca_data["pc1"][no+j] for j in range(n_gen) if j<len(pca_data["labels_gen"]) and pca_data["labels_gen"][j]==ci]
                    gy = [pca_data["pc2"][no+j] for j in range(n_gen) if j<len(pca_data["labels_gen"]) and pca_data["labels_gen"][j]==ci]
                    if ox: ax.scatter(ox, oy, s=20, alpha=0.6, label=f'Class {ci} (Human)')
                    if gx: ax.scatter(gx, gy, s=18, marker='^', alpha=0.5, label=f'Class {ci} (Gen)')
                ax.set_title('PCA: Human vs Generated Samples', fontweight='bold')
                ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
                ax.legend(fontsize=8, loc='upper right')
                fig.tight_layout()
                import io, base64 as b64
                buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=150); plt.close(fig)
                buf.seek(0); pca_png_b64 = b64.b64encode(buf.read()).decode()
                buf.seek(0)
                with open(os.path.join(out_dir, "PCA_Sample_Distribution.png"), 'wb') as pf:
                    pf.write(buf.read())
            # MD histogram
            if per_class and any(pc.get("distances") for pc in per_class):
                fig, ax = plt.subplots(figsize=(10, 6))
                colors = ['#e41a1c','#377eb8','#4daf4a','#984ea3','#ff7f00','#a65628']
                for i, pc in enumerate(per_class):
                    ds = pc.get("distances", [])
                    if ds: ax.hist(ds, bins=min(30, max(8, int(np.sqrt(len(ds))))), alpha=0.6,
                                   color=colors[i % len(colors)], label=f'Class {pc["class"]}')
                ax.set_title('Mahalanobis Distance Distribution', fontweight='bold')
                ax.set_xlabel('Mahalanobis Distance'); ax.set_ylabel('Count')
                ax.legend(fontsize=9)
                fig.tight_layout()
                buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=150); plt.close(fig)
                with open(os.path.join(out_dir, "MD_Distribution.png"), 'wb') as pf:
                    pf.write(buf.getvalue())
        except Exception as e:
            print(f"[WARN] 图表保存失败: {e}")
        # Retrieval map
        src_meta.update(dtype='uint16', count=1, nodata=9999)
        class_map = np.full((gen.rows, gen.cols), 9999, dtype=np.uint16)
        class_map[gen.valid_mask] = gen.classes[closest_class]
        with rasterio.open(os.path.join(out_dir, "Mahalanobis_Retrieval_Map.tif"), 'w', **src_meta) as dst:
            dst.write(class_map, 1)
        # Distance map
        dist_map = np.full((gen.rows, gen.cols), np.nan, dtype=np.float32)
        dist_map[gen.valid_mask] = closest_dist
        d_meta = src_meta.copy(); d_meta.update(dtype='float32', count=1, nodata=np.nan)
        with rasterio.open(os.path.join(out_dir, "Mahalanobis_Distance_Map.tif"), 'w', **d_meta) as dst:
            dst.write(dist_map, 1)
        # Generated CSV — 含波段提取值（完整：坐标+类别+距离+全波段光谱+全波段纹理）
        csv_path = os.path.join(out_dir, "Generated_Samples.csv")
        csv_ok = False
        try:
            with rasterio.open(raster_path) as src_full:
                img_full = src_full.read()
                full_descs = src_full.descriptions or ('',) * img_full.shape[0]
            n_all = img_full.shape[0]
            band_cols = [d.strip() if (d is not None and d.strip()) else f'B{i+1}' for i,d in enumerate(full_descs)]
            tex_cols_csv = [f'{c}_tex' for c in band_cols]
            tex_full = [FeatureExtractor.calc_local_std(img_full[b], 3) for b in range(n_all)]
            with open(csv_path, 'w') as fh:
                fh.write("lon,lat,class,distance," + ",".join(band_cols + tex_cols_csv) + "\n")
                for r, c, lbl, dist in results:
                    x, y_wgs = src_transform * (c + 0.5, r + 0.5)
                    spec_vals = [str(img_full[b, r, c]) for b in range(n_all)]
                    tex_vals = [str(tex_full[b][r, c]) for b in range(n_all)]
                    fh.write(f"{x},{y_wgs},{lbl},{dist:.4f}," + ",".join(spec_vals + tex_vals) + "\n")
            csv_ok = True
        except Exception as e:
            print(f"[WARN] Generated_Samples.csv 写入失败: {e}")
            pass

        # Retrieval accuracy — 用检索分类图 vs 原始验证集
        try:
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import confusion_matrix, accuracy_score, cohen_kappa_score
            y_orig = ext.y.astype(int)
            s_lons = st.get("sample_lons", [])
            s_lats = st.get("sample_lats", [])
            train_idx, test_idx = train_test_split(range(len(y_orig)), test_size=0.3, random_state=42, stratify=y_orig)

            def _lookup(idx_list):
                preds = []
                with rasterio.open(raster_path) as src_r:
                    for j in idx_list:
                        try:
                            if s_lons and s_lats and j < len(s_lons) and s_lons[j] is not None:
                                rr, cc = src_r.index(s_lons[j], s_lats[j])
                                preds.append(int(class_map[rr, cc]))
                            else: preds.append(9999)
                        except Exception: preds.append(9999)
                return np.array(preds)

            train_pred = _lookup(train_idx); test_pred = _lookup(test_idx)
            train_valid = train_pred != 9999; test_valid = test_pred != 9999
            test_oa = test_kappa = train_oa = train_kappa = None; cm_chart = None
            if test_valid.sum() > 0:
                test_oa = round(float(accuracy_score(y_orig[test_idx][test_valid], test_pred[test_valid])), 4)
                test_kappa = round(float(cohen_kappa_score(y_orig[test_idx][test_valid], test_pred[test_valid])), 4)
                cm = confusion_matrix(y_orig[test_idx][test_valid], test_pred[test_valid])
                from services.visualization import Visualizer
                cm_chart = Visualizer.confusion_heatmap(cm, [str(c) for c in sorted(np.unique(y_orig))], "Retrieval Validation")
            if train_valid.sum() > 0:
                train_oa = round(float(accuracy_score(y_orig[train_idx][train_valid], train_pred[train_valid])), 4)
                train_kappa = round(float(cohen_kappa_score(y_orig[train_idx][train_valid], train_pred[train_valid])), 4)
                train_cm = confusion_matrix(y_orig[train_idx][train_valid], train_pred[train_valid])
                train_cm_chart = Visualizer.confusion_heatmap(train_cm, [str(c) for c in sorted(np.unique(y_orig))], "Retrieval Train (70%)")
            # CSV — 含各类别 PA/UA
            acc_path = os.path.join(out_dir, "Retrieval_Accuracy_Table.csv")
            with open(acc_path, 'w') as fh:
                fh.write("Metric,Value\n")
                if train_oa is not None: fh.write(f"Train_OA,{train_oa}\nTrain_Kappa,{train_kappa}\n")
                if test_oa is not None: fh.write(f"Test_OA,{test_oa}\nTest_Kappa,{test_kappa}\n")
                # 各类别 PA / UA
                if test_valid.sum() > 0:
                    cm = confusion_matrix(y_orig[test_idx][test_valid], test_pred[test_valid])
                    for ci, c in enumerate(sorted(np.unique(y_orig))):
                        tp = cm[ci, ci] if ci < cm.shape[0] else 0
                        row_sum = cm[ci, :].sum() if ci < cm.shape[0] else 0
                        col_sum = cm[:, ci].sum() if ci < cm.shape[1] else 0
                        pa = f"{tp}/{row_sum} ({tp/row_sum*100:.1f}%)" if row_sum > 0 else "0/0 (N/A)"
                        ua = f"{tp}/{col_sum} ({tp/col_sum*100:.1f}%)" if col_sum > 0 else "0/0 (N/A)"
                        fh.write(f"Class_{c}_PA,{pa}\nClass_{c}_UA,{ua}\n")
        except Exception:
            train_oa = train_kappa = test_oa = test_kappa = None; cm_chart = train_cm_chart = None

        st["spatial_out_dir"] = out_dir

        # 构建 gen_result，供 Step4 直接读取
        gen_spec, gen_tex = [], []
        for r, c, lbl, dist in results:
            gen_spec.append([float(img_data[b, r, c]) for b in range(img_data.shape[0])])
            gen_tex.append([float(std_data[b % len(std_data)][r, c]) for b in range(img_data.shape[0])])
        st["gen_result"] = {
            "n_total_generated": len(results),
            "per_class": per_class,
            "X_spec": np.array(gen_spec) if gen_spec else np.zeros((0, img_data.shape[0])),
            "X_tex": np.array(gen_tex) if gen_tex else np.zeros((0, img_data.shape[0])),
            "y": np.array([int(r[2]) for r in results]),
            "n_bands": img_data.shape[0],
            "band_names": ext.band_names[:img_data.shape[0]] if hasattr(ext, 'band_names') else [f'B{i+1}' for i in range(img_data.shape[0])],
            "lons": lons, "lats": lats,
            "distances": [float(r[3]) for r in results],
            "out_dir": out_dir, "csv_ok": csv_ok,
        }

        return make_response(True,
            n_generated=len(results),
            per_class=per_class,
            lons=lons, lats=lats,
            classes=[int(r[2]) for r in results],
            distances=[float(r[3]) for r in results],
            safe_pixels=int(safe_mask.sum()),
            total_valid_pixels=int(gen.valid_mask.sum()),
            pca=pca_data,
            saved_to=out_dir,
            retrieval_train_oa=train_oa,
            retrieval_train_kappa=train_kappa,
            retrieval_test_oa=test_oa,
            retrieval_test_kappa=test_kappa,
            cm_chart=cm_chart,
            train_cm_chart=train_cm_chart,
        )
    except Exception as e:
        traceback.print_exc()
        return make_response(False, error=str(e))


# ============ 空间采样下载 ============
@app.route("/api/download/spatial_csv")
def api_download_spatial_csv():
    st = _get_state()
    d = st.get("spatial_out_dir")
    fp = os.path.join(d, "Generated_Samples.csv") if d else None
    if fp and os.path.exists(fp):
        return send_file(fp, mimetype="text/csv", as_attachment=True,
                         download_name="Generated_Samples.csv")
    return make_response(False, error="未生成样本")

@app.route("/api/download/spatial_tif/<what>")
def api_download_spatial_tif(what):
    st = _get_state()
    d = st.get("spatial_out_dir")
    nm = "Mahalanobis_Retrieval_Map.tif" if what == "retrieval" else "Mahalanobis_Distance_Map.tif"
    fp = os.path.join(d, nm) if d else None
    if fp and os.path.exists(fp):
        return send_file(fp, mimetype="image/tiff", as_attachment=True, download_name=nm)
    return make_response(False, error="未生成")


# ============ Step 4: 独立数据加载 ============
@app.route("/api/step4/load_human", methods=["POST"])
def api_step4_load_human():
    """Step 4 独立加载人工样本 CSV"""
    try:
        body = request.get_json(silent=True) or {}
        csv_path = body.get("path", "")
        if not csv_path or not os.path.exists(csv_path):
            return make_response(False, error=f"文件不存在: {csv_path}")

        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        spec_cols = [c for c in df.columns if (re.match(r'^B(and_)?\d+$', c) or c.startswith('B')) and not c.endswith("_tex") and '_tex' not in c]
        # Fallback: if no B-prefixed columns matched, use all numeric columns
        if not spec_cols:
            spec_cols = [c for c in df.columns 
                        if df[c].dtype in ('float64','int64') and not c.endswith('_tex') 
                        and c.lower() not in ('lon','lat','class','label','x','y','distance')]
        tex_cols = [c for c in df.columns if c.endswith("_tex")]
        label_col = None
        for c in ["class", "Class", "CLASS", "label", "Label"]:
            if c in df.columns:
                label_col = c; break
        if not label_col:
            for c in df.columns:
                if df[c].dtype in ('int64','int32','float64') and 2 <= df[c].nunique() <= 50:
                    label_col = c; break
        if not label_col:
            return make_response(False, error="CSV 中未找到 class/label 列")
        if not spec_cols:
            return make_response(False, error="CSV 中未找到波段列 (如 B1, B2...)")

        n_bands = len(spec_cols)
        X_spec = df[spec_cols].values.astype(np.float64)
        X_tex = df[tex_cols].values.astype(np.float64) if tex_cols else np.zeros_like(X_spec)
        y = df[label_col].values.astype(np.int64)
        nan_mask = np.isnan(X_spec).any(axis=1) | np.isnan(X_tex).any(axis=1)
        valid_count = int((~nan_mask).sum())

        if valid_count < 10:
            return make_response(False, error=f"有效样本过少 ({valid_count})")

        class_counts = {int(c): int((y[~nan_mask] == c).sum()) for c in np.unique(y)}
        if min(class_counts.values()) < 3:
            return make_response(False, error=f"每类至少 3 个样本，当前最少仅 {min(class_counts.values())}")

        st = _get_state()
        st["_ts"] = time.time()
        st["train_human"] = {
            "X_spec": X_spec[~nan_mask],
            "X_tex": X_tex[~nan_mask],
            "y": y[~nan_mask],
            "band_names": spec_cols,
            "n_bands": n_bands,
        }

        return make_response(True,
            valid_samples=valid_count, n_bands=n_bands,
            band_names=spec_cols, classes=class_counts,
            label_col=label_col,
        )
    except Exception as e:
        traceback.print_exc()
        return make_response(False, error=str(e))


@app.route("/api/step4/load_gen", methods=["POST"])
def api_step4_load_gen():
    """Step 4 加载生成样本 — 支持 CSV 路径或直接从 session 读取"""
    try:
        body = request.get_json(silent=True) or {}
        csv_path = body.get("path", "")
        use_session = body.get("use_session", False)

        if use_session or csv_path == "session":
            st = _get_state()
            gr = st.get("gen_result")
            if not gr or gr.get("n_total_generated", 0) == 0:
                return make_response(False, error="session 中无生成样本，请先完成 Step3")
            st["_ts"] = time.time()
            st["train_gen"] = {
                "X_spec": gr.get("X_spec", np.array([])),
                "X_tex": gr.get("X_tex", np.zeros_like(gr.get("X_spec", np.array([])))),
                "y": gr.get("y", np.array([], dtype=int)),
                "n_bands": gr.get("n_bands", 0),
            }
            return make_response(True,
                valid_samples=gr["n_total_generated"], n_bands=gr.get("n_bands", 0),
                classes={int(c): int((gr["y"] == c).sum()) for c in np.unique(gr["y"])},
            )
        if not csv_path or not os.path.exists(csv_path):
            return make_response(False, error=f"文件不存在: {csv_path}")

        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        spec_cols = [c for c in df.columns if (re.match(r'^B(and_)?\d+$', c) or c.startswith('B')) and not c.endswith("_tex") and '_tex' not in c]
        # Fallback: if no B-prefixed columns matched, use all numeric columns
        if not spec_cols:
            spec_cols = [c for c in df.columns 
                        if df[c].dtype in ('float64','int64') and not c.endswith('_tex') 
                        and c.lower() not in ('lon','lat','class','label','x','y','distance')]
        tex_cols = [c for c in df.columns if c.endswith("_tex")]
        label_col = None
        for c in ["class", "Class", "CLASS", "label", "Label"]:
            if c in df.columns:
                label_col = c; break
        if not label_col:
            return make_response(False, error="生成样本 CSV 中未找到 class/label 列")
        if not spec_cols:
            return make_response(False, error="生成样本 CSV 中未找到波段列")

        n_bands = len(spec_cols)
        X_spec = df[spec_cols].values.astype(np.float64)
        X_tex = df[tex_cols].values.astype(np.float64) if tex_cols else np.zeros_like(X_spec)
        y = df[label_col].values.astype(np.int64)
        nan_mask = np.isnan(X_spec).any(axis=1) | np.isnan(X_tex).any(axis=1)
        valid_count = int((~nan_mask).sum())

        st = _get_state()
        st["_ts"] = time.time()
        st["train_gen"] = {
            "X_spec": X_spec[~nan_mask],
            "X_tex": X_tex[~nan_mask],
            "y": y[~nan_mask],
            "n_bands": n_bands,
        }

        class_counts = {int(c): int((y[~nan_mask] == c).sum()) for c in np.unique(y)}
        return make_response(True,
            valid_samples=valid_count, n_bands=n_bands,
            classes=class_counts,
        )
    except Exception as e:
        traceback.print_exc()
        return make_response(False, error=str(e))


# ============ Step 4: 模型训练 ============
@app.route("/api/train", methods=["POST"])
def api_train():
    """
    三轨评估训练:
      - Baseline:  仅人工样本训练
      - GenOnly:   仅生成样本训练
      - Combined:  人工+生成混合训练
    测试集始终从人工样本中划分，且不进入任何训练集。
    """
    try:
        import pickle
        st = _get_state()
        sid = session.get("sid")
        body = request.get_json(silent=True) or {}

        # ---------- 1. 解析数据源 ----------
        # 优先使用 Step 4 独立加载的数据
        train_human = st.get("train_human")
        train_gen = st.get("train_gen")
        if train_human is None:
            # 回退到 Step 1 extractor
            ext = st.get("extractor")
            if ext is None:
                return make_response(False, error="请先加载人工样本 CSV")
            train_human = {
                "X_spec": ext.X_spec, "X_tex": ext.X_tex, "y": ext.y,
                "band_names": ext.band_names if ext.band_names else [f"B{i+1}" for i in range(ext.total_bands)],
                "n_bands": ext.total_bands,
            }
        if train_gen is None:
            gen_result = st.get("gen_result")
            if gen_result and gen_result.get("n_total_generated", 0) > 0:
                train_gen = {
                    "X_spec": gen_result.get("X_spec", gen_result.get("X", np.zeros((0, train_human["n_bands"])))),
                    "X_tex": gen_result.get("X_tex", np.zeros((len(gen_result.get("y", [])), train_human["n_bands"]))),
                    "y": gen_result.get("y", np.array([], dtype=int)),
                    "n_bands": gen_result.get("n_bands", train_human["n_bands"]),
                }

        has_gen = train_gen is not None and len(train_gen["y"]) > 0

        # ---------- 2. 参数 ----------
        model_type = body.get("model_type", "rf")
        test_size = float(body.get("test_size", 0.30))
        use_tex = body.get("use_texture", True)
        n_estimators = int(body.get("n_estimators", 200))
        dnn_epochs = int(body.get("dnn_epochs", 30))
        dnn_batch_size = int(body.get("dnn_batch_size", 16))
        out_dir = body.get("out_dir", "").strip()

        # 自定义波段
        custom_bands = body.get("custom_bands", "").strip()
        band_indices = None
        if custom_bands:
            try:
                band_indices = [int(x.strip()) - 1 for x in custom_bands.split(",") if x.strip().isdigit()]
                band_indices = [i for i in band_indices if 0 <= i < train_human["n_bands"]]
            except: pass

        if not band_indices:
            band_indices = list(range(train_human["n_bands"]))

        # ---------- 3. 构建特征 ----------
        band_names = train_human.get("band_names", [f"B{i+1}" for i in range(train_human["n_bands"])])
        X_human_spec = train_human["X_spec"][:, band_indices]
        X_human_tex = train_human["X_tex"][:, band_indices]

        if use_tex and X_human_tex.shape[1] > 0:
            X_human = np.hstack([X_human_spec, X_human_tex])
            feat_names = [band_names[i] for i in band_indices]
            feat_names += [f"{band_names[i]}_tex" for i in band_indices]
        else:
            X_human = X_human_spec
            feat_names = [band_names[i] for i in band_indices]

        y_human = train_human["y"].astype(np.int64)
        n_classes = len(np.unique(y_human))

        # 生成样本特征 (对齐)
        if has_gen:
            n_bands = min(X_human.shape[1], train_gen["X_spec"][:, band_indices].shape[1])
            X_gen_spec = train_gen["X_spec"][:, band_indices]
            X_gen_tex = train_gen["X_tex"][:, band_indices] if "X_tex" in train_gen else np.zeros_like(X_gen_spec)
            if use_tex:
                X_gen_full = np.hstack([X_gen_spec, X_gen_tex])
            else:
                X_gen_full = X_gen_spec
            y_gen = train_gen["y"].astype(np.int64)
            # 截断对齐
            feat_dim = X_human.shape[1]
            if X_gen_full.shape[1] > feat_dim:
                X_gen_full = X_gen_full[:, :feat_dim]
            elif X_gen_full.shape[1] < feat_dim:
                pad = np.zeros((X_gen_full.shape[0], feat_dim - X_gen_full.shape[1]))
                X_gen_full = np.hstack([X_gen_full, pad])
        else:
            X_gen_full = None; y_gen = None

        # ---------- 4. 划分测试集 (仅从人工样本) ----------
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import confusion_matrix as sk_confmat
        from sklearn.metrics import classification_report as sk_clf_report

        idx = np.arange(len(y_human))
        train_idx, test_idx = train_test_split(idx, test_size=test_size,
                                                random_state=42, stratify=y_human)
        X_test, y_test = X_human[test_idx], y_human[test_idx]
        # 训练池：人工样本中剔除测试集的部分
        X_human_pool = X_human[train_idx]
        y_human_pool = y_human[train_idx]

        n_test = len(test_idx)
        n_train_pool = len(train_idx)

        # ---------- 5. 多比例训练 ----------
        ratios = body.get("ratios") or ([0.10, 0.30, 0.50] if has_gen else [1.0])
        total_steps = len(ratios) * (3 if has_gen else 1)  # 每比例 3 个模式
        _set_progress(sid, "train", 0, total_steps, "准备训练...")

        results = []
        chart_acc = chart_cm = chart_fi = chart_curve = ""
        clf_report = None
        dnn_history = None
        last_rf_model = None
        saved_files = []
        step = 0

        for ratio in ratios:
            n_seed = max(3, int(n_train_pool * ratio))
            perm = np.random.RandomState(int(ratio * 100) + 42).permutation(n_train_pool)
            seed_idx = perm[:n_seed]
            X_base = X_human_pool[seed_idx]
            y_base = y_human_pool[seed_idx]

            if has_gen:
                n_gen = min(len(y_gen), max(n_seed, 100))
                # 为确保公平，取前n_gen个生成样本
                gen_idx = np.random.RandomState(42).choice(len(y_gen), n_gen, replace=False)
                X_g = X_gen_full[gen_idx]; y_g = y_gen[gen_idx]
                X_comb = np.vstack([X_base, X_g])
                y_comb = np.concatenate([y_base, y_g])

                # --- Baseline ---
                step += 1
                _set_progress(sid, "train", step, total_steps,
                              f"Baseline [{int(ratio*100)}% 人工] 训练中...")
                if model_type == "dnn":
                    from services.modeling import train_dnn
                    b_res = train_dnn(X_base.astype(np.float32), y_base,
                                      X_test.astype(np.float32), y_test,
                                      n_classes=n_classes, epochs=dnn_epochs, batch_size=dnn_batch_size)
                    b_oa = b_res.get("OA", 0); b_k = b_res.get("Kappa", 0)
                else:
                    b_res = train_rf_single(X_base, y_base, X_test, y_test, n_estimators=n_estimators)
                    b_oa = b_res["OA"]; b_k = b_res["Kappa"]

                # --- GenOnly ---
                step += 1
                _set_progress(sid, "train", step, total_steps,
                              f"GenOnly [{int(ratio*100)}% 人工→{n_gen} 生成] 训练中...")
                if model_type == "dnn":
                    g_res = train_dnn(X_g.astype(np.float32), y_g,
                                      X_test.astype(np.float32), y_test,
                                      n_classes=n_classes, epochs=dnn_epochs, batch_size=dnn_batch_size)
                    g_oa = g_res.get("OA", 0); g_k = g_res.get("Kappa", 0)
                else:
                    g_res = train_rf_single(X_g, y_g, X_test, y_test, n_estimators=n_estimators)
                    g_oa = g_res["OA"]; g_k = g_res["Kappa"]

                # --- Combined ---
                step += 1
                _set_progress(sid, "train", step, total_steps,
                              f"Combined [{int(ratio*100)}% 人工+{n_gen} 生成] 训练中...")
                if model_type == "dnn":
                    c_res = train_dnn(X_comb.astype(np.float32), y_comb,
                                      X_test.astype(np.float32), y_test,
                                      n_classes=n_classes, epochs=dnn_epochs, batch_size=dnn_batch_size)
                    c_oa = c_res.get("OA", 0); c_k = c_res.get("Kappa", 0)
                    last_preds = c_res.get("predictions", [0])
                    dnn_history = c_res.get("history")
                else:
                    c_res = train_rf_single(X_comb, y_comb, X_test, y_test, n_estimators=n_estimators)
                    c_oa = c_res["OA"]; c_k = c_res["Kappa"]
                    last_preds = c_res["predictions"]
                    last_rf_model = c_res.get("model")

                results.append({
                    "ratio": ratio, "n_train": int(n_seed), "n_gen": int(n_gen),
                    "n_test": n_test,
                    "baseline_oa": b_oa, "baseline_kappa": b_k,
                    "genonly_oa": g_oa, "genonly_kappa": g_k,
                    "combined_oa": c_oa, "combined_kappa": c_k,
                    "delta_oa": round(float(c_oa - b_oa) if c_oa is not None and b_oa is not None else None, 4),
                })
            else:
                step += 1
                _set_progress(sid, "train", step, total_steps,
                              f"仅人工 [{int(ratio*100)}%] 训练中...")
                if model_type == "dnn":
                    rf_result = train_dnn(X_human_pool.astype(np.float32), y_human_pool,
                                          X_test.astype(np.float32), y_test,
                                          n_classes=n_classes, epochs=dnn_epochs, batch_size=dnn_batch_size)
                    res_oa = rf_result.get("OA", 0); res_k = rf_result.get("Kappa", 0)
                    last_preds = rf_result.get("predictions", [0])
                    dnn_history = rf_result.get("history")
                else:
                    rf_result = train_rf_single(X_human_pool, y_human_pool, X_test, y_test, n_estimators=n_estimators)
                    res_oa = rf_result["OA"]; res_k = rf_result["Kappa"]
                    last_preds = rf_result["predictions"]
                    last_rf_model = rf_result.get("model")

                results.append({
                    "ratio": 1.0, "n_train": int(n_train_pool), "n_gen": 0,
                    "n_test": n_test,
                    "baseline_oa": res_oa, "baseline_kappa": res_k,
                    "genonly_oa": None, "genonly_kappa": None,
                    "combined_oa": None, "combined_kappa": None,
                })

        # ---------- 6. 生成图表 ----------
        if has_gen:
            chart_acc = Visualizer.accuracy_comparison(results)

        preds_arr = np.array(last_preds[:len(y_test)] if len(last_preds) > len(y_test) else last_preds)
        cm = sk_confmat(y_test, preds_arr)
        chart_cm = Visualizer.confusion_heatmap(
            cm, [f"Class {c}" for c in sorted(np.unique(y_human))],
            f"{model_type.upper()} Confusion Matrix (Test={n_test})",
        )

        if last_rf_model is not None and hasattr(last_rf_model, "feature_importances_"):
            chart_fi = Visualizer.feature_importance(
                last_rf_model.feature_importances_, feat_names, top_n=min(20, len(feat_names))
            )
        if dnn_history:
            chart_curve = Visualizer.training_curve(
                dnn_history.get("train_loss", []),
                dnn_history.get("test_acc", []),
            )

        # 分类报告
        # Inline classification metrics (Hermes-safe)
        labels = sorted(set(y_test.tolist()) | set(preds_arr.tolist()))
        cr = {}
        for i, label in enumerate(labels):
            tp = int(cm[i, i])
            fp = int(cm[:, i].sum()) - tp
            fn = int(cm[i, :].sum()) - tp
            support = int(cm[i, :].sum())
            prec = round(float(tp/(tp+fp)), 4) if (tp+fp) > 0 else 0.0
            rec = round(float(tp/(tp+fn)), 4) if (tp+fn) > 0 else 0.0
            f1 = round(2*prec*rec/(prec+rec), 4) if (prec+rec) > 0 else 0.0
            cr[str(label)] = {'precision': prec, 'recall': rec, 'f1-score': f1, 'support': support}
        total = int(cm.sum())
        macro_prec = round(float(sum(cr[str(l)]['precision'] for l in labels)/max(1,len(labels))), 4)
        macro_rec = round(float(sum(cr[str(l)]['recall'] for l in labels)/max(1,len(labels))), 4)
        macro_f1 = round(float(sum(cr[str(l)]['f1-score'] for l in labels)/max(1,len(labels))), 4)
        acc = round(float(cm.trace()/total), 4) if total > 0 else 0.0
        cr['macro avg'] = {'precision': macro_prec, 'recall': macro_rec, 'f1-score': macro_f1, 'support': total}
        cr['accuracy'] = acc
        clf_report = {}
        for k, v in cr.items():
            if isinstance(v, dict):
                clf_report[k] = {sk: round(float(sv), 4) for sk, sv in v.items()}
            else:
                clf_report[k] = round(float(v), 4)

        # ---------- 7. 保存模型到输出目录 ----------
        if not out_dir:
            out_dir = os.path.join("outputs", f"train_{sid[:8]}")
        os.makedirs(out_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        # 保存特征配置
        config = {
            "model_type": model_type, "test_size": test_size,
            "use_texture": use_tex, "n_estimators": n_estimators,
            "band_indices": band_indices, "feat_names": feat_names,
            "timestamp": ts,
        }
        config_path = os.path.join(out_dir, f"train_config_{ts}.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        saved_files.append(config_path)

        # 保存 RF 模型
        if last_rf_model is not None:
            model_path = os.path.join(out_dir, f"rf_model_{ts}.pkl")
            with open(model_path, "wb") as f:
                pickle.dump(last_rf_model, f)
            saved_files.append(model_path)

        # 保存图表
        if chart_acc:
            try:
                acc_path = os.path.join(out_dir, f"accuracy_trend_{ts}.png")
                with open(acc_path, "wb") as f:
                    f.write(base64.b64decode(chart_acc))
                saved_files.append(acc_path)
            except: pass

        if chart_cm:
            try:
                cm_path = os.path.join(out_dir, f"confusion_matrix_{ts}.png")
                with open(cm_path, "wb") as f:
                    f.write(base64.b64decode(chart_cm))
                saved_files.append(cm_path)
            except: pass

        if chart_fi:
            try:
                fi_path = os.path.join(out_dir, f"feature_importance_{ts}.png")
                with open(fi_path, "wb") as f:
                    f.write(base64.b64decode(chart_fi))
                saved_files.append(fi_path)
            except: pass

        if chart_curve:
            try:
                cv_path = os.path.join(out_dir, f"training_curve_{ts}.png")
                with open(cv_path, "wb") as f:
                    f.write(base64.b64decode(chart_curve))
                saved_files.append(cv_path)
            except: pass


        st["train_results"] = results
        _set_progress(sid, "done", 1, 1, "训练完成")

        return make_response(
            True,
            results=results,
            chart_accuracy=chart_acc, chart_confusion=chart_cm,
            chart_feature_importance=chart_fi, chart_training_curve=chart_curve,
            classification_report=clf_report,
            class_names=[f"Class {c}" for c in sorted(np.unique(y_human))],
            feature_names=feat_names,
            saved_files=saved_files,
            data_info={
                "n_human": int(len(y_human)), "n_gen": int(len(train_gen["y"])) if has_gen else 0,
                "n_train_pool": n_train_pool, "n_test": n_test,
                "n_bands": train_human["n_bands"], "n_features": int(X_human.shape[1]),
                "n_classes": n_classes,
                "model_type": model_type.upper() if model_type == "dnn" else "Random Forest",
                "bands_used": [band_names[i] for i in band_indices],
                "use_texture": use_tex, "has_gen": has_gen,
            },
        )
    except Exception as e:
        traceback.print_exc()
        return make_response(False, error=str(e))


# ============ Step 5: 综合报告 ============
@app.route("/api/report", methods=["GET"])
def api_report():
    try:
        st = _get_state()
        er = st.get("eval_results", [])
        gr = st.get("gen_result", {})
        tr = st.get("train_results", [])
        er_df = pd.DataFrame(er) if er else pd.DataFrame()

        report = {
            "step1": st.get("extract_result"),
            "step2": {
                "n_combos": len(er),
                "oif_max": float(er_df["OIF_Score"].max()) if not er_df.empty and "OIF_Score" in er_df.columns else None,
                "jm6_max": float(er_df["JM_6D_SpectralTexture"].max()) if not er_df.empty and "JM_6D_SpectralTexture" in er_df.columns else None,
                "best_combo": str(er_df.loc[er_df["JM_6D_SpectralTexture"].idxmax(), "Band_Combination"]) if not er_df.empty and "JM_6D_SpectralTexture" in er_df.columns else None,
            } if er else None,
            "step3": {
                "n_generated": gr.get("n_total_generated"),
                "per_class": gr.get("per_class"),
                "saved_to": gr.get("out_dir"),
                "csv_ok": gr.get("csv_ok"),
            } if gr else None,
            "step4": tr if tr else None,
        }
        return make_response(True, report=report)
    except Exception as e:
        return make_response(False, error=str(e))


# ============ 启动 ============
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
