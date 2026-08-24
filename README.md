# Adaptive Remote Sensing Sample Generation Platform — User Manual

> Mahalanobis Distance-based Adaptive Sample Generation | Huang-Huai-Hai Plain Crops · Liupan Mountain Tree Species

## Quick Start

```bash
pip install flask numpy pandas rasterio geopandas scikit-learn scipy matplotlib seaborn
cd sampleGen/webapp_eng
python app.py
# Open http://localhost:5001
```

## Workflow

```
Step 1: Upload Image + Vector → Extract spectral & texture features
Step 2: Exhaustive band evaluation (OIF + J-M Distance)
Step 3: Automatic sample generation (Spatial or Feature-Space)
Step 4: Three-track modeling (Baseline / GenOnly / Combined)
Step 5: Comprehensive report & export
```

## Step 1 — Data Upload & Feature Extraction

| Input | Format | Description |
|-------|--------|-------------|
| Image | GeoTIFF | Multi-band (e.g., Sentinel-2 L2A) |
| Samples | Shapefile (.shp) | Point features with integer class field |

**Steps:** Browse → Preview → Select class field → Adjust texture window → Upload & Extract.

**Output:** `extracted_features.csv` (spectral + texture bands).

## Step 2 — Band Evaluation

Evaluates all band combinations using OIF and J-M Distance.

| Parameter | Default | Description |
|-----------|---------|-------------|
| Combo Size | 3 | Bands per combination |

**Output:** OIF vs J-M scatter plot, pairwise bar chart, sortable table, downloadable CSV.

## Step 3 — Sample Generation

### 🛰️ Spatial Sampling (Paper Method — requires image)

| Parameter | Default | Description |
|-----------|---------|-------------|
| Safety ζ | 0.85 | Exclusive lock threshold (lower = stricter) |
| Spacing | 15 px | 150 m @ 10 m resolution |
| Ridge α | 0.01 | Covariance penalty (→ 0.05 if seeds < 50) |
| Multipliers λc | 2.8,2.5,2.0,1.2 | Per-class ellipsoid radius |

### 🧬 Feature-Space (Gaussian Perturbation — no image needed)

| Parameter | Default | Description |
|-----------|---------|-------------|
| Perturbation Scale | 1.0 | 1.0 = human sample width; >1.5 = wider PCA |
| MD σ | 2.5 | Acceptance threshold |

**Output:** PCA scatter plot, MD histogram, interactive map, 7 files saved to disk.

## Step 4 — Modeling & Assessment

Three-track comparison: **Baseline** (human only) / **GenOnly** (generated only) / **Combined**.

| Model | Notes |
|-------|-------|
| Random Forest | Fast, robust, feature importance — recommended |
| DNN (PyTorch) | Stronger non-linear fitting |

**Output:** Accuracy table with ΔOA, confusion matrix, classification report, feature importance.

## Step 5 — Report

One-click summary: data overview → best band combo → per-class generation stats → training results.

## Output Files (Step 3 directory)

```
Human_Samples.csv           Generated_Samples.csv
Mahalanobis_Retrieval_Map.tif  Mahalanobis_Distance_Map.tif
Retrieval_Accuracy_Table.csv   PCA_Sample_Distribution.png
MD_Distribution.png
```

## Output Files (Step 4 directory)

```
train_config_{ts}.json     rf_model_{ts}.pkl
accuracy_trend_{ts}.png    confusion_matrix_{ts}.png
feature_importance_{ts}.png  training_curve_{ts}.png
```

## FAQ

**Q: PCA plot shows generated samples too narrow?**
- Feature-Space: increase Perturbation Scale (try 1.5–2.0)
- Spatial: algorithm uses MD-stratified sampling by default; check λc multipliers

**Q: Zero generated samples?**
1. Lower ζ to 0.7
2. Increase λc multipliers
3. Check image/vector CRS match

**Q: Step 4 button grayed out?**
- Load human sample CSV first (or auto-pass from Step 1)
- Each class needs ≥3 human samples

**Q: Chinese field names garbled?**
- Auto-detects utf-8→gbk→gb2312→gb18030. Use QGIS to resave as utf-8 if issues persist.

## Reference

Zhang B, Wei P, He J, et al. Self-adaptive remote sensing sample generation method for high-dimensional feature purification: A case study of complex agro-forest ecosystems[J]. Ecological Informatics, 2026: 103972.

---

*Version 1.0 · July 2026*
