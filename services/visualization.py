"""
可视化服务 - SCI 级图表生成
对应 notebook 3-1 Cell 2 和后续出图模块
"""

import os
import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# 全局绘图参数
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 14,
    "axes.labelsize": 15,
    "axes.titlesize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "legend.fontsize": 12,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.linewidth": 1.2,
    "axes.grid": False,
})


class Visualizer:
    """生成 SCI 级别统计图表，返回 base64 编码"""

    @staticmethod
    def _fig_to_base64(fig) -> str:
        """matplotlib Figure → base64 PNG string"""
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")

    # ==================== 图1：OIF vs J-M 散点图 ====================
    @staticmethod
    def class_pie_chart(classes: np.ndarray, counts: np.ndarray) -> str:
        """类别分布饼图"""
        fig, ax = plt.subplots(figsize=(8, 6))
        labels = [f"Class {c}" for c in classes]
        colors = plt.cm.Set3(np.linspace(0, 1, len(classes)))
        wedges, _texts, autotexts = ax.pie(
            counts, labels=labels, autopct="%1.1f%%",
            colors=colors, startangle=90,
        )
        for t in autotexts:
            t.set_fontsize(10)
        ax.set_title("Sample Class Distribution", fontweight="bold")
        return Visualizer._fig_to_base64(fig)

    @staticmethod
    def scatter_oif_jm(df: pd.DataFrame) -> str:
        """OIF vs J-M 散点图：蓝色=3D光谱 / 蓝色三角=6D，TOP5彩色方块 + 连接线"""
        fig, ax = plt.subplots(figsize=(14, 8))

        col_oif = "OIF_Score"
        col_jm3 = "JM_3D_Spectral"
        col_jm6 = "JM_6D_SpectralTexture"

        # --- 背景：3D 蓝色圆点 / 6D 蓝色三角 ---
        ax.scatter(df[col_oif], df[col_jm3], color="#4A90D9", alpha=0.50,
                   s=50, edgecolor="none", label="3D Spectral")
        ax.scatter(df[col_oif], df[col_jm6], color="#2171B5", marker="^",
                   alpha=0.50, s=50, edgecolor="none", label="6D Spectral+Texture")

        # --- TOP 5 JM6D：彩色方块 + 连接线 ---
        top5 = df.nlargest(5, col_jm6)
        colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
        for i, (_, row) in enumerate(top5.iterrows()):
            x = row[col_oif]
            y3 = row[col_jm3]
            y6 = row[col_jm6]
            c = colors[i]
            # 连接线 3D→6D — zorder=10 确保在所有标记之上
            ax.plot([x, x], [y3, y6], color=c, linestyle="-", alpha=0.85,
                    linewidth=3.5, zorder=10, solid_capstyle="round")
            # JM3D 点 (彩色实心圆)
            ax.scatter([x], [y3], color=c, marker="o", s=70, alpha=0.9,
                       zorder=11, edgecolor="white", linewidth=1.5)
            # JM6D 点 (白底彩色边框方块)
            ax.scatter([x], [y6], facecolor="white", edgecolor=c, marker="s",
                       s=150, lw=3.0, zorder=12)
            # 标注
            label = f"#{i+1} {row['Band_Combination']}"
            ax.annotate(label, (x, y6), textcoords="offset points",
                        xytext=(14, 6 + i * 3), fontsize=11, color=c,
                        fontweight="bold")

        ax.set_xlabel("OIF Score", fontsize=15)
        ax.set_ylabel("J-M Distance", fontsize=15)
        ax.set_title("Band Combination Evaluation: OIF vs J-M Distance",
                     fontsize=17, fontweight="bold")
        ax.legend(loc="lower right", fontsize=12)
        ax.tick_params(labelsize=13)
        ax.grid(axis="both", linestyle="--", alpha=0.25)

        return Visualizer._fig_to_base64(fig)
    # ==================== 图2：J-M 柱状图对比 ====================
    @staticmethod
    def bar_jm_comparison(df_pairwise: pd.DataFrame) -> str:
        """类对间 J-M 距离柱状图"""
        fig, ax = plt.subplots(figsize=(14, 7))
        x = np.arange(len(df_pairwise))
        w = 0.35

        ax.bar(x - w/2, df_pairwise["JM_3D"], w, label="3D Spectral",
               color="#A0C4FF", edgecolor="black", lw=0.8)
        ax.bar(x + w/2, df_pairwise["JM_6D"], w, label="6D Spectral+Texture",
               color="#1F77B4", edgecolor="black", lw=0.8)

        ax.set_xticks(x)
        ax.set_xticklabels(df_pairwise["Class_Pair"], rotation=30, ha="right")
        ax.set_ylabel("J-M Distance")
        ax.set_title("Class Pair Separability (3D vs 6D)", fontweight="bold")
        ax.set_ylim(0, 2.2)
        ax.legend(loc="lower right")
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        return Visualizer._fig_to_base64(fig)

    # ==================== 图3：精度对比图 ====================
    @staticmethod
    def accuracy_comparison(records: list) -> str:
        """
        不同样本量/比例下的精度对比折线图
        records: [{ratio, baseline_oa, combined_oa, n_train, n_gen}, ...]
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        df = pd.DataFrame(records)

        x_labels = [f"{r['n_train']}+{r['n_gen']}" for _, r in df.iterrows()]
        x = np.arange(len(df))

        ax.plot(x, df["baseline_oa"], "o-", color="#D62728", lw=2,
                ms=8, label="Baseline (Manual Only)")
        ax.plot(x, df["combined_oa"], "s-", color="#2CA02C", lw=2,
                ms=8, label="Combined (Manual+Generated)")

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=30, ha="right")
        ax.set_xlabel("Train Set (Manual + Generated)")
        ax.set_ylabel("Overall Accuracy")
        ax.set_title("Model Accuracy vs Training Data Size", fontweight="bold")
        ax.legend(loc="lower right")
        ax.set_ylim(0.5, 1.05)
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        return Visualizer._fig_to_base64(fig)

    # ==================== 图4：混淆矩阵热力图 ====================
    @staticmethod
    def confusion_heatmap(cm: np.ndarray, class_names: list,
                          title: str = "Confusion Matrix") -> str:
        """混淆矩阵热力图"""
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names,
                    ax=ax, cbar_kws={"label": "Count"})
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title, fontweight="bold")
        return Visualizer._fig_to_base64(fig)

    # ==================== 图5：特征重要性 ====================
    @staticmethod
    def feature_importance(importances: np.ndarray, feature_names: list,
                           top_n: int = 15) -> str:
        """特征重要性条形图"""
        idx = np.argsort(importances)[-top_n:]
        imp = importances[idx]
        names = [feature_names[i] for i in idx]

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(imp)))
        ax.barh(range(len(imp)), imp, color=colors, edgecolor="black", lw=0.5)
        ax.set_yticks(range(len(imp)))
        ax.set_yticklabels(names)
        ax.set_xlabel("Importance")
        ax.set_title(f"Top {top_n} Feature Importance", fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        return Visualizer._fig_to_base64(fig)

    # ==================== 图6：DNN 训练曲线 ====================
    @staticmethod
    def training_curve(train_losses: list, val_accs: list) -> str:
        """DNN 训练 Loss + 验证 Accuracy"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        epochs = range(1, len(train_losses) + 1)

        # Loss
        ax1.plot(epochs, train_losses, "b-", lw=2)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Training Loss", fontweight="bold")
        ax1.grid(linestyle="--", alpha=0.3)

        # Accuracy
        ax2.plot(epochs, val_accs, "g-", lw=2)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Validation Accuracy")
        ax2.set_title("Validation Accuracy", fontweight="bold")
        ax2.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
        ax2.grid(linestyle="--", alpha=0.3)

        return Visualizer._fig_to_base64(fig)
