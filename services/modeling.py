"""
建模服务 - 随机森林 + DNN 分类评估
对应 notebook 3-3: 随机森林 & DNN 训练
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, classification_report
import warnings

warnings.filterwarnings("ignore")

# DNN 为可选依赖
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ========================== 随机森林 ==========================

def train_rf_single(X_train, y_train, X_test, y_test,
                    n_estimators=200, random_state=42) -> dict:
    """单次随机森林训练并评估"""
    rf = RandomForestClassifier(
        n_estimators=n_estimators, random_state=random_state,
        n_jobs=-1, class_weight="balanced",
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    oa = accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)

    return {
        "OA": round(float(oa), 4),
        "Kappa": round(float(kappa), 4),
        "model": rf,
        "predictions": y_pred.tolist(),
    }


def run_rf_experiment(X_real, y_real, X_gen=None, y_gen=None,
                      test_size=0.30, train_pool_ratio=0.30,
                      n_estimators=200, random_state=42) -> dict:
    """
    三轨评估：Baseline(纯人工) / GenOnly(纯生成) / Combined(混合)

    对应 notebook 3-3 的核心实验设计
    """
    from sklearn.model_selection import train_test_split as tts

    n_total = len(X_real)
    # 固定划分验证集
    indices = np.arange(n_total)
    train_idx, test_idx = tts(
        indices, test_size=test_size,
        random_state=random_state, stratify=y_real,
    )
    X_real_train_pool = X_real[train_idx]
    y_real_train_pool = y_real[train_idx]
    X_real_test = X_real[test_idx]
    y_real_test = y_real[test_idx]

    # 从训练池中取比例
    n_train = max(1, int(len(train_idx) * train_pool_ratio))
    X_baseline = X_real_train_pool[:n_train]
    y_baseline = y_real_train_pool[:n_train]

    results = {}

    # 1. Baseline
    res_base = train_rf_single(X_baseline, y_baseline, X_real_test, y_real_test, n_estimators, random_state)
    results["Baseline"] = {"OA": res_base["OA"], "Kappa": res_base["Kappa"], "n_train": len(X_baseline)}

    # 2. GenOnly (如果有生成样本)
    if X_gen is not None and y_gen is not None and len(X_gen) > 0:
        res_gen = train_rf_single(X_gen, y_gen, X_real_test, y_real_test, n_estimators, random_state)
        results["GenOnly"] = {"OA": res_gen["OA"], "Kappa": res_gen["Kappa"], "n_train": len(X_gen)}

        # 3. Combined
        X_combined = np.vstack([X_baseline, X_gen])
        y_combined = np.concatenate([y_baseline, y_gen])
        res_comb = train_rf_single(X_combined, y_combined, X_real_test, y_real_test, n_estimators, random_state)
        results["Combined"] = {"OA": res_comb["OA"], "Kappa": res_comb["Kappa"], "n_train": len(X_combined)}

    results["test_size"] = len(X_real_test)
    results["baseline_n"] = len(X_baseline)
    return results


# ========================== DNN (PyTorch) ==========================

class SimpleDNN(nn.Module):
    """简单 DNN 分类器，对应 notebook 3-3 DNN"""

    def __init__(self, input_dim, n_classes, hidden_dims=(128, 64, 32),
                 dropout=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_dnn(X_train, y_train, X_test, y_test,
              n_classes=None, epochs=100, batch_size=32,
              lr=1e-3, device="cpu", verbose=False) -> dict:
    """DNN 训练"""
    if not HAS_TORCH:
        return {"error": "PyTorch 未安装"}

    if n_classes is None:
        n_classes = len(np.unique(np.concatenate([y_train, y_test])))

    input_dim = X_train.shape[1]
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    model = SimpleDNN(input_dim, n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 转 tensor
    Xt_train = torch.FloatTensor(X_train)
    yt_train = torch.LongTensor(y_train)
    Xt_test = torch.FloatTensor(X_test)
    yt_test = torch.LongTensor(y_test)

    dataset = TensorDataset(Xt_train, yt_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    history = {"train_loss": [], "test_acc": []}
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        history["train_loss"].append(round(epoch_loss / len(loader), 4))

        # 评估
        model.eval()
        with torch.no_grad():
            preds = model(Xt_test.to(device)).argmax(dim=1).cpu().numpy()
            acc = accuracy_score(y_test, preds)
        history["test_acc"].append(round(float(acc), 4))
        model.train()

    # 最终评估
    model.eval()
    with torch.no_grad():
        final_preds = model(Xt_test.to(device)).argmax(dim=1).cpu().numpy()

    return {
        "OA": round(float(accuracy_score(y_test, final_preds)), 4),
        "Kappa": round(float(cohen_kappa_score(y_test, final_preds)), 4),
        "history": history,
        "predictions": final_preds.tolist(),
    }


# ========================== 统一接口 ==========================

class ModelTrainer:
    """模型训练统一入口"""

    def __init__(self, X_real: np.ndarray, y_real: np.ndarray,
                 X_gen: np.ndarray = None, y_gen: np.ndarray = None):
        self.X_real = X_real
        self.y_real = y_real
        self.X_gen = X_gen
        self.y_gen = y_gen

    def run_rf(self, n_estimators=200, test_size=0.30,
               train_pool_ratios=None) -> pd.DataFrame:
        """多比例随机森林评估"""
        ratios = train_pool_ratios or [0.10, 0.20, 0.30, 0.50, 0.70, 1.00]
        rows = []
        for ratio in ratios:
            res = run_rf_experiment(
                self.X_real, self.y_real,
                self.X_gen, self.y_gen,
                test_size=test_size,
                train_pool_ratio=ratio,
                n_estimators=n_estimators,
            )
            row = {"train_pool_ratio": ratio}
            for mode in ["Baseline", "GenOnly", "Combined"]:
                if mode in res:
                    row[f"{mode}_OA"] = res[mode]["OA"]
                    row[f"{mode}_Kappa"] = res[mode]["Kappa"]
            rows.append(row)
        return pd.DataFrame(rows)

    def run_dnn(self, epochs=100, batch_size=32, test_size=0.30,
                train_pool_ratio=0.30) -> dict:
        """DNN 训练"""
        from sklearn.model_selection import train_test_split as tts

        indices = np.arange(len(self.X_real))
        train_idx, test_idx = tts(
            indices, test_size=test_size, stratify=self.y_real,
        )
        X_test = self.X_real[test_idx]
        y_test = self.y_real[test_idx]

        n_train = max(1, int(len(train_idx) * train_pool_ratio))
        X_train = self.X_real[train_idx][:n_train]
        y_train = self.y_real[train_idx][:n_train]

        if self.X_gen is not None and len(self.X_gen) > 0:
            X_train = np.vstack([X_train, self.X_gen])
            y_train = np.concatenate([y_train, self.y_gen])

        return train_dnn(
            X_train.astype(np.float32), y_train,
            X_test.astype(np.float32), y_test,
            epochs=epochs, batch_size=batch_size,
        )
