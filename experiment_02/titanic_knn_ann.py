#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验二：Titanic KNN 与手写 NumPy 神经网络（可复现实验核心脚本）。

用法：python titanic_experiment2_reproducible.py
可通过 --train/--test/--truth/--output 指定数据路径与输出位置。
测试标签只参与预测结束后的评价，不用于清洗统计量、特征标准化或训练。
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

SEED = 20261102
EPOCHS = 2000
HIDDEN = 16
K_VALUES = [3, 5, 7, 11]
LEARNING_RATES = [0.1, 0.01, 0.001, 0.0001]
NUM_COLS = ["Age", "SibSp", "Parch", "LogFare"]
MODEL_COLS = NUM_COLS + [
    "Female", "IsAlone", "HasCabin",
    "Pclass_1", "Pclass_2", "Pclass_3",
    "Embarked_C", "Embarked_Q", "Embarked_S",
]
RAW_COLS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]


# 输入文件可以是不带编号的 CSV，也可以是 Windows Excel 保存的 XLS/XLSX。
# 通过文件头判断真实格式，避免把只是改了后缀的 CSV 当作 Excel 读取。
def find_input_file(folder: Path, stem: str) -> Path:
    pattern = re.compile(rf"^{re.escape(stem)}(?:\s*\(\d+\))?\.(csv|xls|xlsx)$", re.I)
    candidates = [p for p in folder.iterdir() if p.is_file() and pattern.fullmatch(p.name)]
    if not candidates:
        visible = ", ".join(sorted(p.name for p in folder.iterdir() if p.is_file()))
        raise FileNotFoundError(
            f"在 {folder} 中找不到 {stem} 对应的数据文件。\n"
            f"可接受：{stem}.csv / {stem}.xls / {stem}.xlsx，"
            f"也支持名称末尾的 (1)、(2) 等编号。\n"
            f"当前文件夹中的文件：{visible}"
        )
    def priority(p: Path):
        no_number = p.stem.lower() == stem.lower()
        suffix_order = {".csv": 0, ".xlsx": 1, ".xls": 2}
        return (not no_number, suffix_order.get(p.suffix.lower(), 3), p.name.lower())
    return sorted(candidates, key=priority)[0]


def read_data_file(path: Path) -> pd.DataFrame:
    # 真实 XLS 为 OLE 复合文档，真实 XLSX 为 ZIP；其余按文本 CSV 读取。
    with path.open("rb") as fp:
        header = fp.read(8)
    if header.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        try:
            return pd.read_excel(path, engine="xlrd")
        except ImportError as exc:
            raise RuntimeError(
                f"{path.name} 是真正的 .xls 文件，请在当前 Python 环境中执行：\n"
                "python -m pip install xlrd\n然后重新运行。"
            ) from exc
    if header.startswith(b"PK"):
        try:
            return pd.read_excel(path, engine="openpyxl")
        except ImportError as exc:
            raise RuntimeError(
                f"{path.name} 是真正的 Excel .xlsx 文件，请在当前 Python 环境中执行：\n"
                "python -m pip install openpyxl\n然后重新运行。"
            ) from exc
    for encoding in ("utf-8-sig", "gb18030", "utf-16"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeError:
            continue
    raise ValueError(f"无法识别文件编码：{path}，请另存为 CSV UTF-8 后重试。")


def sanitize(raw: pd.DataFrame) -> pd.DataFrame:
    """仅执行不依赖目标标签或数据分布的固定清洗规则。"""
    d = raw[RAW_COLS].copy()
    cls_map = {"1": "1", "first": "1", "2": "2", "second": "2", "3": "3", "third": "3"}
    sex_map = {"male": "male", "man": "male", "m": "male",
               "female": "female", "woman": "female", "f": "female"}
    port_map = {"s": "S", "southampton": "S",
                "c": "C", "cherbourg": "C",
                "q": "Q", "queenstown": "Q"}
    d["Pclass"] = d["Pclass"].astype("string").str.strip().str.lower().map(cls_map)
    d["Sex"] = d["Sex"].astype("string").str.strip().str.lower().map(sex_map)
    d["Embarked"] = d["Embarked"].astype("string").str.strip().str.lower().map(port_map)
    for col, lo, hi in [("Age", 0, 100), ("SibSp", 0, 8),
                        ("Parch", 0, 6), ("Fare", 0, 600)]:
        values = pd.to_numeric(d[col], errors="coerce")
        d[col] = values.where(values.between(lo, hi))
    cabin = d["Cabin"].astype("string").str.strip().str.upper()
    deck = cabin.str[0].where(cabin.str[0].isin(list("ABCDEFGT")), "Unknown")
    d["Cabin"] = deck.fillna("Unknown")  # 舱号改成较稳健的甲板类别
    return d


def quality_table(raw: pd.DataFrame, sanitized: pd.DataFrame, filled: pd.DataFrame) -> dict:
    out = {}
    for c in RAW_COLS:
        before = raw[c]
        clean = sanitized[c]
        after = filled[c]
        invalid = int((before.notna() & clean.isna()).sum())
        # “UNKNOWN” 为舱位未知的字符串，不计为真正客舱信息。
        if c == "Cabin":
            invalid = int(before.notna().sum() - clean.ne("Unknown").sum())
        out[c] = {
            "missing_before": int(before.isna().sum()),
            "unique_before": int(before.nunique(dropna=True)),
            "invalid_nonnull": invalid,
            "missing_after_validation": int(clean.isna().sum()),
            "missing_after": int(after.isna().sum()),
            "unique_after": int(after.nunique(dropna=True)),
        }
    return out


def fit_imputation(clean_train: pd.DataFrame) -> dict:
    """所有需要学习的填补统计量只根据 train 计算。"""
    d = clean_train.copy()
    return {
        "pclass_mode": str(d["Pclass"].mode().iloc[0]),
        "sex_mode": str(d["Sex"].mode().iloc[0]),
        "embarked_mode": str(d["Embarked"].mode().iloc[0]),
        "age_median": float(d["Age"].median()),
        "age_by_group": {
            f"{pc}|{sx}": float(med)
            for (pc, sx), med in d.groupby(["Pclass", "Sex"])["Age"].median().items()
            if pd.notna(med)
        },
        "fare_median": float(d["Fare"].median()),
        "fare_by_class": {str(pc): float(med) for pc, med in d.groupby("Pclass")["Fare"].median().items()},
        "sibsp_median": float(d["SibSp"].median()),
        "parch_median": float(d["Parch"].median()),
    }


def fill_missing(clean: pd.DataFrame, st: dict) -> pd.DataFrame:
    d = clean.copy()
    d["Pclass"] = d["Pclass"].fillna(st["pclass_mode"])
    d["Sex"] = d["Sex"].fillna(st["sex_mode"])
    d["Embarked"] = d["Embarked"].fillna(st["embarked_mode"])
    groups = d["Pclass"] + "|" + d["Sex"]
    d["Age"] = d["Age"].fillna(groups.map(st["age_by_group"])).fillna(st["age_median"])
    d["Fare"] = d["Fare"].fillna(d["Pclass"].map(st["fare_by_class"])).fillna(st["fare_median"])
    d["SibSp"] = d["SibSp"].fillna(st["sibsp_median"])
    d["Parch"] = d["Parch"].fillna(st["parch_median"])
    d["Cabin"] = d["Cabin"].fillna("Unknown")
    assert not d.isna().any().any(), "清洗后仍有缺失值"
    return d


def make_features(d: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=d.index)
    x["Age"] = d["Age"].astype(float)
    x["SibSp"] = d["SibSp"].astype(float)
    x["Parch"] = d["Parch"].astype(float)
    x["LogFare"] = np.log1p(d["Fare"].astype(float))
    x["Female"] = d["Sex"].eq("female").astype(float)
    x["IsAlone"] = d["SibSp"].add(d["Parch"]).eq(0).astype(float)
    x["HasCabin"] = d["Cabin"].ne("Unknown").astype(float)
    for cl in ["1", "2", "3"]:
        x[f"Pclass_{cl}"] = d["Pclass"].eq(cl).astype(float)
    for port in ["C", "Q", "S"]:
        x[f"Embarked_{port}"] = d["Embarked"].eq(port).astype(float)
    return x.loc[:, MODEL_COLS]


class NumpyANN:
    """13 -> 16(ReLU) -> 1(Sigmoid); 交叉熵，完整手写前向和反向传播。"""
    def __init__(self, input_dim: int, seed: int = SEED):
        rng = np.random.default_rng(seed)
        self.W1 = rng.standard_normal((input_dim, HIDDEN)) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((1, HIDDEN))
        self.W2 = rng.standard_normal((HIDDEN, 1)) * np.sqrt(1.0 / HIDDEN)
        self.b2 = np.zeros((1, 1))

    def forward(self, x: np.ndarray):
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)  # ReLU
        logits = a1 @ self.W2 + self.b2
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -35, 35)))
        return z1, a1, logits, prob

    def train(self, x: np.ndarray, y: np.ndarray, lr: float, epochs: int = EPOCHS):
        n = len(y)
        target = y.reshape(-1, 1).astype(float)
        losses = np.empty(epochs, dtype=float)
        for epoch in range(epochs):
            z1, a1, _, prob = self.forward(x)
            dz2 = (prob - target) / n
            dw2 = a1.T @ dz2
            db2 = dz2.sum(axis=0, keepdims=True)
            dz1 = (dz2 @ self.W2.T) * (z1 > 0)
            dw1 = x.T @ dz1
            db1 = dz1.sum(axis=0, keepdims=True)
            self.W2 -= lr * dw2
            self.b2 -= lr * db2
            self.W1 -= lr * dw1
            self.b1 -= lr * db1
            # 用 logits 计算稳定的二分类交叉熵
            logits_new = self.forward(x)[2]
            losses[epoch] = np.mean(np.logaddexp(0, logits_new) - target * logits_new)
        return losses

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.forward(x)[3].reshape(-1) >= 0.5).astype(int)


def run(train_file: Path, test_file: Path, truth_file: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"读取训练集：{train_file.name}")
    print(f"读取测试集：{test_file.name}")
    print(f"读取教师标签：{truth_file.name}")
    raw_train = read_data_file(train_file)
    raw_test = read_data_file(test_file)
    truth = read_data_file(truth_file)
    if len(raw_test) != len(truth) or list(truth.columns) != ["Survived"]:
        raise ValueError("测试特征与教师标签须逐行对应且行数相同。")
    if not set(raw_train["Survived"].unique()).issubset({0, 1}):
        raise ValueError("训练标签须为 0/1")
    y_train = raw_train["Survived"].to_numpy(dtype=int)
    y_test = truth["Survived"].to_numpy(dtype=int)  # 仅用来计算最后的准确率

    clean_train, clean_test = sanitize(raw_train), sanitize(raw_test)
    imputer_stats = fit_imputation(clean_train)
    filled_train = fill_missing(clean_train, imputer_stats)
    filled_test = fill_missing(clean_test, imputer_stats)
    quality = {
        "train": quality_table(raw_train, clean_train, filled_train),
        "test": quality_table(raw_test, clean_test, filled_test),
    }
    x_train_df = make_features(filled_train)
    x_test_df = make_features(filled_test)
    scaler = StandardScaler()
    x_train_df.loc[:, NUM_COLS] = scaler.fit_transform(x_train_df[NUM_COLS])
    x_test_df.loc[:, NUM_COLS] = scaler.transform(x_test_df[NUM_COLS])
    x_train, x_test = x_train_df.to_numpy(dtype=float), x_test_df.to_numpy(dtype=float)

    knn_rows = []
    for k in K_VALUES:
        model = KNeighborsClassifier(n_neighbors=k, weights="uniform", metric="euclidean",
                                     algorithm="brute", n_jobs=1)
        model.fit(x_train, y_train)
        _ = model.predict(x_test)  # 预热；仅测预测阶段
        durations = []
        for _ in range(30):
            start = time.perf_counter()
            pred = model.predict(x_test)
            durations.append(time.perf_counter() - start)
        knn_rows.append({"k": k, "accuracy": float(np.mean(pred == y_test)),
                         "correct": int(np.sum(pred == y_test)),
                         "pred_seconds_median": float(np.median(durations)),
                         "pred_seconds_min": float(np.min(durations)),
                         "pred_seconds_max": float(np.max(durations))})
    best_knn = sorted(knn_rows, key=lambda r: (-r["accuracy"], r["pred_seconds_median"]))[0]

    ann_rows = []
    curves = {}
    for lr in LEARNING_RATES:
        model = NumpyANN(x_train.shape[1], seed=SEED)  # 每组相同的初始化
        losses = model.train(x_train, y_train, lr=lr)
        pred = model.predict(x_test)
        train_pred = model.predict(x_train)
        label = f"{lr:g}"
        curves[label] = losses.tolist()
        ann_rows.append({"learning_rate": lr, "accuracy": float(np.mean(pred == y_test)),
                         "correct": int(np.sum(pred == y_test)),
                         "train_accuracy": float(np.mean(train_pred == y_train)),
                         "initial_loss": float(losses[0]), "final_loss": float(losses[-1]),
                         "lowest_loss": float(losses.min())})
    best_ann = sorted(ann_rows, key=lambda r: (-r["accuracy"], r["final_loss"]))[0]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180})
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    colors = ["#22577A", "#38A3A5", "#E09F3E", "#A23B72"]
    for idx, lr in enumerate(LEARNING_RATES):
        loss = curves[f"{lr:g}"]
        ax.plot(np.arange(1, EPOCHS + 1), loss, label=f"learning rate = {lr:g}",
                color=colors[idx], linewidth=1.8)
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy loss",
           title="ANN training loss under four learning rates")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "figure_2_ann_loss.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 3.7))
    ax.plot([r["k"] for r in knn_rows], [r["accuracy"] * 100 for r in knn_rows],
            marker="o", markersize=7, linewidth=2, color="#22577A")
    for r in knn_rows:
        ax.annotate(f'{r["accuracy"]*100:.2f}%', (r["k"], r["accuracy"]*100),
                    xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    ax.set(xlabel="Number of neighbors (k)", ylabel="Test accuracy (%)",
           title="KNN test accuracy across specified k values", xticks=K_VALUES)
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(output_dir / "figure_1_knn_accuracy.png", bbox_inches="tight")
    plt.close(fig)

    result = {
        "experiment": "Titanic KNN and hand-written NumPy ANN",
        "random_seed": SEED, "ann_epochs": EPOCHS, "ann_hidden": HIDDEN,
        "train_rows": int(len(raw_train)), "test_rows": int(len(raw_test)),
        "train_survived": int(y_train.sum()), "test_survived": int(y_test.sum()),
        "test_majority_baseline": float(np.bincount(y_test).max() / len(y_test)),
        "model_features": MODEL_COLS, "quality": quality, "imputer_stats": imputer_stats,
        "knn": knn_rows, "best_knn": best_knn,
        "ann": ann_rows, "best_ann": best_ann,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__},
        "note": "test labels used for accuracy only; row order is assumed matched as no passenger key is supplied",
    }
    (output_dir / "experiment_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(knn_rows).to_csv(output_dir / "knn_results.csv", index=False)
    pd.DataFrame(ann_rows).to_csv(output_dir / "ann_results.csv", index=False)
    print(f"TRAIN={len(raw_train)}  TEST={len(raw_test)}  FEATURES={len(MODEL_COLS)}")
    print("KNN:\n", pd.DataFrame(knn_rows).to_string(index=False))
    print("ANN:\n", pd.DataFrame(ann_rows).to_string(index=False))
    print("BEST KNN:", best_knn)
    print("BEST ANN:", best_ann)
    print("Outputs:", output_dir.resolve())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument("--train", type=Path, default=None)
    parser.add_argument("--test", type=Path, default=None)
    parser.add_argument("--truth", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=root / "titanic_experiment_outputs")
    args = parser.parse_args()
    train = args.train if args.train else find_input_file(root, "titanic_student_train_polluted")
    test = args.test if args.test else find_input_file(root, "titanic_student_test_polluted")
    truth = args.truth if args.truth else find_input_file(root, "titanic_teacher_test_ground_truth")
    run(train, test, truth, args.output)
