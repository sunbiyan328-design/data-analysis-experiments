"""Titanic 逻辑回归完整独立版（不导入任何自定义 .py 文件）

把此文件与老师提供的两份原始 CSV 放在同一个文件夹，运行：
    python titanic_独立完整版.py

输出：submission2_submit.txt、reserve3_submit.txt
两个输出均为 446 行 0/1；保留之前的候选方案和参数，不额外优化。
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 直接运行脚本时也能保存图片
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / 'titanic_student_train_polluted.csv'
TEST_PATH = ROOT / 'titanic_student_test_polluted.csv'
RANDOM_SEED = 42
C = 0.10                 # L2 正则化系数；C 越小，约束越强
PRED_THRESHOLD = 0.40    # 经训练集交叉验证确定的预测阈值

# 第一部分：识别并修复污染。这里只使用输入特征，绝不借助 Survived 猜测缺失值。
def mark_invalid(data):
    df = data.copy()
    df['Pclass'] = (df['Pclass'].astype('string').str.strip().str.lower()
                    .replace({'first': '1', 'second': '2', 'third': '3'}))
    df['Pclass'] = pd.to_numeric(df['Pclass'], errors='coerce')
    df.loc[~df['Pclass'].isin([1, 2, 3]), 'Pclass'] = np.nan

    df['Sex'] = (df['Sex'].astype('string').str.strip().str.lower()
                 .replace({'m': 'male', 'man': 'male', 'f': 'female', 'woman': 'female'}))
    df.loc[~df['Sex'].isin(['male', 'female']), 'Sex'] = pd.NA

    df['Embarked'] = (df['Embarked'].astype('string').str.strip().str.lower()
                      .replace({'southampton': 's', 'queenstown': 'q', 'cherbourg': 'c'})
                      .str.upper())
    df.loc[~df['Embarked'].isin(['S', 'C', 'Q']), 'Embarked'] = pd.NA

    # 年龄 150/999，票价 9999，亲属数 20/99 等明显是污染项，不是正常上界。
    for field, lower, upper in [('Age', 0, 85), ('Fare', 0, 600),
                                ('SibSp', 0, 8), ('Parch', 0, 6)]:
        df[field] = pd.to_numeric(df[field], errors='coerce')
        df.loc[~df[field].between(lower, upper), field] = np.nan
    df['Cabin'] = (df['Cabin'].astype('string').str.strip().str.upper()
                   .replace({'UNKNOWN': pd.NA, '': pd.NA}))
    return df


def clean_and_engineer(raw, reference):
    """在 reference 上计算填充值，保证验证集/测试集不泄漏到训练过程。"""
    df = mark_invalid(raw)
    ref = mark_invalid(reference)

    # 舱位等级异常：利用训练数据中的典型票价估计等级（仅少数异常记录）。
    fare_medians = ref.groupby('Pclass')['Fare'].median()
    invalid_class = df['Pclass'].isna()
    if invalid_class.any():
        fares = df.loc[invalid_class, 'Fare'].fillna(ref['Fare'].median()).to_numpy()
        distance = np.abs(np.log1p(fares[:, None]) -
                          np.log1p(fare_medians.to_numpy()[None, :]))
        df.loc[invalid_class, 'Pclass'] = fare_medians.index.to_numpy()[distance.argmin(axis=1)]
    df['Pclass'] = df['Pclass'].fillna(ref['Pclass'].mode().iat[0]).astype(int)
    df['Sex'] = df['Sex'].fillna(ref['Sex'].mode().iat[0])
    df['Embarked'] = df['Embarked'].fillna(ref['Embarked'].mode().iat[0])

    # 年龄缺失（含错误值）按“性别 + 舱位等级”训练集分组中位数填补。
    df['AgeMissing'] = df['Age'].isna().astype(int)
    df['FareMissing'] = df['Fare'].isna().astype(int)
    age_group = ref.groupby(['Sex', 'Pclass'])['Age'].median().to_dict()
    sex_age = ref.groupby('Sex')['Age'].median().to_dict()
    global_age = ref['Age'].median()
    estimated_age = [age_group.get((sex, cls), sex_age.get(sex, global_age))
                     for sex, cls in zip(df['Sex'], df['Pclass'])]
    df['Age'] = df['Age'].fillna(pd.Series(estimated_age, index=df.index)).fillna(global_age)

    df['Fare'] = df['Fare'].fillna(df['Pclass'].map(fare_medians)).fillna(ref['Fare'].median())
    for field in ['SibSp', 'Parch']:
        df[field] = df[field].fillna(ref[field].median()).astype(int)

    df['HasCabin'] = df['Cabin'].notna().astype(int)
    df['Cabin'] = df['Cabin'].fillna('Unknown')
    df['Female'] = (df['Sex'] == 'female').astype(int)
    df['Child'] = (df['Age'] < 13).astype(int)
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    df['LogFare'] = np.log1p(df['Fare'])
    df['LogFarePP'] = np.log1p(df['Fare'] / df['FamilySize'])

    # 保留原始 CSV 的列及顺序，供老师查看数据清洗结果。
    origin_columns = list(raw.columns)
    cleaned_same_format = df[origin_columns].copy()

    # 模型必须接收数字：类别变量独热编码，构造少量有意义的交互特征。
    X = pd.DataFrame(index=df.index)
    for col in ['Female', 'Age', 'SibSp', 'Parch', 'LogFare', 'FamilySize',
                'IsAlone', 'AgeMissing', 'FareMissing', 'HasCabin']:
        X[col] = df[col]
    for cls in [2, 3]:
        X[f'Pclass_{cls}'] = (df['Pclass'] == cls).astype(int)
    for port in ['C', 'Q']:
        X[f'Embarked_{port}'] = (df['Embarked'] == port).astype(int)
    X['Female_x_Pclass2'] = df['Female'] * (df['Pclass'] == 2)
    X['Female_x_Pclass3'] = df['Female'] * (df['Pclass'] == 3)
    X['Boy'] = df['Child'] * (1 - df['Female'])
    X['Girl'] = df['Child'] * df['Female']
    X['AgeSquared'] = (df['Age'] / 30) ** 2
    X['Age_x_Female'] = df['Age'] * df['Female']
    X['LogFarePP'] = df['LogFarePP']
    X['FamilySmall'] = df['FamilySize'].isin([2, 3, 4]).astype(int)
    X['FamilyLarge'] = (df['FamilySize'] >= 5).astype(int)
    X['MalePclass3Child'] = ((1 - df['Female']) * (df['Pclass'] == 3) * df['Child'])
    return cleaned_same_format, X.astype(float)


# 第二部分：先用 5 折交叉验证估计泛化能力。这里只使用训练集的标签。
def cross_validate(train_df):
    y = train_df['Survived'].to_numpy().astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    probability = np.zeros(len(train_df))
    for train_idx, val_idx in cv.split(train_df, y):
        fit_part = train_df.iloc[train_idx].reset_index(drop=True)
        val_part = train_df.iloc[val_idx].reset_index(drop=True)
        _, X_fit = clean_and_engineer(fit_part, fit_part)
        _, X_val = clean_and_engineer(val_part, fit_part)
        scaler = StandardScaler()
        XX = scaler.fit_transform(X_fit)
        VV = scaler.transform(X_val)
        # 这里只用 sklearn 快速验证逻辑回归特征方案；下面三种 GD 均手写实现。
        model = LogisticRegression(C=C, max_iter=2000, random_state=RANDOM_SEED)
        model.fit(XX, y[train_idx])
        probability[val_idx] = model.predict_proba(VV)[:, 1]
    return {
        'cv_accuracy': accuracy_score(y, probability >= PRED_THRESHOLD),
        'cv_auc': roc_auc_score(y, probability),
        'cv_logloss': log_loss(y, probability),
    }


# 第三部分：真正从零实现 Logistic Regression 的交叉熵损失 + 三种梯度下降。
def sigmoid(z):
    z = np.clip(z, -35, 35)   # 防止浮点溢出
    return 1 / (1 + np.exp(-z))


def calculate_loss(X, y, weights, alpha):
    z = X @ weights
    # logaddexp 计算交叉熵，在极端概率下比直接取 log 稳定。
    data_loss = np.mean(np.logaddexp(0, z) - y * z)
    return data_loss + 0.5 * alpha * np.sum(weights[1:] ** 2)


def gradient_descent(X, y, method='BGD', epochs=250, learning_rate=0.2,
                     batch_size=32, alpha=0.01, seed=42):
    """三种优化法区别仅在于一次梯度计算使用多少训练样本。"""
    rng = np.random.default_rng(seed)
    n, p = X.shape
    w = np.zeros(p)
    losses = [calculate_loss(X, y, w, alpha)]
    if method == 'BGD':
        batch_size = n
    elif method == 'SGD':
        batch_size = 1
    elif method != 'Mini-batch GD':
        raise ValueError('method 必须是 BGD / SGD / Mini-batch GD')

    for epoch in range(epochs):
        order = np.arange(n) if method == 'BGD' else rng.permutation(n)
        for first in range(0, n, batch_size):
            positions = order[first:first + batch_size]
            batch_X, batch_y = X[positions], y[positions]
            error = sigmoid(batch_X @ w) - batch_y
            grad = batch_X.T @ error / len(positions)
            grad[1:] += alpha * w[1:]  # 不惩罚截距项
            w -= learning_rate * grad
        # 横轴统一用 epoch，保证三条曲线可比较；此处每轮计算完整训练集的 loss。
        losses.append(calculate_loss(X, y, w, alpha))
    return w, np.array(losses)




# === 主程序：读取数据、清洗、训练及保存候选提交 ===
ROOT = Path(__file__).resolve().parent
train = pd.read_csv(ROOT / 'titanic_student_train_polluted.csv')
test = pd.read_csv(ROOT / 'titanic_student_test_polluted.csv')
_, X_train = clean_and_engineer(train, train)
_, X_test = clean_and_engineer(test, train)
y = train['Survived'].to_numpy(dtype=float)

configs = {
    'submission2': {
        'drop': ['SibSp', 'Parch', 'LogFarePP', 'AgeSquared'],
        'C': 0.03, 'threshold': 0.48
    },
    'reserve3': {
        'features': ['Female', 'Age', 'LogFare', 'Pclass_2', 'Pclass_3',
                     'Embarked_C', 'Embarked_Q', 'IsAlone', 'FamilySmall',
                     'FamilyLarge', 'HasCabin', 'Boy', 'Girl',
                     'Female_x_Pclass2', 'Female_x_Pclass3'],
        'C': 0.3, 'threshold': 0.45
    }
}

for name, cfg in configs.items():
    cols = cfg.get('features') or [c for c in X_train.columns if c not in cfg['drop']]
    scaler = StandardScaler()
    fit_X = scaler.fit_transform(X_train[cols])
    pred_X = scaler.transform(X_test[cols])
    fit_X = np.column_stack([np.ones(len(fit_X)), fit_X])
    pred_X = np.column_stack([np.ones(len(pred_X)), pred_X])

    weights, loss_history = gradient_descent(
        fit_X, y, method='BGD', epochs=2200,
        learning_rate=0.2, alpha=1/(len(y)*cfg['C']), seed=42
    )
    probabilities = sigmoid(pred_X @ weights)
    labels = (probabilities >= cfg['threshold']).astype(int)
    destination = ROOT / f'{name}_submit.txt'
    destination.write_text('\n'.join(map(str, labels)) + '\n', encoding='utf-8')
    assert len(labels) == len(test) == 446
    print(f'{name}: {destination.name} | Loss={loss_history[-1]:.5f} | 预测存活人数={labels.sum()}')
