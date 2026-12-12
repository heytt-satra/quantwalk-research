import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBRegressor

from .research import FEATURES, Fold

MODELS = ("zero", "mean", "ridge", "xgboost", "mlp")


def neural_prediction(x, y, x_test, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.03)
    features = torch.tensor(x, dtype=torch.float32)
    targets = torch.tensor(y, dtype=torch.float32)
    for _ in range(30):
        optimizer.zero_grad()
        loss = nn.functional.smooth_l1_loss(model(features).flatten(), targets)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        return model(torch.tensor(x_test, dtype=torch.float32)).flatten().numpy()


def forecast(fold: Fold, seed: int) -> tuple[pd.DataFrame, dict]:
    train, test = fold.train, fold.test
    scaler = StandardScaler().fit(train[FEATURES])
    x = scaler.transform(train[FEATURES])
    x_test = scaler.transform(test[FEATURES])
    y = train.target.to_numpy()
    center = y.mean()
    scale = max(y.std(), 1e-8)
    standardized = (y - center) / scale
    ridge = Ridge(alpha=20).fit(x, standardized)
    tree = XGBRegressor(
        n_estimators=60,
        max_depth=2,
        learning_rate=0.04,
        reg_lambda=8,
        min_child_weight=8,
        n_jobs=1,
        random_state=seed,
        tree_method="hist",
    )
    tree.fit(x, standardized)
    result = test[["entry", "exit", "vol_20", "target"]].copy()
    result["fold"] = fold.number
    result["zero"] = 0.0
    result["mean"] = center
    result["ridge"] = center + scale * ridge.predict(x_test)
    result["xgboost"] = center + scale * tree.predict(x_test)
    result["mlp"] = center + scale * neural_prediction(x, standardized, x_test, seed)
    if not np.isfinite(result[list(MODELS)]).all().all():
        raise ValueError("nonfinite model prediction")
    audit = dict(
        fold=fold.number,
        train_start=str(train.index[0].date()),
        train_end=str(train.index[-1].date()),
        last_label_exit=str(train.exit.max().date()),
        first_decision=str(test.index[0].date()),
        last_decision=str(test.index[-1].date()),
        train_count=len(train),
        test_count=len(test),
        target_mean=center,
        target_scale=scale,
        feature_order=FEATURES,
        feature_mean=scaler.mean_.tolist(),
        feature_scale=scaler.scale_.tolist(),
    )
    return result, audit
