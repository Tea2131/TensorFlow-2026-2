"""라인별 TCI 모델 학습·비교.

입력 x = [minute, 라인별 누적 격차 피처],  출력 y = 정규화 (골드+경험치) 격차
분할: matchId 기준 80/20 (같은 경기의 양 관점·모든 분이 한쪽에만 들어가도록)
비교 모델: Ridge 회귀 / RandomForest / HistGradientBoosting / (LightGBM) / MLP
손실·평가: MSE(학습 손실), RMSE, MAE, R², 분(minute)별 RMSE
"""
import argparse, json, os, time
# Windows: LightGBM 을 sklearn 보다 먼저 불러와야 한다.
# 순서가 반대면 두 패키지의 OpenMP 런타임이 충돌해 학습 중 access violation 으로 멈춘다.
try:
    import lightgbm  # noqa: F401
except ImportError:
    pass
import joblib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (LANES, MODEL_DIR, PROCESSED_DIR, RESULT_DIR, SEED,
                    TARGET_COMPONENTS, feature_columns)
from io_utils import load_table
from target import TargetNormalizer


def build_models():
    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": RandomForestRegressor(n_estimators=200, min_samples_leaf=20,
                                              max_samples=0.3, n_jobs=-1, random_state=SEED),
        "HistGBM": HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05,
                                                 max_leaf_nodes=63, early_stopping=True,
                                                 random_state=SEED),
        "MLP": make_pipeline(StandardScaler(),
                             MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-4,
                                          batch_size=1024, early_stopping=True,
                                          max_iter=200, random_state=SEED)),
    }
    try:
        from lightgbm import LGBMRegressor
        models["LightGBM"] = LGBMRegressor(n_estimators=1000, learning_rate=0.05,
                                           num_leaves=63, subsample=0.8, subsample_freq=1,
                                           colsample_bytree=0.8, random_state=SEED,
                                           verbose=-1)
    except ImportError:
        pass
    return models


def metrics(y, p):
    mse = mean_squared_error(y, p)
    return {"MSE": mse, "RMSE": np.sqrt(mse), "MAE": mean_absolute_error(y, p),
            "R2": r2_score(y, p)}


def run_lane(lane, sample_matches=None, only=None):
    df = load_table(os.path.join(PROCESSED_DIR, lane))
    if sample_matches:
        keep = pd.Series(df.matchId.unique()).sample(
            min(sample_matches, df.matchId.nunique()), random_state=SEED)
        df = df[df.matchId.isin(keep)]
    feats = feature_columns(lane)
    tr_idx, te_idx = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED)
                          .split(df, groups=df.matchId))
    tr, te = df.iloc[tr_idx], df.iloc[te_idx]
    norm = TargetNormalizer(TARGET_COMPONENTS[lane]).fit(tr)
    ytr, yte = norm.transform(tr), norm.transform(te)
    Xtr, Xte = tr[feats].to_numpy(float), te[feats].to_numpy(float)

    results, preds, fitted = [], {}, {}
    for name, model in build_models().items():
        if only and name not in only:
            continue
        t0 = time.time()
        model.fit(Xtr, ytr)
        p = model.predict(Xte)
        m = metrics(yte, p)
        m.update(model=name, lane=lane, train_sec=round(time.time() - t0, 1),
                 train_RMSE=np.sqrt(mean_squared_error(ytr, model.predict(Xtr))))
        results.append(m); preds[name] = p; fitted[name] = model
        print(f"[{lane}] {name:12s} RMSE={m['RMSE']:.4f} R2={m['R2']:.4f} ({m['train_sec']}s)")

    res = pd.DataFrame(results).sort_values("RMSE")
    best = res.iloc[0]["model"]

    # 분(minute)별 RMSE
    by_min = pd.DataFrame({"minute": te.minute.values, "y": yte, **preds})
    rmse_min = by_min.groupby("minute").apply(
        lambda g: pd.Series({n: np.sqrt(((g[n] - g.y) ** 2).mean()) for n in preds}))
    fig, ax = plt.subplots(figsize=(6, 4))
    rmse_min.plot(ax=ax, marker=".")
    ax.set(title=f"{lane}: test RMSE by minute", xlabel="minute", ylabel="RMSE")
    ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, f"rmse_by_minute_{lane}.png"), dpi=120)
    plt.close(fig)

    # 예측 vs 실제 (최종 모델)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    s = np.random.default_rng(SEED).choice(len(yte), min(5000, len(yte)), replace=False)
    ax.scatter(yte[s], preds[best][s], s=3, alpha=.3)
    lim = np.percentile(np.abs(yte), 99.5)
    ax.plot([-lim, lim], [-lim, lim], "r--", lw=1)
    ax.set(title=f"{lane} {best}: predicted vs actual", xlabel="actual y", ylabel="TCI")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, f"pred_vs_actual_{lane}.png"), dpi=120)
    plt.close(fig)

    # 최종 모델 permutation importance
    n = min(20000, len(Xte))
    pi = permutation_importance(fitted[best], Xte[:n], yte[:n], n_repeats=5,
                                random_state=SEED, scoring="neg_root_mean_squared_error")
    imp = pd.DataFrame({"feature": feats, "importance": pi.importances_mean}) \
        .sort_values("importance", ascending=False)
    imp.to_csv(os.path.join(RESULT_DIR, f"importance_{lane}.csv"), index=False)

    joblib.dump({"model": fitted[best], "model_name": best, "features": feats,
                 "normalizer": norm, "lane": lane},
                os.path.join(MODEL_DIR, f"tci_{lane}.joblib"))
    rmse_min.round(4).to_csv(os.path.join(RESULT_DIR, f"rmse_by_minute_{lane}.csv"))
    return res, imp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", nargs="+", default=LANES)
    ap.add_argument("--sample-matches", type=int, help="빠른 실험용 경기 수 샘플링")
    ap.add_argument("--models", nargs="+", help="일부 모델만 실행")
    args = ap.parse_args()
    os.makedirs(RESULT_DIR, exist_ok=True); os.makedirs(MODEL_DIR, exist_ok=True)
    allres = []
    for lane in args.lanes:
        res, imp = run_lane(lane, args.sample_matches, args.models)
        allres.append(res)
        print(f"  best={res.iloc[0]['model']}, top features: "
              f"{', '.join(imp.feature.head(5))}\n")
    out = pd.concat(allres)[["lane", "model", "MSE", "RMSE", "MAE", "R2",
                             "train_RMSE", "train_sec"]]
    out.to_csv(os.path.join(RESULT_DIR, "model_comparison.csv"), index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
