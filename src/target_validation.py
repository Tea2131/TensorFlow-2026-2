"""타겟 변수 후보의 타당성 검증: 각 분(t)에서 후보 y 하나만으로 승패를 얼마나 맞히는가.

후보: gold / xp / gold+xp / gold+xp+dmg (모두 분 단위 정규화)
방법: matchId 기준 GroupKFold(5) 로지스틱 회귀 → 정확도, AUC
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from config import LANES, PROCESSED_DIR, RESULT_DIR
from io_utils import load_table
from target import TargetNormalizer

CANDIDATES = {"gold": ["gold"], "xp": ["xp"], "gold+xp": ["gold", "xp"],
              "gold+xp+dmg": ["gold", "xp", "dmg"]}


def evaluate(df, comps, minutes):
    res = []
    gkf = GroupKFold(n_splits=5)
    for m in minutes:
        d = df[df.minute == m].reset_index(drop=True)
        pred, prob = np.zeros(len(d)), np.zeros(len(d))
        for tr, te in gkf.split(d, groups=d.matchId):
            norm = TargetNormalizer(comps).fit(d.iloc[tr])
            Xtr = norm.transform(d.iloc[tr]).reshape(-1, 1)
            Xte = norm.transform(d.iloc[te]).reshape(-1, 1)
            clf = LogisticRegression().fit(Xtr, d.win.iloc[tr])
            prob[te] = clf.predict_proba(Xte)[:, 1]
            pred[te] = prob[te] > 0.5
        res.append({"minute": m, "accuracy": accuracy_score(d.win, pred),
                    "auc": roc_auc_score(d.win, prob)})
    return pd.DataFrame(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", nargs="+", default=LANES)
    ap.add_argument("--minutes", nargs="+", type=int, default=[5, 10, 15, 20])
    args = ap.parse_args()
    os.makedirs(RESULT_DIR, exist_ok=True)
    rows = []
    for lane in args.lanes:
        df = load_table(os.path.join(PROCESSED_DIR, lane))
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, comps in CANDIDATES.items():
            r = evaluate(df, comps, args.minutes)
            r["lane"], r["target"] = lane, name
            rows.append(r)
            ax.plot(r.minute, r.accuracy, marker="o", label=name)
        ax.set(title=f"{lane}: win prediction accuracy by target", xlabel="minute",
               ylabel="accuracy (GroupKFold=5)")
        ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
        fig.savefig(os.path.join(RESULT_DIR, f"target_validation_{lane}.png"), dpi=120)
        plt.close(fig)
    out = pd.concat(rows)[["lane", "target", "minute", "accuracy", "auc"]]
    out.to_csv(os.path.join(RESULT_DIR, "target_validation.csv"), index=False)
    print(out.pivot_table(index=["lane", "target"], columns="minute",
                          values="accuracy").round(3).to_string())


if __name__ == "__main__":
    main()
