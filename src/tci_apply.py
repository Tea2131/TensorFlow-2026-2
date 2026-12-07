"""TCI 활용 (보고서 4장)

1) 경기별 TCI 곡선      : 특정 matchId·라인의 분 단위 TCI vs 실제 y
2) 소환사별 TCI 프로파일 : 10/15/20분 평균 TCI, 평균 잔차(실제 y - TCI), 승률
3) TCI 구간별 승률       : 15분 TCI 10분위별 승률 → 지표의 해석 가능성 확인
4) 챔피언별 평균 TCI
잔차 = 실제 성과 - 과정(행동)으로 기대되는 성과. 양수면 같은 행동 대비 더 많은
자원을 얻었다는 뜻(효율), 음수면 행동 대비 자원 전환이 덜 됐다는 뜻으로 해석한다.
"""
import argparse, os
# Windows: 저장된 LightGBM 모델을 쓰려면 sklearn 보다 먼저 불러와야 한다 (OpenMP 충돌 방지).
try:
    import lightgbm  # noqa: F401
except ImportError:
    pass
import joblib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import LANES, MODEL_DIR, PROCESSED_DIR, RESULT_DIR
from io_utils import load_table


def score_lane(lane):
    b = joblib.load(os.path.join(MODEL_DIR, f"tci_{lane}.joblib"))
    df = load_table(os.path.join(PROCESSED_DIR, lane))
    df["TCI"] = b["model"].predict(df[b["features"]].to_numpy(float))
    df["y"] = b["normalizer"].transform(df)
    df["resid"] = df.y - df.TCI
    return df


def explode_players(df):
    """BOTTOM 은 'puuidA,puuidB' / 'Jinx,Lulu' 형태 → 선수 1명당 1행으로 펼친다."""
    return df.assign(puuid=df.puuid.str.split(","),
                     champion=df.champion.str.split(",")).explode(["puuid", "champion"])


def summoner_profile(d, lane, min_games, challengers=None):
    if challengers:                       # 분석 대상 챌린저만
        n_total = d.puuid.nunique()
        d = d[d.puuid.isin(challengers)]
        print(f"  {lane}: 챌린저 {d.puuid.nunique()}명 매칭 (전체 소환사 {n_total:,}명)")
        if d.empty:
            print(f"  [warn] {lane}: 챌린저 puuid 가 경기 데이터와 하나도 일치하지 않습니다. "
                  "puuid 는 API 키마다 다르므로 같은 키로 받은 목록인지 확인하세요. 프로파일 생략.")
            return pd.DataFrame()
    # 경기별 10/15/20분 TCI (groupby.apply 대신 pivot 으로 빠르게)
    snap = d[d.minute.isin([10, 15, 20])].pivot_table(
        index=["puuid", "matchId"], columns="minute", values="TCI", aggfunc="mean")
    snap = snap.reindex(columns=[10, 15, 20])
    snap.columns = [f"TCI{c}" for c in snap.columns]
    game = d.groupby(["puuid", "matchId"]).agg(resid=("resid", "mean"), win=("win", "first"))
    per_game = game.join(snap).reset_index()
    prof = per_game.groupby("puuid").agg(
        games=("matchId", "count"), TCI10=("TCI10", "mean"), TCI15=("TCI15", "mean"),
        TCI20=("TCI20", "mean"), resid=("resid", "mean"), winrate=("win", "mean"))
    prof = prof[prof.games >= min_games].sort_values("TCI15", ascending=False)
    prof.insert(0, "lane", lane)
    return prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", nargs="+", default=LANES)
    ap.add_argument("--min-games", type=int, default=20)
    ap.add_argument("--match-id", help="TCI 곡선을 그릴 경기")
    ap.add_argument("--challengers", default="data/raw/puuid_challengers.txt",
                    help="챌린저 puuid 목록 (없으면 전체 소환사)")
    args = ap.parse_args()
    challengers = None
    if os.path.exists(args.challengers):
        with open(args.challengers, encoding="utf-8-sig") as f:
            challengers = {l.strip() for l in f if l.strip()}
        print(f"챌린저 puuid {len(challengers)}명 로드")
    else:
        print(f"[warn] {args.challengers} 없음 → 소환사 프로파일에 전체 소환사 포함. "
              "--challengers 로 경로를 지정하세요.")
    os.makedirs(RESULT_DIR, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    profiles, champs = [], []
    lanes = [L for L in args.lanes if os.path.exists(os.path.join(MODEL_DIR, f"tci_{L}.joblib"))]
    for L in set(args.lanes) - set(lanes):
        print(f"[skip] {L}: models/tci_{L}.joblib 없음 → 먼저 python train.py --lanes {L}")
    if not lanes:
        raise SystemExit("학습된 모델이 없습니다. train.py 를 먼저 실행하세요.")
    for lane in lanes:
        df = score_lane(lane)
        # 승/패별 평균 TCI 곡선
        curve = df.groupby(["minute", "win"]).TCI.mean().unstack()
        axes[0].plot(curve.index, curve[1], label=f"{lane} win")
        axes[0].plot(curve.index, curve[0], "--", label=f"{lane} loss",
                     color=axes[0].lines[-1].get_color())
        # 15분 TCI 10분위별 승률
        d15 = df[df.minute == 15].copy()
        d15["decile"] = pd.qcut(d15.TCI, 10, labels=False, duplicates="drop")
        wr = d15.groupby("decile").win.mean()
        axes[1].plot(wr.index + 1, wr.values, marker="o", label=lane)
        players = explode_players(df)
        profiles.append(summoner_profile(players, lane, args.min_games, challengers))
        c = players[players.minute == 15].groupby("champion").agg(
            n=("TCI", "size"), TCI15=("TCI", "mean"), winrate=("win", "mean"))
        c.insert(0, "lane", lane)
        champs.append(c[c.n >= 50].sort_values("TCI15", ascending=False))
        if args.match_id:
            m = df[df.matchId == args.match_id].sort_values("minute")
            if len(m):
                f2, a2 = plt.subplots(figsize=(6, 3.5))
                for side, g in m.groupby("side"):
                    a2.plot(g.minute, g.TCI, label=f"{side} TCI")
                    a2.plot(g.minute, g.y, ":", label=f"{side} actual")
                a2.axhline(0, color="gray", lw=.8)
                a2.set(title=f"{args.match_id} {lane}", xlabel="minute")
                a2.legend(fontsize=8); f2.tight_layout()
                f2.savefig(os.path.join(RESULT_DIR, f"match_{args.match_id}_{lane}.png"), dpi=120)
                plt.close(f2)

    axes[0].axhline(0, color="gray", lw=.8)
    axes[0].set(title="mean TCI by minute (win vs loss)", xlabel="minute", ylabel="TCI")
    axes[1].set(title="win rate by TCI decile @15min", xlabel="TCI decile", ylabel="win rate")
    for a in axes:
        a.grid(alpha=.3); a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "tci_usage.png"), dpi=120)
    pd.concat(profiles).to_csv(os.path.join(RESULT_DIR, "summoner_tci.csv"))
    pd.concat(champs).to_csv(os.path.join(RESULT_DIR, "champion_tci.csv"))
    print("saved: tci_usage.png, summoner_tci.csv, champion_tci.csv")


if __name__ == "__main__":
    main()
