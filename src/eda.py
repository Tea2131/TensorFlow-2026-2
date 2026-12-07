"""탐색적 데이터 분석(EDA): 보고서 1.3절의 수치와 그림을 만든다.

  python eda.py --raw-dir "D:/matchdata_gz"     # 원본 경기 정보까지 분석 (수 분)
  python eda.py                                 # 피처 테이블(data/processed)만 분석

출력 (results/)
  eda_raw.png          경기 시간 분포, 진영별 승률
  eda_gap_std.png      분별 골드·경험치 격차의 표준편차 (정규화가 필요한 이유)
  eda_gap_winloss.png  승리/패배 진영의 분별 평균 골드 격차
  eda_gap_hist15.png   15분 골드 격차 분포 (라인별)
  eda_label_hist.png   정규화 타겟 y(라벨) 분포
  eda_corr15.csv       15분 시점 피처와 y 의 상관계수
  eda_summary.csv      위 그림의 핵심 수치
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import LANES, PROCESSED_DIR, RESULT_DIR, LANE_FEATURES
from io_utils import load_table
from target import TargetNormalizer


def raw_eda(raw_dir, summary):
    from features import find_pairs, load_json
    rows = []
    for msrc, _ in find_pairs(raw_dir):
        for m in load_json(msrc):
            info = m["info"]
            dur = info.get("gameDuration", 0)
            dur = dur // 1000 if dur > 100000 else dur
            blue = next((t for t in info.get("teams", []) if t.get("teamId") == 100), None)
            if blue is None:
                blue_win = next((p["win"] for p in info["participants"] if p["teamId"] == 100), None)
            else:
                blue_win = blue.get("win")
            rows.append({"matchId": m["metadata"]["matchId"], "dur_min": dur / 60,
                         "queue": info.get("queueId"), "blue_win": blue_win})
    d = pd.DataFrame(rows).drop_duplicates("matchId")
    solo = d[d.queue == 420]
    summary += [("전체 경기", len(d)), ("솔로랭크 경기", len(solo)),
                ("경기 시간 평균(분)", solo.dur_min.mean()),
                ("경기 시간 중앙값(분)", solo.dur_min.median()),
                ("경기 시간 최소(분)", solo.dur_min.min()),
                ("경기 시간 최대(분)", solo.dur_min.max()),
                ("블루 진영 승률", solo.blue_win.mean())]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(solo.dur_min, bins=np.arange(20, solo.dur_min.max() + 1, 1), color="#4C72B0")
    ax[0].axvline(solo.dur_min.median(), color="r", ls="--", lw=1,
                  label=f"median {solo.dur_min.median():.1f} min")
    ax[0].set(title="game duration (solo rank)", xlabel="minutes", ylabel="games")
    ax[0].legend()
    wr = solo.blue_win.mean()
    ax[1].bar(["BLUE", "RED"], [wr, 1 - wr], color=["#4C72B0", "#C44E52"])
    ax[1].axhline(.5, color="gray", lw=.8)
    ax[1].set(title="win rate by side", ylim=(0.4, 0.6))
    for i, v in enumerate([wr, 1 - wr]):
        ax[1].text(i, v + .003, f"{v:.3f}", ha="center")
    fig.tight_layout(); fig.savefig(os.path.join(RESULT_DIR, "eda_raw.png"), dpi=120)
    plt.close(fig)


def processed_eda(summary):
    std_rows, wl_rows, corr_rows, label = [], [], [], {}
    fig_h, ax_h = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    for i, lane in enumerate(LANES):
        df = load_table(os.path.join(PROCESSED_DIR, lane))
        if i == 0:
            summary += [("경기 수(피처 테이블)", df.matchId.nunique()),
                        ("라인별 행 수", len(df)),
                        ("분석 구간(분)", f"{df.minute.min()}~{df.minute.max()}")]
        s = df.groupby("minute")[["d_gold", "d_xp"]].std()
        s["lane"] = lane
        std_rows.append(s.reset_index())
        blue = df[df.side == "BLUE"]          # 양 관점이 대칭이므로 한쪽만 사용
        w = blue.assign(gap=np.where(blue.win == 1, blue.d_gold, -blue.d_gold)) \
            .groupby("minute").gap.mean()     # 승리 팀 관점의 평균 골드 격차
        wl_rows.append(pd.DataFrame({"minute": w.index, "lane": lane, "winner_gold_gap": w.values}))
        g15 = blue[blue.minute == 15].d_gold
        ax_h[i].hist(g15.clip(-6000, 6000), bins=60, color="#55A868")
        ax_h[i].set(title=f"{lane} gold gap @15", xlabel="gold (blue - red)")
        y = TargetNormalizer(["gold", "xp"]).fit(df).transform(df)
        label[lane] = y
        d15 = df[df.minute == 15].assign(y=y[df.minute.values == 15])
        for f in LANE_FEATURES[lane]:
            corr_rows.append({"lane": lane, "feature": f,
                              "corr_with_y@15": d15[f"d_{f}"].corr(d15.y)})
        summary += [(f"{lane} 15분 골드 격차 표준편차", g15.std()),
                    (f"{lane} 15분 골드 격차 |≥1000| 비율", (g15.abs() >= 1000).mean()),
                    (f"{lane} 승리 팀 평균 골드 격차 @10", w.loc[10]),
                    (f"{lane} 승리 팀 평균 골드 격차 @20", w.loc[20]),
                    (f"{lane} y 평균", y.mean()), (f"{lane} y 표준편차", y.std())]
    ax_h[0].set_ylabel("lane-games"); fig_h.tight_layout()
    fig_h.savefig(os.path.join(RESULT_DIR, "eda_gap_hist15.png"), dpi=120); plt.close(fig_h)

    std = pd.concat(std_rows)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for lane, g in std.groupby("lane", sort=False):
        ax[0].plot(g.minute, g.d_gold, marker=".", label=lane)
        ax[1].plot(g.minute, g.d_xp, marker=".", label=lane)
    ax[0].set(title="std of gold gap by minute", xlabel="minute")
    ax[1].set(title="std of XP gap by minute", xlabel="minute")
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RESULT_DIR, "eda_gap_std.png"), dpi=120)
    plt.close(fig)
    for lane, g in std.groupby("lane", sort=False):
        g = g.set_index("minute")
        summary += [(f"{lane} 골드 격차 std 3분", g.d_gold.loc[3]),
                    (f"{lane} 골드 격차 std 20분", g.d_gold.loc[20]),
                    (f"{lane} 경험치 격차 std 3분", g.d_xp.loc[3]),
                    (f"{lane} 경험치 격차 std 20분", g.d_xp.loc[20])]

    wl = pd.concat(wl_rows)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for lane, g in wl.groupby("lane", sort=False):
        ax.plot(g.minute, g.winner_gold_gap, marker=".", label=lane)
    ax.axhline(0, color="gray", lw=.8)
    ax.set(title="mean lane gold gap of the winning team", xlabel="minute", ylabel="gold")
    ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "eda_gap_winloss.png"), dpi=120); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    for i, lane in enumerate(LANES):
        ax[i].hist(np.clip(label[lane], -4, 4), bins=80, color="#8172B2")
        ax[i].set(title=f"{lane} label y", xlabel="y (std units)")
    fig.tight_layout(); fig.savefig(os.path.join(RESULT_DIR, "eda_label_hist.png"), dpi=120)
    plt.close(fig)
    pd.DataFrame(corr_rows).to_csv(os.path.join(RESULT_DIR, "eda_corr15.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", help="원본 match/timeline 폴더 (주면 경기 시간·진영 승률도 분석)")
    a = ap.parse_args()
    os.makedirs(RESULT_DIR, exist_ok=True)
    summary = []
    if a.raw_dir:
        raw_eda(a.raw_dir, summary)
    processed_eda(summary)
    out = pd.DataFrame(summary, columns=["항목", "값"])
    out.to_csv(os.path.join(RESULT_DIR, "eda_summary.csv"), index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
