"""파이프라인 동작 확인용 '가짜' Riot 형식 데이터 생성기 (분석 결과에 사용 금지)."""
import argparse, json, os
import numpy as np

POS = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
REGION_XY = {"TOP": (2000, 12000), "JUNGLE": (5000, 9000), "MIDDLE": (7500, 7500),
             "BOTTOM": (12000, 2000), "UTILITY": (12000, 2000)}


def make_match(i, rng, players):
    mid = f"KR_SYN{i:06d}"
    dur_min = int(rng.integers(18, 38))
    pl = rng.choice(len(players), 10, replace=False)
    skill = np.array([players[p] for p in pl]) + rng.normal(0, .5, 10)
    parts = [{"participantId": k + 1, "teamId": 100 if k < 5 else 200,
              "teamPosition": POS[k % 5], "puuid": f"puuid_{pl[k]}",
              "championName": f"Champ{rng.integers(0, 40)}"} for k in range(10)]
    st = {k: dict(gold=500., xp=0., cs=0, jcs=0, dmg=0.) for k in range(1, 11)}
    frames = []
    for m in range(dur_min + 1):
        evs = []
        if m > 0:
            for k in range(1, 11):
                pos, s = POS[(k - 1) % 5], skill[k - 1]
                cs = rng.poisson(max(0, (0.5 if pos in ("JUNGLE", "UTILITY") else 7.5) + .6 * s))
                jcs = rng.poisson(max(0, 4 + .4 * s)) if pos == "JUNGLE" else 0
                st[k]["cs"] += cs; st[k]["jcs"] += jcs
                st[k]["gold"] += 120 + 21 * cs + 35 * jcs + rng.normal(0, 15)
                st[k]["xp"] += 200 + 30 * cs + 60 * jcs + rng.normal(0, 20)
                st[k]["dmg"] += max(0, rng.normal(400 + 80 * s, 150))
                if rng.random() < .6:
                    evs.append({"type": "WARD_PLACED", "creatorId": k, "wardType": "YELLOW_TRINKET"})
                if rng.random() < .15:
                    evs.append({"type": "WARD_KILL", "killerId": k})
            for _ in range(rng.poisson(1.2)):
                w = np.exp(skill); w /= w.sum()
                killer = int(rng.choice(10, p=w)) + 1
                enemies = [j for j in range(1, 11) if (j > 5) != (killer > 5)]
                victim = int(rng.choice(enemies))
                allies = [j for j in range(1, 11) if (j > 5) == (killer > 5) and j != killer]
                ast = [int(a) for a in rng.choice(allies, rng.integers(0, 3), replace=False)]
                x, y = REGION_XY[POS[(victim - 1) % 5]]
                evs.append({"type": "CHAMPION_KILL", "killerId": killer, "victimId": victim,
                            "assistingParticipantIds": ast,
                            "position": {"x": int(x + rng.normal(0, 500)), "y": int(y + rng.normal(0, 500))}})
                st[killer]["gold"] += 300; st[killer]["xp"] += 250
                for a in ast:
                    st[a]["gold"] += 150; st[a]["xp"] += 120
            if 5 <= m <= 14 and rng.random() < .5:
                lane = rng.choice(["TOP_LANE", "MID_LANE", "BOT_LANE"])
                evs.append({"type": "TURRET_PLATE_DESTROYED", "teamId": int(rng.choice([100, 200])),
                            "laneType": str(lane), "killerId": 0})
            if m % 5 == 0:
                team = 100 if skill[:5].sum() + rng.normal(0, 2) > skill[5:].sum() else 200
                jg = 2 if team == 100 else 7
                evs.append({"type": "ELITE_MONSTER_KILL", "killerTeamId": team, "killerId": jg,
                            "assistingParticipantIds": [], "monsterType": "DRAGON"})
        frames.append({"timestamp": m * 60000 + int(rng.integers(0, 50)), "events": evs,
                       "participantFrames": {str(k): {
                           "totalGold": int(v["gold"]), "xp": int(v["xp"]),
                           "minionsKilled": v["cs"], "jungleMinionsKilled": v["jcs"],
                           "damageStats": {"totalDamageDoneToChampions": int(v["dmg"])}}
                           for k, v in st.items()}})
    blue = sum(st[k]["gold"] for k in range(1, 6)) - sum(st[k]["gold"] for k in range(6, 11))
    blue_win = rng.random() < 1 / (1 + np.exp(-blue / 3000))
    for p in parts:
        p["win"] = bool(blue_win) if p["teamId"] == 100 else not blue_win
    return {"match": {"metadata": {"matchId": mid},
                      "info": {"gameDuration": dur_min * 60 + 30, "participants": parts}},
            "timeline": {"metadata": {"matchId": mid}, "info": {"frames": frames}}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default="data/raw")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    players = rng.normal(0, 1, 300)
    ms = [make_match(i, rng, players) for i in range(a.n)]
    for k in range(0, a.n, 100):          # match_{n}.json / timeline_{n}.json, 100경기씩
        chunk = ms[k:k + 100]
        with open(os.path.join(a.out, f"match_{k // 100}.json"), "w") as f:
            json.dump([d["match"] for d in chunk], f)
        with open(os.path.join(a.out, f"timeline_{k // 100}.json"), "w") as f:
            json.dump([d["timeline"] for d in chunk], f)
    print(f"{a.n} synthetic matches -> {a.out}")
