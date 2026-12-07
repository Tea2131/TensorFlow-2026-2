"""
Riot Match-V5 (match + timeline) JSON  ->  라인별 분단위 '누적 격차' 피처 테이블

입력 형식 (data_process_sample.py 와 동일):
  --raw-dir 아래(하위 폴더 포함)의 match_{n} / timeline_{n} 쌍.
  각 파일은 경기 리스트이며, 같은 인덱스끼리 같은 경기다 (matchId 로 재확인).
  압축을 풀지 않아도 된다: .json / .json.gz / .zip(안에 든 .json 또는 .json.gz) 모두 읽는다.

출력: data/processed/{LANE}.(parquet|csv.gz)
  한 행 = (matchId, minute, side) 의 한 라인. 블루/레드 두 관점을 모두 저장한다.
"""
import argparse, glob, gzip, io, json, os, re, zipfile
from collections import defaultdict
from multiprocessing import Pool

import pandas as pd

from config import LANES, MIN_GAME_SEC, MIN_MINUTE, MAX_MINUTE, PROCESSED_DIR, RAW_DIR
from io_utils import append_table, table_path

POS2LANE = {"TOP": "TOP", "JUNGLE": "JUNGLE", "MIDDLE": "MIDDLE",
            "BOTTOM": "BOTTOM", "UTILITY": "BOTTOM"}
LANE_SIZE = {"TOP": 1, "JUNGLE": 1, "MIDDLE": 1, "BOTTOM": 2}
LANETYPE = {"TOP_LANE": "TOP", "MID_LANE": "MIDDLE", "BOT_LANE": "BOTTOM"}
MONSTER = {"DRAGON": "dragons", "RIFTHERALD": "heralds",
           "BARON_NASHOR": "barons", "HORDE": "grubs"}
TEAMS = (100, 200)

PLAYER_STATS = ["gold", "xp", "cs", "jcs", "dmg", "kills", "deaths", "assists",
                "solo_kills", "wards_placed", "wards_killed", "roam",
                "part_dragons", "part_grubs", "part_heralds", "part_barons"]
LANE_STATS = ["plates_lane", "turrets_lane"]
TEAM_STATS = ["t_dragons", "t_grubs", "t_heralds", "t_barons", "t_turrets"]
ALL_STATS = PLAYER_STATS + LANE_STATS + TEAM_STATS


def map_region(pos):
    """소환사의 협곡 좌표(0~15000) -> 지역. 블루 기지 (0,0), 레드 기지 (15000,15000)."""
    if not pos:
        return None
    x, y = pos.get("x"), pos.get("y")
    if x is None or y is None:
        return None
    if (x < 4000 and y < 4000) or (x > 11000 and y > 11000):
        return "BASE"
    if abs(x - y) < 2200:
        return "MIDDLE"
    if x < 3500 or y > 11500:
        return "TOP"
    if x > 11500 or y < 3500:
        return "BOTTOM"
    return "JUNGLE"


def apply_event(ev, ps, ts, pid_lane):
    typ = ev.get("type")
    if typ == "CHAMPION_KILL":
        k, v = ev.get("killerId", 0), ev.get("victimId", 0)
        assists = ev.get("assistingParticipantIds") or []
        region = map_region(ev.get("position"))
        if v in pid_lane:
            ps[v]["deaths"] += 1
        if k in pid_lane:
            ps[k]["kills"] += 1
            # 솔로킬: 어시스트 없이 '라인 맞상대'를 처치 (data_process_sample.py 와 동일 정의)
            if not assists and v in pid_lane and pid_lane[v] == pid_lane[k]:
                ps[k]["solo_kills"] += 1
        for a in assists:
            if a in pid_lane:
                ps[a]["assists"] += 1
        # 로밍/갱킹: 자기 라인(정글러는 정글) 밖, 기지 밖에서 관여한 킬
        for p in [k] + assists:
            if p in pid_lane and region and region not in (pid_lane[p], "BASE"):
                ps[p]["roam"] += 1
    elif typ == "WARD_PLACED":
        c = ev.get("creatorId", 0)
        if c in pid_lane and ev.get("wardType") != "UNDEFINED":
            ps[c]["wards_placed"] += 1
    elif typ == "WARD_KILL":
        k = ev.get("killerId", 0)
        if k in pid_lane:
            ps[k]["wards_killed"] += 1
    elif typ == "TURRET_PLATE_DESTROYED":
        taker = 300 - ev.get("teamId", 0)          # teamId = 플레이트를 잃은 팀
        lane = LANETYPE.get(ev.get("laneType"))
        if taker in TEAMS and lane:
            ts[taker][f"plates_{lane}"] += 1
    elif typ == "BUILDING_KILL" and ev.get("buildingType") == "TOWER_BUILDING":
        taker = 300 - ev.get("teamId", 0)
        lane = LANETYPE.get(ev.get("laneType"))
        if taker in TEAMS:
            ts[taker]["t_turrets"] += 1
            if lane:
                ts[taker][f"turrets_{lane}"] += 1
    elif typ == "ELITE_MONSTER_KILL":
        name = MONSTER.get(ev.get("monsterType"))
        team = ev.get("killerTeamId")
        if name and team in TEAMS:
            ts[team][f"t_{name}"] += 1
            for p in [ev.get("killerId", 0)] + (ev.get("assistingParticipantIds") or []):
                if p in pid_lane:
                    ps[p][f"part_{name}"] += 1


def process_match(args):
    match, timeline, max_minute = args
    info = match["info"]
    dur = info.get("gameDuration", 0)
    if dur > 100000:              # 구버전 API는 ms 단위
        dur //= 1000
    if dur < MIN_GAME_SEC:
        return {}

    pid_lane, lanes, meta = {}, defaultdict(list), {}
    for p in info["participants"]:
        lane = POS2LANE.get(p.get("teamPosition") or "")
        if lane is None:
            return {}
        pid = p["participantId"]
        pid_lane[pid] = lane
        lanes[(p["teamId"], lane)].append(pid)
        meta[pid] = (p.get("puuid", ""), p.get("championName", ""), int(p["win"]))
    if info.get("queueId", 420) != 420:      # 솔로랭크만
        return {}
    if any(len(lanes[(t, L)]) != LANE_SIZE[L] for t in TEAMS for L in LANES):
        return {}

    ps = defaultdict(lambda: defaultdict(float))
    ts = defaultdict(lambda: defaultdict(float))
    out = {L: [] for L in LANES}
    match_id = match["metadata"]["matchId"]

    last_minute = -1
    for frame in timeline["info"]["frames"]:
        # 정규 프레임은 60000ms 직후(60027 등)에 찍히므로 내림으로 분을 구한다.
        # 마지막 프레임(경기 종료 시점)은 직전 프레임과 같은 분이 될 수 있어 행을 만들지 않는다.
        minute = frame["timestamp"] // 60000
        for ev in frame.get("events", []):
            apply_event(ev, ps, ts, pid_lane)
        if minute <= last_minute or minute < MIN_MINUTE:   # 이벤트는 누적하되 행은 만들지 않음
            continue
        last_minute = minute
        if minute > max_minute:
            break
        for pid in pid_lane:
            f = frame["participantFrames"][str(pid)]
            ps[pid]["gold"] = f["totalGold"]
            ps[pid]["xp"] = f["xp"]
            ps[pid]["cs"] = f["minionsKilled"]
            ps[pid]["jcs"] = f["jungleMinionsKilled"]
            ps[pid]["dmg"] = f.get("damageStats", {}).get("totalDamageDoneToChampions", 0)

        for L in LANES:
            agg = {}
            for t in TEAMS:
                a = {s: sum(ps[p][s] for p in lanes[(t, L)]) for s in PLAYER_STATS}
                a["plates_lane"] = ts[t][f"plates_{L}"]
                a["turrets_lane"] = ts[t][f"turrets_{L}"]
                for s in TEAM_STATS:
                    a[s] = ts[t][s]
                agg[t] = a
            for t in TEAMS:
                own, opp = agg[t], agg[300 - t]
                pids = lanes[(t, L)]
                row = {"matchId": match_id, "minute": minute,
                       "side": "BLUE" if t == 100 else "RED",
                       "win": meta[pids[0]][2],
                       "puuid": ",".join(meta[p][0] for p in pids),
                       "champion": ",".join(meta[p][1] for p in pids)}
                row.update({f"d_{s}": own[s] - opp[s] for s in ALL_STATS})
                out[L].append(row)
    return out


# 파일 이름: match_12.json / match_12.json.gz  (폴더·zip 안 경로는 무관)
NAME_RE = re.compile(r"^(match|timeline)_(\w+?)\.json(\.gz)?$")


def list_sources(raw_dir):
    """raw_dir 아래 모든 데이터 소스를 [(kind, n, container, source)] 로 반환.
    container = 파일이 들어 있는 폴더(또는 zip + 내부 폴더). 같은 이름이 여러 폴더에 있어도 모두 수집한다.
    source = ("file", 경로) 또는 ("zip", zip경로, 내부경로)."""
    found = []
    for p in glob.glob(os.path.join(raw_dir, "**", "*"), recursive=True):
        base = os.path.basename(p)
        if base.lower().endswith(".zip"):
            with zipfile.ZipFile(p) as z:
                for member in z.namelist():
                    m = NAME_RE.match(os.path.basename(member))
                    if m:
                        found.append((m.group(1), m.group(2),
                                      p + "::" + os.path.dirname(member), ("zip", p, member)))
        elif os.path.isfile(p):
            m = NAME_RE.match(base)
            if m:
                found.append((m.group(1), m.group(2), os.path.dirname(p), ("file", p)))
    return found


def load_json(src):
    """압축 여부와 관계없이 JSON 을 읽는다. 압축 해제 파일을 디스크에 만들지 않는다."""
    if src[0] == "zip":
        with zipfile.ZipFile(src[1]) as z, z.open(src[2]) as f:
            raw = f.read()
        name = src[2]
    else:
        with open(src[1], "rb") as f:
            raw = f.read()
        name = src[1]
    if name.endswith(".gz"):
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8-sig"))


def src_name(src):
    return src[1] if src[0] == "file" else f"{src[1]}::{src[2]}"


def find_pairs(raw_dir):
    """match_{n} 과 timeline_{n} 을 짝짓는다.
    1순위: 같은 폴더(또는 같은 zip) 안의 같은 번호
    2순위: match/ timeline/ 처럼 폴더가 나뉜 경우, 남은 것 중 번호가 유일하게 일치하는 것"""
    found = list_sources(raw_dir)
    ms = [f for f in found if f[0] == "match"]
    ts = [f for f in found if f[0] == "timeline"]
    if not ms:
        others = [os.path.basename(p) for p in glob.glob(os.path.join(raw_dir, "*"))][:5]
        raise FileNotFoundError(
            f"'{os.path.abspath(raw_dir)}' 아래에서 match_*.json(.gz/.zip) 을 찾지 못했습니다. "
            f"--raw-dir 경로를 확인하세요. 폴더 내용 예: {others} "
            "(.7z/.rar 는 지원하지 않으므로 zip 으로 다시 압축하거나 해제하세요)")
    t_same = {(c, n): src for _, n, c, src in ts}
    pairs, used, left = [], set(), []
    for _, n, c, src in ms:
        if (c, n) in t_same:
            pairs.append((src, t_same[(c, n)])); used.add((c, n))
        else:
            left.append((n, src))
    t_left = {}
    for _, n, c, src in ts:
        if (c, n) not in used:
            t_left.setdefault(n, []).append(src)
    m_left_cnt = {}
    for n, _ in left:
        m_left_cnt[n] = m_left_cnt.get(n, 0) + 1
    unpaired = []
    for n, src in left:
        if len(t_left.get(n, [])) == 1 and m_left_cnt[n] == 1:
            pairs.append((src, t_left[n][0]))
        else:
            unpaired.append(src_name(src))
    if unpaired:
        print(f"[warn] timeline 짝을 찾지 못한 match {len(unpaired)}개 (예: {unpaired[0]})")
    n_zip = sum(m[0] == "zip" for m, _ in pairs)
    print(f"match/timeline 쌍: {len(pairs)}개 (zip 내부 {n_zip}개)")
    return pairs


def process_pair(args):
    """워커 1개가 파일 쌍 1개(약 30경기)를 직접 읽고 처리해 작은 DataFrame 으로 돌려준다.
    메인 프로세스는 원본 JSON 을 들고 있지 않으므로 메모리 ≈ 워커 수 × 파일 1쌍(≈0.2GB)."""
    msrc, tsrc, max_minute = args
    rows = {L: [] for L in LANES}
    n_all = n_ok = 0
    try:
        matches, timelines = load_json(msrc), load_json(tsrc)
    except Exception as e:                  # 잘린/깨진 파일은 건너뛰고 계속 진행
        print(f"[skip file] {src_name(msrc)}: {type(e).__name__}: {e}", flush=True)
        matches, timelines = [], []
    for m, t in zip(matches, timelines):
        try:
            if m["metadata"]["matchId"] != t["metadata"]["matchId"]:
                continue
            n_all += 1
            res = process_match((m, t, max_minute))
        except Exception as e:              # 필드 누락 등 비정상 경기 1건만 제외
            print(f"[skip match] {m.get('metadata', {}).get('matchId')}: "
                  f"{type(e).__name__}: {e}", flush=True)
            continue
        if res:
            n_ok += 1
            for L in LANES:
                rows[L].extend(res[L])
    del matches, timelines
    out = {}
    for L in LANES:
        df = pd.DataFrame(rows[L])
        if len(df):
            num = [c for c in df if c.startswith("d_")]
            df[num] = df[num].astype("float32")          # 메모리 절반
            df["minute"] = df["minute"].astype("int8")
            df["win"] = df["win"].astype("int8")
        out[L] = df
    return out, n_all, n_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=RAW_DIR)
    ap.add_argument("--out-dir", default=PROCESSED_DIR)
    ap.add_argument("--max-minute", type=int, default=MAX_MINUTE)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                    help="워커당 메모리 약 0.2~0.3GB")
    args = ap.parse_args()

    pairs = find_pairs(args.raw_dir)
    tasks = [(m, t, args.max_minute) for m, t in pairs]       # 경로만 넘김 (가벼움)
    first = {L: True for L in LANES}
    n_rows = {L: 0 for L in LANES}
    seen, dup, n_all, n_ok = set(), 0, 0, 0
    with Pool(args.workers, maxtasksperchild=50) as pool:
        # imap 은 순서대로 결과를 받으며, 받은 즉시 디스크에 이어 쓰므로 메인 메모리는 일정하다
        for i, (out, a, b) in enumerate(pool.imap(process_pair, tasks), 1):
            n_all += a
            # 중복 matchId 제거 (챌린저 여러 명이 같은 경기에 있으면 중복 수집될 수 있음)
            ids = set(out["TOP"]["matchId"]) if len(out["TOP"]) else set()
            new = ids - seen
            dup += len(ids) - len(new)
            seen |= new
            n_ok += len(new)
            for L in LANES:
                df = out[L]
                if len(df):
                    df = df[df.matchId.isin(new)]
                    append_table(df, os.path.join(args.out_dir, L), first[L])
                    first[L] = False
                    n_rows[L] += len(df)
            if i % 50 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} 파일 쌍 처리, 사용 경기 {n_ok:,}", flush=True)
    print(f"matches read: {n_all:,}, used (>=20min, valid roles, unique): {n_ok:,}"
          + (f", 중복 제외 {dup:,}" if dup else ""))
    for L in LANES:
        print(f"  {L}: {n_rows[L]:,} rows -> {table_path(os.path.join(args.out_dir, L))}")
    if n_ok == 0:
        raise SystemExit("사용 가능한 경기가 0건입니다. 위의 [skip] 메시지와 --raw-dir 을 확인하세요.")

if __name__ == "__main__":
    main()
