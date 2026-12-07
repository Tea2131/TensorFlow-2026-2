"""데이터 양 확인: 파일 쌍 수, 전체 경기 수, 20분 이상 경기 수, 중복 matchId.
사용: python count_matches.py --raw-dir <match/timeline 파일이 있는 폴더>
"""
import argparse, os
from features import find_pairs, load_json

ap = argparse.ArgumentParser()
ap.add_argument("--raw-dir", default="data/raw")
a = ap.parse_args()
print("현재 작업 폴더:", os.getcwd())
print("검색 폴더    :", os.path.abspath(a.raw_dir))

n = n20 = n_solo = 0
ids = set()
for i, (msrc, _) in enumerate(find_pairs(a.raw_dir)):
    ms = load_json(msrc)            # timeline 은 크기만 커서 개수 셀 때는 읽지 않음
    for m in ms:
        dur = m["info"]["gameDuration"]
        dur = dur // 1000 if dur > 100000 else dur
        n += 1
        n20 += dur >= 1200
        n_solo += m["info"].get("queueId") == 420
        ids.add(m["metadata"]["matchId"])
    if i % 100 == 0:
        print(f"  ...{i}번째 파일까지 {n:,}경기")
print(f"전체 {n:,}경기 | 고유 matchId {len(ids):,} | 솔로랭크 {n_solo:,} | 20분 이상 {n20:,}")
