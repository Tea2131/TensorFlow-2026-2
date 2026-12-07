"""TCI 프로젝트 공통 설정."""
LANES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]

MIN_GAME_SEC = 20 * 60   # 20분 이상 경기만 사용
MIN_MINUTE = 3           # 1~2분은 미니언 도착 전이라 격차 분산이 0에 가까워 정규화가 불안정 (1분 XP std≈1)
MAX_MINUTE = 20          # 모든 경기가 20분 이상이므로 3~20분은 결측 없는 균형 패널

# ── 타겟 변수 y: 라인 맞상대 대비 (골드 격차, 경험치 격차)를 분 단위로 정규화한 뒤 평균
#    BOTTOM은 원딜+서포터 듀오의 합으로 계산한다.
TARGET_COMPONENTS = {lane: ["gold", "xp"] for lane in LANES}

# ── 피처 x: 모두 '누적 격차'(내 라인 - 상대 라인) 방식으로 통일
COMMON = ["kills", "deaths", "assists", "dmg", "wards_placed", "wards_killed"]
LANE_FEATURES = {
    # 탑: 1:1 라인전(CS, 솔로킬), 포탑 압박(플레이트/포탑), 텔/로밍, 유충·전령
    "TOP":    COMMON + ["cs", "solo_kills", "plates_lane", "turrets_lane", "roam",
                        "part_grubs", "part_heralds"],
    # 정글: 정글 CS, 갱킹(라인 지역 관여), 오브젝트 관여
    # (바론은 20분 이후 등장하므로 1~20분 분석에서 제외)
    "JUNGLE": COMMON + ["jcs", "roam", "part_dragons", "part_grubs", "part_heralds"],
    # 미드: 라인전, 솔로킬, 사이드 로밍, 포탑 압박
    "MIDDLE": COMMON + ["cs", "solo_kills", "plates_lane", "turrets_lane", "roam"],
    # 바텀(원딜+서폿 합산): CS, 플레이트/포탑, 드래곤 관여, 서폿 로밍, 시야
    "BOTTOM": COMMON + ["cs", "plates_lane", "turrets_lane", "roam", "part_dragons"],
}

def feature_columns(lane):
    return ["minute"] + [f"d_{c}" for c in LANE_FEATURES[lane]]

# 경로
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MODEL_DIR = "models"
RESULT_DIR = "results"
SEED = 42
