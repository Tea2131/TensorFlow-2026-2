"""처리 결과 저장/로드. 라인별 하나의 csv.gz 파일 (pyarrow 등 추가 설치 불필요)."""
import os
import pandas as pd


def table_path(path_no_ext):
    return path_no_ext + ".csv.gz"


def save_table(df, path_no_ext):
    os.makedirs(os.path.dirname(path_no_ext) or ".", exist_ok=True)
    df.to_csv(table_path(path_no_ext), index=False)
    return table_path(path_no_ext)


def append_table(df, path_no_ext, first):
    """gzip 멤버를 이어 붙인다 (pandas.read_csv 가 그대로 읽음). first=True 면 새로 쓴다."""
    os.makedirs(os.path.dirname(path_no_ext) or ".", exist_ok=True)
    df.to_csv(table_path(path_no_ext), index=False, header=first,
              mode="wb" if first else "ab", compression="gzip")
    return table_path(path_no_ext)


def load_table(path_no_ext):
    df = pd.read_csv(table_path(path_no_ext))
    num = [c for c in df if c.startswith("d_")]
    df[num] = df[num].astype("float32")      # 메모리 절약
    return df
