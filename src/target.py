"""타겟 변수 y 생성: 분 단위 표준편차로 각 격차를 정규화한 뒤 평균한다.

    y(t) = (1/K) * Σ_k  Δc_k(t) / σ_k(t)

Δgold와 Δxp는 단위·분산이 다르고 시간에 따라 커지므로, 같은 분(t)의 표준편차로
나눠야 두 정보가 한쪽에 묻히지 않고, 3분과 18분의 격차도 같은 척도로 비교된다.
격차는 대칭(블루/레드 양 관점)이므로 평균은 0이고 표준편차만 사용한다.
σ_k(t)는 학습 데이터에서만 추정한다(데이터 누수 방지).
"""
import numpy as np
import pandas as pd


class TargetNormalizer:
    def __init__(self, components):
        self.components = list(components)
        self.std_ = {}

    def fit(self, df):
        for c in self.components:
            s = df.groupby("minute")[f"d_{c}"].std()
            self.std_[c] = s.replace(0, np.nan).fillna(s[s > 0].median())
        return self

    def transform(self, df):
        parts = []
        for c in self.components:
            sd = df["minute"].map(self.std_[c]).fillna(self.std_[c].iloc[-1])
            parts.append(df[f"d_{c}"] / sd)
        return pd.concat(parts, axis=1).mean(axis=1).to_numpy()
