# 27_02_labeling_data_prep_practice.py
# -*- coding: utf-8 -*-
# 모듈 2 실습코드(정답) — 라벨 생성 및 데이터 준비
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("..//data//27_cmapss_fd001_sample.csv")

# ── 실습 [50] failure_soon 라벨 만들기 ───────────────────
df["failure_soon"] = (df["RUL"] <= 30).astype(int)
print(df[["RUL", "failure_soon"]].head(10))
print(df[df["RUL"] == 30][["RUL", "failure_soon"]].head())   # 경계값 30 -> 1

# ── 실습 [51] 클래스 분포 확인 ───────────────────────────
print(df["failure_soon"].value_counts())
print(df["failure_soon"].value_counts(normalize=True))

# ── 실습 [52] 임계값 바꿔 분포 비교 ──────────────────────
print((df["RUL"] <= 20).sum())
print((df["RUL"] <= 30).sum())
print((df["RUL"] <= 50).sum())

# ── 실습 [53] 누수 체험 ──────────────────────────────────
recalc = (df["RUL"] <= 30).astype(int)
print((recalc == df["failure_soon"]).all())   # True

# ── 실습 [54] X/y 구성 ───────────────────────────────────
features = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_15"]
X = df[features]
y = df["failure_soon"]
print(X.head())
print(y.head())
print(X.shape, y.shape)

# ── 실습 [55] train_test_split ──────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

# ── 실습 [56] 학습/평가 클래스 비율 비교 ─────────────────
print(y_train.value_counts(normalize=True))
print(y_test.value_counts(normalize=True))

# ── 실습 [57] test_size 바꿔 관찰 ────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
print(X_train.shape, X_tr.shape)   # 0.2 vs 0.3 학습용 크기 비교

print("실습코드 실행 완료")
