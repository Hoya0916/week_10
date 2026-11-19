# 28_02_prediction_interpretation_concept.py
# -*- coding: utf-8 -*-
"""
설비 고장을 예측하는 AI 데이터 분석 - 모델 평가와 해석
모듈 2: 고장 예측 결과 해석 (개념 코드)

같은 폴더의 cmapss_fd001_sample.csv, mimii_features_sample.csv 가 필요합니다.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 공통: 데이터와 모델 준비
df = pd.read_csv("..//data//28_cmapss_fd001_sample.csv")
feature_cols = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_15"]
X = df[feature_cols]
y = df["failure_soon"]
Xtr, X_test, ytr, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(random_state=42).fit(Xtr, ytr)
y_pred = model.predict(X_test)


# ── 섹션 43: f1_score() 와 손계산 대조 ───────────────────────
from sklearn.metrics import f1_score, precision_score, recall_score
P = precision_score(y_test, y_pred)
R = recall_score(y_test, y_pred)
print("[섹션43] f1_score:", round(f1_score(y_test, y_pred), 4),
      "| 손계산:", round(2 * P * R / (P + R), 4))


# ── 섹션 45: classification_report 한눈에 보기 ───────────────
from sklearn.metrics import classification_report
print("[섹션45]")
print(classification_report(y_test, y_pred, target_names=["정상", "고장임박"]))


# ── 섹션 50~52: 확률과 임계값 ────────────────────────────────
proba = model.predict_proba(X_test)[:, 1]      # 고장(1)일 확률
pred_03 = (proba >= 0.3).astype(int)           # 임계값 0.3 (적극적)
pred_07 = (proba >= 0.7).astype(int)           # 임계값 0.7 (신중)
print("[섹션52] 임계값0.3 재현율:", round(recall_score(y_test, pred_03), 3),
      "| 0.7 재현율:", round(recall_score(y_test, pred_07), 3))


# ── 섹션 57: 이상탐지 결과를 라벨로 평가 (변환) ──────────────
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix
dfm = pd.read_csv("..//data//28_mimii_features_sample.csv")
Xm = dfm[["rms", "spectral_centroid", "zero_crossing_rate"]]
raw = IsolationForest(contamination=0.1, random_state=42).fit_predict(Xm)
y_iso = (raw == -1).astype(int)                # -1(이상)->1, 1(정상)->0
print("[섹션57] 이상탐지 혼동행렬 ravel:", confusion_matrix(dfm["label"], y_iso).ravel())


# ── 섹션 61: 비용 관점 예상 손실 ─────────────────────────────
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
loss = 5_000_000 * fn + 100_000 * fp           # 놓침 500만, 헛경보 10만 가정
print(f"[섹션61] FN {fn}건, FP {fp}건 → 예상 손실 {loss:,}원")
