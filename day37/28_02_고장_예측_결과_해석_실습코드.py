# 28_02_prediction_interpretation_practice.py
# -*- coding: utf-8 -*-
"""
설비 고장을 예측하는 AI 데이터 분석 - 모델 평가와 해석
모듈 2: 고장 예측 결과 해석 (실습 코드)

실습 1~8의 정답 코드입니다.
같은 폴더의 cmapss_fd001_sample.csv, mimii_features_sample.csv 가 필요합니다.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)

# 공통 준비 (C-MAPSS 지도학습 모델)
df = pd.read_csv("..//data//28_cmapss_fd001_sample.csv")
feature_cols = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_15"]
X, y = df[feature_cols], df["failure_soon"]
Xtr, X_test, ytr, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(random_state=42).fit(Xtr, ytr)
y_pred = model.predict(X_test)


# ─────────────────────────────────────────────────────────────
# 실습 1: F1 계산과 classification_report 해석
# ─────────────────────────────────────────────────────────────
print("[실습1] 고장 임박 F1:", round(f1_score(y_test, y_pred), 4))
print(classification_report(y_test, y_pred, target_names=["정상", "고장임박"]))


# ─────────────────────────────────────────────────────────────
# 실습 2: 임계값 조정 실험 (0.3 / 0.5 / 0.7)
# ─────────────────────────────────────────────────────────────
proba = model.predict_proba(X_test)[:, 1]
for t in [0.3, 0.5, 0.7]:
    pt = (proba >= t).astype(int)
    print(f"[실습2] 임계값 {t}: 재현율 {recall_score(y_test, pt):.3f} "
          f"| 정밀도 {precision_score(y_test, pt, zero_division=0):.3f}")


# ─────────────────────────────────────────────────────────────
# 실습 3: 임계값 후보별 지표 비교표
# ─────────────────────────────────────────────────────────────
rows = []
for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    pt = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pt).ravel()
    rows.append({
        "임계값": t,
        "재현율": round(recall_score(y_test, pt), 3),
        "정밀도": round(precision_score(y_test, pt, zero_division=0), 3),
        "FP": fp, "FN": fn,
    })
print("[실습3]\n", pd.DataFrame(rows).to_string(index=False))


# ─────────────────────────────────────────────────────────────
# 실습 4: IsolationForest 결과 평가 (MIMII)
# ─────────────────────────────────────────────────────────────
dfm = pd.read_csv("..//data//28_mimii_features_sample.csv")
Xm = dfm[["rms", "spectral_centroid", "zero_crossing_rate"]]
y_true_m = dfm["label"]
for c in [0.1, 0.2]:
    raw = IsolationForest(contamination=c, random_state=42).fit_predict(Xm)
    y_iso = (raw == -1).astype(int)             # -1(이상)->1, 1(정상)->0
    print(f"[실습4] contamination {c}: 재현율 {recall_score(y_true_m, y_iso):.3f} "
          f"| 정밀도 {precision_score(y_true_m, y_iso, zero_division=0):.3f}")


# ─────────────────────────────────────────────────────────────
# 실습 5: MIMII 데이터에 지도학습 분류 평가 적용
# ─────────────────────────────────────────────────────────────
Xmtr, Xmte, ymtr, ymte = train_test_split(
    Xm, y_true_m, test_size=0.3, random_state=42, stratify=y_true_m)
clf_m = RandomForestClassifier(random_state=42).fit(Xmtr, ymtr)
pred_m = clf_m.predict(Xmte)
print("[실습5]\n", classification_report(ymte, pred_m, target_names=["정상", "이상"]))


# ─────────────────────────────────────────────────────────────
# 실습 6: 종합 평가 파이프라인 (재사용 함수)
# ─────────────────────────────────────────────────────────────
def evaluate(m, Xt, yt, name="모델"):
    pred = m.predict(Xt)
    tn, fp, fn, tp = confusion_matrix(yt, pred).ravel()
    print(f"[{name}] 재현율 {recall_score(yt, pred):.3f} "
          f"| 정밀도 {precision_score(yt, pred):.3f} "
          f"| 놓침(FN) {fn} | 거짓경보(FP) {fp}")
    return {"recall": recall_score(yt, pred), "fn": fn, "fp": fp}

print("[실습6]")
evaluate(model, X_test, y_test, "RandomForest")


# ─────────────────────────────────────────────────────────────
# 실습 7: 두 모델(임계값 0.5 vs 0.3) 비교 평가 + 예상 손실
# ─────────────────────────────────────────────────────────────
COST_FN, COST_FP = 5_000_000, 100_000           # 가정 비용
print("[실습7]")
for t in [0.5, 0.3]:
    pt = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pt).ravel()
    loss = COST_FN * fn + COST_FP * fp
    print(f"  임계값 {t}: 재현율 {recall_score(y_test, pt):.3f} "
          f"| FN {fn} | FP {fp} | 예상 손실 {loss:,}원")


# ─────────────────────────────────────────────────────────────
# 실습 8: 정비 판단 리포트용 수치 정리 (프롬프트 채울 값)
# ─────────────────────────────────────────────────────────────
chosen = (proba >= 0.3).astype(int)             # 재현율 우선으로 0.3 선택 가정
tn, fp, fn, tp = confusion_matrix(y_test, chosen).ravel()
print("[실습8] 리포트 입력값:")
print(f"  재현율 {recall_score(y_test, chosen):.3f} "
      f"| 정밀도 {precision_score(y_test, chosen):.3f} "
      f"| F1 {f1_score(y_test, chosen):.3f}")
print(f"  놓침 {fn}대 | 헛경보 {fp}대 | 임계값 0.3")
