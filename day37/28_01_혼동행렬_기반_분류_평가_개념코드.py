# 28_01_confusion_matrix_eval_concept.py
# -*- coding: utf-8 -*-
"""
설비 고장을 예측하는 AI 데이터 분석 - 모델 평가와 해석
모듈 1: 혼동행렬 기반 분류 평가 (개념 코드)

강의 중 개념 설명에 등장하는 코드 조각을 한곳에 모았습니다.
같은 폴더의 cmapss_fd001_sample.csv 가 필요합니다.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 공통: 데이터와 모델 준비 (이후 섹션에서 재사용)
df = pd.read_csv("..//data//28_cmapss_fd001_sample.csv")
feature_cols = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_11",
    "sensor_15",
]
X = df[feature_cols]
y = df["failure_soon"]
Xtr, X_test, ytr, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
# Xtr, X_test, ytr, y_test = train_test_split(X, y, test_size=0.3, random_state=42,   stratify=y)  # 불균형 분포를 고려한 층화 추출
model = RandomForestClassifier(random_state=42).fit(Xtr, ytr)
y_pred = model.predict(X_test)


# ── 섹션 2: 평가는 정답과 예측을 비교하는 일 ──────────────────
# y_test(실제 정답)와 y_pred(모델 예측)를 같은 순서로 한 칸씩 비교한다.
demo_true = [1, 0, 0, 1, 0]
demo_pred = [1, 0, 1, 1, 0]  # 3번째만 틀림 (정상을 고장으로)


# ── 섹션 5: accuracy_score()로 정확도 구하기 ─────────────────
from sklearn.metrics import accuracy_score

acc = accuracy_score(y_test, y_pred)
print("[섹션5] 정확도:", round(acc, 4))


# ── 섹션 11: 베이스라인(더미 분류기)과 비교 ──────────────────
from sklearn.dummy import DummyClassifier

dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
print("[섹션11] 베이스라인 정확도:", round(dummy.score(X_test, y_test), 4))


# ── 섹션 22: confusion_matrix()와 출력 순서 주의 ─────────────
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)  # 라벨 오름차순(0,1) 정렬
tn, fp, fn, tp = cm.ravel()  # 순서: tn, fp, fn, tp
print("[섹션22] tn,fp,fn,tp =", tn, fp, fn, tp)


# ── 섹션 31 / 34: 정밀도·재현율 함수 ─────────────────────────
from sklearn.metrics import precision_score, recall_score

print("[섹션31] 정밀도:", round(precision_score(y_test, y_pred), 4))
print("[섹션34] 재현율:", round(recall_score(y_test, y_pred), 4))
