# SMOTE 기법 실습 코드 - 제조 불량 예측
# -*- coding: utf-8 -*-
"""
제조 불량 예측을 위한 SMOTE 적용 예제
클래스 불균형 해결 및 성능 비교
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from collections import Counter

# ── 1. 합성 데이터 생성 (제조 센서 데이터 시뮬레이션) ────────
print("=" * 50)
print("1. 데이터 생성 및 클래스 분포 확인")
print("=" * 50)

X, y = make_classification(
    n_samples=2000,  # 생성할 데이터 행의 수
    n_features=6,  # 전체 특성 수: 유효 4개 + 중복 1개 + 무작위 특성 1개
    n_informative=4,  # 클래스 구분에 실제로 기여하는 유효 특성 수
    n_redundant=1,  # 유효 특성을 조합해 만든 중복 특성 수
    n_clusters_per_class=1,  # 각 클래스 안에 만들 데이터 군집 수
    weights=[0.95, 0.05],  # 클래스 0(정상) 95%, 클래스 1(불량) 5%로 불균형 구성
    random_state=42  # 실행할 때마다 같은 합성 데이터가 생성되도록 난수 고정
)

# make_classification이 만든 특성에 실습용 센서 이름을 붙입니다.
# 이 합성 데이터의 각 특성이 실제 온도·진동 등의 물리량을 뜻하는 것은 아닙니다.
feature_names = ['temperature', 'vibration', 'pressure', 'current', 'speed', 'humidity']
df = pd.DataFrame(X, columns=feature_names)
df['defect'] = y  # 정답 레이블: 0은 정상, 1은 불량

# 전체 데이터와 정상/불량 클래스 분포를 확인합니다.
print(f"전체 데이터 크기: {len(df)}")
print(f"클래스 분포: {Counter(y)}")
print(f"불량 비율: {y.mean():.2%}")
print()

# ── 2. 학습/평가 데이터 분리 ────────────────────────────────
print("=" * 50)
print("2. 학습/평가 데이터 분리")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,  # 전체 데이터의 20%를 최종 평가용으로 분리
    random_state=42,  # 분할 결과를 재현할 수 있도록 난수 고정
    stratify=y  # 학습/평가 데이터에 원래 클래스 비율을 각각 유지
)

print(f"학습 데이터 분포: {Counter(y_train)}")
print(f"평가 데이터 분포: {Counter(y_test)}")
print()

# ── 3. SMOTE 적용 ───────────────────────────────────────────
print("=" * 50)
print("3. SMOTE 적용 (학습 데이터에만)")
print("=" * 50)

smote = SMOTE(random_state=42)  # 재현 가능한 방식으로 소수 클래스 샘플을 생성
# 평가 데이터가 학습 과정에 섞이지 않도록 학습 데이터에만 SMOTE를 적용합니다.
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"SMOTE 적용 전: {Counter(y_train)}")
print(f"SMOTE 적용 후: {Counter(y_train_res)}")
print()

# ── 4. 모델 학습 및 비교 ────────────────────────────────────
print("=" * 50)
print("4. 랜덤 포레스트 학습 및 성능 비교")
print("=" * 50)

# 비교 기준 모델: 불균형한 원본 학습 데이터로 학습
model_no_smote = RandomForestClassifier(n_estimators=100, random_state=42)
model_no_smote.fit(X_train, y_train)
y_pred_no = model_no_smote.predict(X_test)

# 비교 모델: SMOTE로 클래스 수를 맞춘 학습 데이터로 학습
model_smote = RandomForestClassifier(n_estimators=100, random_state=42)
model_smote.fit(X_train_res, y_train_res)
y_pred_smote = model_smote.predict(X_test)

# 두 모델 모두 학습에 사용하지 않은 동일한 평가 데이터로 성능을 비교합니다.
print("【 SMOTE 없이 】")
# 혼동 행렬과 클래스별 정밀도·재현율·F1 점수를 출력합니다.
print(confusion_matrix(y_test, y_pred_no))
print(classification_report(y_test, y_pred_no, target_names=['정상', '불량']))
print()

print("【 SMOTE 적용 후 】")
print(confusion_matrix(y_test, y_pred_smote))
print(classification_report(y_test, y_pred_smote, target_names=['정상', '불량']))
print()

# ── 5. 결과 해석 ────────────────────────────────────────────
print("=" * 50)
print("5. 결과 해석")
print("=" * 50)
print("""
- SMOTE 없이: 불량 Recall이 매우 낮음 (불량을 많이 놓침)
- SMOTE 적용 후: 불량 Recall이 크게 향상됨
- Precision은 다소 하락하지만, 제조 현장에서는 
  불량을 놓치는 비용이 더 크기 때문에 유리한 경우가 많음
- 최종 판단은 현장 전문가와 함께 수행
""")

print("실습 완료!")
