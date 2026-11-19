# 27_03_random_forest_classify_concept.py
# -*- coding: utf-8 -*-
# 모듈 3 개념코드 — 랜덤 포레스트 고장 임박 분류
# 데이터 파일(cmapss_fd001_sample.csv)과 같은 폴더에서 실행하세요.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 앞 모듈에서 준비한 데이터 다시 구성
df = pd.read_csv("..//data//27_cmapss_fd001_sample.csv")
df["failure_soon"] = (df["RUL"] <= 30).astype(int)
features = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_15"]
X = df[features]
y = df["failure_soon"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ── 섹션 1. 모델 만들기 ──────────────────────────────────
# [기본] 트리 100그루로 모델 생성 (아직 빈 상자)
model = RandomForestClassifier(n_estimators=100, random_state=42)

# ── 섹션 2. 학습 (.fit) ──────────────────────────────────
# [기본] 학습용 데이터만 사용 (평가용은 넣지 않음)
model.fit(X_train, y_train)
# [실수] 평가용을 학습에 넣으면 시험지를 미리 보여 주는 셈
# model.fit(X_test, y_test)   # 하면 안 됨

# ── 섹션 3. 예측 (.predict) ──────────────────────────────
y_pred = model.predict(X_test)
print(y_pred[:10])
# 출력: 0과 1로 이루어진 배열의 앞 10개
print(len(y_pred))
# 출력: 723 (평가용 행 수와 동일)

# ── 섹션 4. 예측 확률 (predict_proba) ────────────────────
proba = model.predict_proba(X_test)
print(proba[:5])        # 각 행의 [0일 확률, 1일 확률]
print(proba[:5, 1])     # 1(곧 고장)일 확률만

# ── 섹션 5. 예측과 실제 눈으로 비교 (점수 계산 X) ─────────
compare = pd.DataFrame({"예측": y_pred, "실제": y_test.values})
print(compare.head(15))
# 정확한 점수는 다음 파트(모델 평가)에서 배웁니다. 여기서는 눈비교만.

# ── 섹션 6. 중요 센서 (feature_importances_) ─────────────
importance = pd.Series(model.feature_importances_, index=features)
print(importance.sort_values(ascending=False))
# 출력: sensor_7, sensor_15 등이 상위 (데이터에 따라 달라짐)

print("개념코드 실행 완료")
