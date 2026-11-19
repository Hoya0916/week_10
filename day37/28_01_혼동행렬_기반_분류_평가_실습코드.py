# 28_01_confusion_matrix_eval_practice.py
# -*- coding: utf-8 -*-
"""
설비 고장을 예측하는 AI 데이터 분석 - 모델 평가와 해석
모듈 1: 혼동행렬 기반 분류 평가 (실습 코드)

실습 1~8의 정답 코드입니다. 같은 폴더의 cmapss_fd001_sample.csv 가 필요합니다.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────
# 실습 1: 데이터 불러오기와 모델 예측 재현
# ─────────────────────────────────────────────────────────────
df = pd.read_csv("..//data//28_cmapss_fd001_sample.csv")
feature_cols = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_15"]
X = df[feature_cols]
y = df["failure_soon"]

Xtr, X_test, ytr, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(random_state=42).fit(Xtr, ytr)
y_pred = model.predict(X_test)
print("[실습1] y_test, y_pred 길이:", len(y_test), len(y_pred))


# ─────────────────────────────────────────────────────────────
# 실습 1-보충: 정확도 직접 계산해 확인하기
# ─────────────────────────────────────────────────────────────
correct = (y_test.values == y_pred).sum()
total = len(y_test)
print("[정확도] 직접 계산:", round(correct / total, 4),
      "| 함수:", round(accuracy_score(y_test, y_pred), 4))


# ─────────────────────────────────────────────────────────────
# 실습 2: 불균형 분포 확인과 정확도 함정 체험
# ─────────────────────────────────────────────────────────────
print("[실습2] 클래스 개수:\n", y.value_counts().to_dict())
print("[실습2] 클래스 비율:\n", y.value_counts(normalize=True).round(3).to_dict())
all_normal = np.zeros(len(y_test))                       # 모두 정상(0)으로 예측
print("[실습2] 무조건 정상 예측 정확도:",
      round(accuracy_score(y_test, all_normal), 4), "(고장 0개 포착)")


# ─────────────────────────────────────────────────────────────
# 실습 3: 베이스라인 대비 모델 성능 비교
# ─────────────────────────────────────────────────────────────
dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
dummy_acc = dummy.score(X_test, y_test)
model_acc = accuracy_score(y_test, y_pred)
print(f"[실습3] 베이스라인 {dummy_acc:.4f} | 모델 {model_acc:.4f} "
      f"| 차이 {(model_acc - dummy_acc) * 100:.2f}%p")


# ─────────────────────────────────────────────────────────────
# 실습 4: 혼동행렬 손으로 만들어 보기 (작은 예시)
# ─────────────────────────────────────────────────────────────
y_true_s = [1, 0, 1, 1, 0, 0]
y_hat_s = [1, 0, 0, 1, 1, 0]            # 직접 분류: TP=2, FN=1, FP=1, TN=2
print("[실습4] 예시 혼동행렬 ravel:", confusion_matrix(y_true_s, y_hat_s).ravel())


# ─────────────────────────────────────────────────────────────
# 실습 5: confusion_matrix 생성과 시각화
# ─────────────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
print("[실습5] 혼동행렬:\n", cm)
ConfusionMatrixDisplay(cm, display_labels=["Normal","Failure"]).plot()
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png", bbox_inches="tight")   # 그림 저장
plt.close()


# ─────────────────────────────────────────────────────────────
# 실습 6: TP/FP/FN/TN 추출과 설비 해석
# ─────────────────────────────────────────────────────────────
tn, fp, fn, tp = cm.ravel()
print(f"[실습6] 잡은 고장 {tp}대, 놓친 고장 {fn}대, "
      f"헛경보 {fp}대, 정상 확인 {tn}대")
print(f"[실습6] 이 모델은 고장 {fn}대를 놓쳤습니다.")


# ─────────────────────────────────────────────────────────────
# 실습 7: 정밀도·재현율 손계산과 sklearn 확인
# ─────────────────────────────────────────────────────────────
precision = tp / (tp + fp)
recall = tp / (tp + fn)
print(f"[실습7] 손계산  정밀도 {precision:.4f} | 재현율 {recall:.4f}")
print(f"[실습7] 함수    정밀도 {precision_score(y_test, y_pred):.4f} "
      f"| 재현율 {recall_score(y_test, y_pred):.4f}")


# ─────────────────────────────────────────────────────────────
# 실습 8: 정밀도·재현율 적용과 설비 해석
# ─────────────────────────────────────────────────────────────
print("[실습8] 정확도:", round(accuracy_score(y_test, y_pred), 3))
print("[실습8] 정밀도:", round(precision_score(y_test, y_pred), 3))
print("[실습8] 재현율:", round(recall_score(y_test, y_pred), 3))
print(f"[실습8] 요약: 고장을 {recall_score(y_test, y_pred) * 100:.0f}% 잡고, "
      f"경보 정확도는 {precision_score(y_test, y_pred) * 100:.0f}% 입니다.")
