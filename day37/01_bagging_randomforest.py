# 01_bagging_randomforest.py
# Bagging과 Random Forest 비교 실습
# 제조 불량 예측 데이터 사용

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from collections import Counter

print("=" * 60)
print("Bagging과 Random Forest 비교 실습")
print("=" * 60)

# 데이터 생성 (불량 비율 약 10%)
X, y = make_classification(
    n_samples=1500, n_features=8, n_informative=5,
    weights=[0.9, 0.1], random_state=42
)
print(f"클래스 분포: {Counter(y)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 1. 단일 결정 트리
tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)
pred_tree = tree.predict(X_test)
print(f"\n[단일 결정 트리] Accuracy: {accuracy_score(y_test, pred_tree):.4f}")

# 2. Bagging
bagging = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=100, random_state=42
)
bagging.fit(X_train, y_train)
pred_bag = bagging.predict(X_test)
print(f"[Bagging (100 trees)] Accuracy: {accuracy_score(y_test, pred_bag):.4f}")

# 3. Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)
print(f"[Random Forest] Accuracy: {accuracy_score(y_test, pred_rf):.4f}")

print("\n--- Random Forest 상세 성능 ---")
print(classification_report(y_test, pred_rf, target_names=['정상', '불량']))
print("\n실습 완료: 단일 트리보다 앙상블이 더 안정적임을 확인")
