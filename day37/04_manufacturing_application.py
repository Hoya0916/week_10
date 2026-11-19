# 04_manufacturing_application.py
# 제조 불량 예측에 다양한 앙상블 적용 종합 실습

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from collections import Counter

print("=" * 60)
print("제조 불량 예측 종합 실습 (앙상블 + SMOTE)")
print("=" * 60)

# 불량 비율이 낮은 데이터
X, y = make_classification(
    n_samples=2000, n_features=6, n_informative=4,
    weights=[0.95, 0.05], random_state=42
)
print(f"원본 분포: {Counter(y)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# SMOTE 적용
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_train, y_train)
print(f"SMOTE 후: {Counter(y_res)}")

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_res, y_res)
pred_rf = rf.predict(X_test)

# Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb.fit(X_res, y_res)
pred_gb = gb.predict(X_test)

print("\n=== Random Forest (SMOTE 적용) ===")
print(confusion_matrix(y_test, pred_rf))
print(classification_report(y_test, pred_rf, target_names=['정상', '불량']))

print("\n=== Gradient Boosting (SMOTE 적용) ===")
print(confusion_matrix(y_test, pred_gb))
print(classification_report(y_test, pred_gb, target_names=['정상', '불량']))

print("\n종합 실습 완료: 불량 Recall 개선 확인")
