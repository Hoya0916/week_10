# 02_boosting_family.py
# Boosting 계열 비교: AdaBoost, GradientBoosting, XGBoost

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score
from collections import Counter

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost가 설치되지 않았습니다. AdaBoost와 GradientBoosting만 실행합니다.")

print("=" * 60)
print("Boosting 계열 비교 실습")
print("=" * 60)

X, y = make_classification(
    n_samples=1500, n_features=8, n_informative=5,
    weights=[0.9, 0.1], random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# AdaBoost
ada = AdaBoostClassifier(n_estimators=100, random_state=42)
ada.fit(X_train, y_train)
pred_ada = ada.predict(X_test)
print(f"AdaBoost Accuracy: {accuracy_score(y_test, pred_ada):.4f}")

# Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb.fit(X_train, y_train)
pred_gb = gb.predict(X_test)
print(f"GradientBoosting Accuracy: {accuracy_score(y_test, pred_gb):.4f}")

if HAS_XGB:
    xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
    xgb.fit(X_train, y_train)
    pred_xgb = xgb.predict(X_test)
    print(f"XGBoost Accuracy: {accuracy_score(y_test, pred_xgb):.4f}")
    print("\n--- XGBoost 상세 ---")
    print(classification_report(y_test, pred_xgb, target_names=['정상', '불량']))

print("\n실습 완료")
