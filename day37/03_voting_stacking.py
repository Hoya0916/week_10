# 03_voting_stacking.py
# Voting과 Stacking 실습

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

print("=" * 60)
print("Voting과 Stacking 실습")
print("=" * 60)

X, y = make_classification(
    n_samples=1200, n_features=8, n_informative=5,
    weights=[0.88, 0.12], random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Base 모델들
rf = RandomForestClassifier(n_estimators=50, random_state=42)
gb = GradientBoostingClassifier(n_estimators=50, random_state=42)
# svm = SVC(probability=True, random_state=42)
svm = CalibratedClassifierCV(SVC(), ensemble=False)
# Voting (Soft)
voting = VotingClassifier(
    estimators=[('rf', rf), ('gb', gb), ('svm', svm)],
    voting='soft'
)
voting.fit(X_train, y_train)
pred_vote = voting.predict(X_test)
print(f"Soft Voting Accuracy: {accuracy_score(y_test, pred_vote):.4f}")

# Stacking
stacking = StackingClassifier(
    estimators=[('rf', rf), ('gb', gb), ('svm', svm)],
    final_estimator=LogisticRegression(),
    cv=5
)
stacking.fit(X_train, y_train)
pred_stack = stacking.predict(X_test)
print(f"Stacking Accuracy: {accuracy_score(y_test, pred_stack):.4f}")

print("\n--- Stacking 상세 성능 ---")
print(classification_report(y_test, pred_stack, target_names=['정상', '불량']))
print("실습 완료")
