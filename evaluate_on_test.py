# evaluate_on_test.py
# Job: test the best pipeline on the held-out TEST set.
# The test set is used ONE time only, here, at the very end.

import joblib
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score

from prepare_data import load_and_split

MODEL_PATH = "models/best_pipeline.joblib"  # saved by hyperparameter_search.py

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()

    # Load the best pipeline found by the search (it learned from train data only)
    model = joblib.load(MODEL_PATH)

    # CV score on the TRAIN data. This does not touch the test set.
    cv_f1 = cross_val_score(model, X_train, y_train, cv=5, scoring="f1").mean()

    # Predict on the test set (the first and only time we use it)
    y_pred = model.predict(X_test)               # 0 = stays, 1 = leaves
    y_prob = model.predict_proba(X_test)[:, 1]   # probability of leaving

    print("Baseline accuracy (always 'stayed'):", round(1 - y_train.mean(), 3))
    print("--- Test set results ---")
    print("Accuracy :", round(accuracy_score(y_test, y_pred), 3))
    print("Precision:", round(precision_score(y_test, y_pred), 3))
    print("Recall   :", round(recall_score(y_test, y_pred), 3))
    print("F1 score :", round(f1_score(y_test, y_pred), 3))
    print("ROC-AUC  :", round(roc_auc_score(y_test, y_prob), 3))

    # Confusion matrix: 4 numbers that show where the model is right or wrong
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    print("--- Confusion matrix ---")
    print("Stayed, predicted stayed (correct)      :", tn)
    print("Stayed, predicted left (false alarm)    :", fp)
    print("Left, predicted stayed (missed churner) :", fn)
    print("Left, predicted left (caught churner)   :", tp)

    # Compare the CV score (train data) with the test score
    test_f1 = f1_score(y_test, y_pred)
    print("--- CV vs test ---")
    print("CV F1 (train data):", round(cv_f1, 3))
    print("Test F1           :", round(test_f1, 3))
    print("Gap               :", round(abs(cv_f1 - test_f1), 3))