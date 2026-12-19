# hyperparameter_search.py
# Job: find the best model settings using cross-validation.
# Only the TRAIN data is used here. The test set is not touched.

import os

import joblib
from sklearn.model_selection import GridSearchCV

from build_pipeline import make_pipeline
from prepare_data import load_and_split

# The settings we want to try.
# "model__C" means: the parameter C of the pipeline step named "model".
PARAM_GRID = {
    "model__C": [0.01, 0.1, 1, 10],
    "model__class_weight": [None, "balanced"],
}

CV_FOLDS = 5      # split the train data into 5 parts, test on each part once
SCORING = "f1"    # F1 is better than accuracy when classes are not equal

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()

    search = GridSearchCV(
        estimator=make_pipeline(),
        param_grid=PARAM_GRID,
        cv=CV_FOLDS,
        scoring=SCORING,
    )

    # fit() uses ONLY the train data
    search.fit(X_train, y_train)

    combinations = len(search.cv_results_["params"])
    print("Combinations tried:", combinations)
    print("Folds:", CV_FOLDS)
    print("Total model fits:", combinations * CV_FOLDS)
    print("Best parameters:", search.best_params_)
    print("Best CV F1 score:", round(search.best_score_, 3))

    # Save the best pipeline (already re-trained on all train data)
    os.makedirs("models", exist_ok=True)
    joblib.dump(search.best_estimator_, "models/best_pipeline.joblib")
    print("Saved: models/best_pipeline.joblib")