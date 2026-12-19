# prepare_data.py
# Job: load the data, clean it, split it into train and test sets,
# and print the basic facts about the project.

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/telco_churn.csv"   # location of the raw CSV file
RANDOM_STATE = 42                    # fixed seed, so results repeat every time


def load_and_split():
    """Load the CSV, clean it, and return the train and test sets."""

    # Step 1: read the CSV file into a table (DataFrame)
    df = pd.read_csv(DATA_PATH)

    # Step 2: remove customerID. It is only a name tag, not useful for prediction
    df = df.drop(columns=["customerID"])

    # Step 3: TotalCharges is read as text because 11 rows are blank.
    # errors="coerce" turns blank text into NaN (a missing value).
    # This cleaning learns nothing from the data, so it is safe before the split.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Step 4: make the target. 1 = customer left (Yes), 0 = customer stayed (No)
    y = (df["Churn"] == "Yes").astype(int)

    # Step 5: features = every column except the target
    X = df.drop(columns=["Churn"])

    # Step 6: split into 80% train and 20% test.
    # We split BEFORE any learning, so the test set stays unseen.
    # stratify=y keeps the same churn share in both parts.
    # random_state=42 gives the same split every time.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test


# This block runs only when we run this file directly
if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()

    print("Target column: Churn (1 = left, 0 = stayed)")
    print("Task type: binary classification")
    print("Train rows:", X_train.shape[0], "| Test rows:", X_test.shape[0])
    print("Number of features:", X_train.shape[1])
    print("Churn share in train:", round(y_train.mean(), 3))
    print("Churn share in test:", round(y_test.mean(), 3))
    print("Missing TotalCharges in train:", int(X_train["TotalCharges"].isna().sum()))

    # Baseline: a model that always says "stayed".
    # We use the train labels only, so the test set is not touched.
    baseline_accuracy = 1 - y_train.mean()
    print("Baseline accuracy (always 'stayed'):", round(baseline_accuracy, 3))
    print("Baseline F1 (it never predicts churn): 0.0")