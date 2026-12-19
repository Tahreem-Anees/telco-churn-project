# build_pipeline.py
# Job: build ONE scikit-learn Pipeline that does preprocessing + the model.
# Everything is inside the Pipeline, so it learns only from the train data.

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42  # fixed seed, so results repeat every time

# Columns that hold numbers
NUMBER_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

# Columns that hold text categories (Yes/No, contract type, etc.)
TEXT_COLUMNS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def make_pipeline():
    """Return a new, untrained Pipeline."""

    # Number columns: fill missing values with the median, then scale them
    number_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Text columns: fill missing values with the most common value,
    # then turn each category into 0/1 columns (one-hot encoding).
    # handle_unknown="ignore" avoids a crash if a new category shows up later.
    text_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    # ColumnTransformer: apply the right steps to the right columns
    preprocessing = ColumnTransformer([
        ("numbers", number_steps, NUMBER_COLUMNS),
        ("text", text_steps, TEXT_COLUMNS),
    ])

    # The final Pipeline: preprocessing first, then the model
    pipeline = Pipeline([
        ("preprocess", preprocessing),
        ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    return pipeline


# This block runs only when we run this file directly
if __name__ == "__main__":
    from prepare_data import load_and_split

    X_train, X_test, y_train, y_test = load_and_split()

    # Check that every column is in exactly one of our two lists
    listed = set(NUMBER_COLUMNS) | set(TEXT_COLUMNS)
    print("Columns missing from our lists:", set(X_train.columns) - listed)
    print("Names in our lists that are not in the data:", listed - set(X_train.columns))

    # Try the pipeline once on the train data
    pipe = make_pipeline()
    pipe.fit(X_train, y_train)
    print("Pipeline steps:", [name for name, _ in pipe.steps])
    print("Train accuracy (just a quick check):", round(pipe.score(X_train, y_train), 3))