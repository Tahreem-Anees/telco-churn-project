# Telco Customer Churn Prediction

This project predicts whether a telecom customer will leave the company (churn).
It uses ONE scikit-learn Pipeline, a cross-validated hyperparameter search, a held-out test set, a saved model (joblib) and a Streamlit web app.

**Live app:** https://telco-churn-project-9f5c4qdxvk85cwzuzxq5se.streamlit.app/

## Problem
A telecom company loses customers every month. If we know early which customers may leave, the company can offer them a discount or call them. Our model answers one question: "Will this customer leave (Yes) or stay (No)?" This is a binary classification problem.

## Data
- Dataset: Telco Customer Churn (IBM sample data), file data/telco_churn.csv.
- 7,043 customers (rows) and 21 columns. One row is one customer.
- Target: Churn (Yes/No). About 26.5% of customers left, so the classes are not equal.
- Baseline: a model that always says "stayed" is right about 73.5% of the time. This is why we use F1 and ROC-AUC, not only accuracy.
- TotalCharges has 11 blank values. We turn them into missing values and fill them in the Pipeline.

## Project files
| File | What it does |
|---|---|
| prepare_data.py | Loads and cleans the data, splits it into train (80%) and test (20%) sets, prints the baseline. |
| build_pipeline.py | Builds the Pipeline: ColumnTransformer (preprocessing) + Logistic Regression. |
| hyperparameter_search.py | Runs GridSearchCV with 5-fold cross-validation and saves the best Pipeline to models/best_pipeline.joblib. |
| evaluate_on_test.py | Tests the best Pipeline on the held-out test set (used once) and prints the confusion matrix. |
| reload_check.py | Loads the saved Pipeline with joblib and predicts one new customer. |
| app.py | Streamlit web app for live predictions. |
| requirements.txt | The libraries needed to run the project. |

## How to run
1. Clone the repository and open the folder.
2. Create a virtual environment: python -m venv venv
3. Activate it (Windows): venv\Scripts\activate
4. Install the libraries: pip install -r requirements.txt
5. Check the data and split: python prepare_data.py
6. Search for the best model and save it: python hyperparameter_search.py
7. Test the model: python evaluate_on_test.py
8. Reload the saved model and predict one customer: python reload_check.py
9. Start the web app: streamlit run app.py

## Method
- **Split first:** 80% train and 20% test with stratify=y and random_state=42. The test set is not touched until the end.
- **One Pipeline:** number columns get the median for missing values and then StandardScaler. Text columns get the most common value for missing values and then OneHotEncoder. The model is Logistic Regression. Everything is inside the Pipeline, so the test data never leaks into training.
- **Search:** GridSearchCV with 5 folds and scoring F1. We tried C = 0.01, 0.1, 1, 10 and class_weight = None or balanced. That is 8 combinations x 5 folds = 40 fits.
- **Seeds:** random_state=42 is used for the split and the model, so results repeat on every laptop.

## Results
- Best parameters: C = 1, class_weight = balanced
- Best cross-validation F1 (train data): 0.633
- Baseline accuracy (always "stayed"): 0.735

| Test metric | Value |
|---|---|
| Accuracy | 0.738 |
| Precision | 0.504 |
| Recall | 0.783 |
| F1 score | 0.614 |
| ROC-AUC | 0.841 |

Confusion matrix on the test set (1,409 customers):
- Stayed, predicted stayed: 747
- Stayed, predicted left (false alarm): 288
- Left, predicted stayed (missed churner): 81
- Left, predicted left (caught churner): 293

The test F1 (0.614) is close to the cross-validation F1 (0.633), so the model works about the same on new data. Accuracy is close to the baseline, but the model catches 78% of the customers who leave, and the baseline catches none.

## Team
| Member | Part |
|---|---|
| Fatima | prepare_data.py |
| Tahreem | build_pipeline.py, hyperparameter_search.py, app.py, deployment |
| Sehrish | evaluate_on_test.py |
| Noor | reload_check.py, README.md |