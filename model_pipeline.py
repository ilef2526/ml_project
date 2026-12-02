
import json
import tempfile
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix


# ==========================================
# 1. PREPARE DATA
# ==========================================

def prepare_data(file_path):
    """Load and preprocess the customer churn dataset."""

    df = pd.read_csv(file_path)

    # Encode Gender
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Drop unnecessary columns
    df = df.drop(["Surname", "Geography"], axis=1)

    # Separate features and target
    X = df.drop(["Exited"], axis=1)
    y = df["Exited"]

    # Drop identifiers
    X = X.drop(columns=["RowNumber", "CustomerId"])

    # Split training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=1,
    )

    return X_train, X_test, y_train, y_test


# ==========================================
# 2. TRAIN RANDOM FOREST
# ==========================================

def train_model(X_train, y_train):
    """Train and track Random Forest with MLflow."""

    mlflow.set_experiment("Customer Churn Prediction")

    with mlflow.start_run(run_name="Random Forest Training"):

        n_estimators = 100
        random_state = 42

        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("training_rows", len(X_train))
        mlflow.log_param("features", len(X_train.columns))

        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
        )

        start_time = time.time()
        rf.fit(X_train, y_train)
        training_time = time.time() - start_time

        mlflow.log_metric(
            "training_time_seconds",
            training_time,
        )

        mlflow.sklearn.log_model(
            rf,
            name="random_forest_model",
            skops_trusted_types=[
                "sklearn.tree._tree.Tree",
            ],
        )

        print("Random Forest trained successfully!")
        print("Training time:", training_time, "seconds")

    return rf


# ==========================================
# 3. TRAIN LOGISTIC REGRESSION
# ==========================================

def train_logistic_regression(X_train, y_train):
    """Train and track Logistic Regression with MLflow."""

    mlflow.set_experiment("Customer Churn Prediction")

    with mlflow.start_run(
        run_name="Logistic Regression Training"
    ):

        max_iter = 1000
        random_state = 42

        model = Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=max_iter,
                    random_state=random_state,
                ),
            ),
        ])

        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("scaling", "StandardScaler")
        mlflow.log_param("training_rows", len(X_train))
        mlflow.log_param("features", len(X_train.columns))

        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time

        mlflow.log_metric(
            "training_time_seconds",
            training_time,
        )

        mlflow.sklearn.log_model(
            model,
            name="logistic_regression_model",
            skops_trusted_types=[
                "sklearn.pipeline.Pipeline",
                "sklearn.preprocessing._data.StandardScaler",
                "sklearn.linear_model._logistic.LogisticRegression",
            ],
        )

        print("Logistic Regression trained successfully!")
        print("Training time:", training_time, "seconds")

    return model


# ==========================================
# 4. EVALUATE MODELS WITH MLFLOW
# ==========================================

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name="Random Forest",
):
    """Evaluate a model and track metrics with MLflow."""

    mlflow.set_experiment("Customer Churn Prediction")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    print(f"\n{model_name} Accuracy: {accuracy * 100:.2f}%")
    print("\nConfusion Matrix:")
    print(matrix)

    with mlflow.start_run(
        run_name=f"{model_name} Evaluation"
    ):

        mlflow.log_param("model_type", model_name)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("test_samples", len(y_test))

        with tempfile.TemporaryDirectory() as temp_dir:

            matrix_path = (
                Path(temp_dir) / "confusion_matrix.json"
            )

            with open(matrix_path, "w") as file:
                json.dump(matrix.tolist(), file)

            mlflow.log_artifact(str(matrix_path))

        print(
            f"{model_name} evaluation logged successfully!"
        )

    return accuracy, matrix


# ==========================================
# 5. COMPARE TWO MODELS
# ==========================================

def compare_models(X_train, X_test, y_train, y_test):
    """Train and compare Random Forest and Logistic Regression."""

    print("\n========== RANDOM FOREST ==========")

    random_forest = train_model(X_train, y_train)

    rf_accuracy, rf_matrix = evaluate_model(
        random_forest,
        X_test,
        y_test,
        model_name="Random Forest",
    )

    print("\n========== LOGISTIC REGRESSION ==========")

    logistic_model = train_logistic_regression(
        X_train,
        y_train,
    )

    lr_accuracy, lr_matrix = evaluate_model(
        logistic_model,
        X_test,
        y_test,
        model_name="Logistic Regression",
    )

    # Compare results
    print("\n========== MODEL COMPARISON ==========")

    print(f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%")
    print(
        f"Logistic Regression Accuracy: {lr_accuracy * 100:.2f}%"
    )

    if rf_accuracy > lr_accuracy:
        best_model = random_forest
        best_name = "Random Forest"

    elif lr_accuracy > rf_accuracy:
        best_model = logistic_model
        best_name = "Logistic Regression"

    else:
        best_model = random_forest
        best_name = "Random Forest (tie)"

    print("\nBest model:", best_name)

    return {
        "random_forest": random_forest,
        "logistic_regression": logistic_model,
        "random_forest_accuracy": rf_accuracy,
        "logistic_regression_accuracy": lr_accuracy,
        "best_model": best_model,
        "best_model_name": best_name,
    }


# ==========================================
# 6. SAVE MODEL
# ==========================================

def save_model(model, file_path="classifier.joblib"):
    """Save the trained model using Joblib."""

    joblib.dump(model, file_path)
    print("Model saved successfully!")


# ==========================================
# 7. LOAD MODEL
# ==========================================

def load_model(file_path="classifier.joblib"):
    """Load a previously saved model."""

    model = joblib.load(file_path)
    print("Model loaded successfully!")

    return model


# ==========================================
# 8. PREDICT CUSTOMER CHURN
# ==========================================

def predict_customer(customer_data):
    """Predict whether a customer will leave the bank."""

    model = load_model()

    features = [
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]

    missing_features = [
        feature
        for feature in features
        if feature not in customer_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    gender_mapping = {
        "Female": 0,
        "Male": 1,
    }

    gender = customer_data["Gender"]

    if isinstance(gender, str):
        if gender not in gender_mapping:
            raise ValueError(
                "Gender must be Female or Male"
            )
        gender = gender_mapping[gender]

    elif gender not in (0, 1):
        raise ValueError(
            "Gender must be Female, Male, 0 or 1"
        )

    input_data = {
        feature: customer_data[feature]
        for feature in features
    }

    input_data["Gender"] = gender

    input_df = pd.DataFrame(
        [input_data],
        columns=features,
    )

    prediction = int(model.predict(input_df)[0])

    return {
        "prediction": prediction,
        "result": (
            "Client leaves the bank"
            if prediction == 1
            else "Client stays"
        ),
    }

