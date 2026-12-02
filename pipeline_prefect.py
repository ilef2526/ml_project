
import argparse
import subprocess
import sys
from pathlib import Path

from prefect import task, flow

from model_pipeline import (
    prepare_data,
    train_model,
    train_logistic_regression,
    evaluate_model,
    save_model,
    load_model,
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


# ==========================================
# 2. MACHINE LEARNING TASKS
# ==========================================

@task(name="Install Dependencies")
def install_dependencies():
    requirements = Path("requirements.txt")

    if requirements.exists():
        print("Installing dependencies...")

        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-r",
                str(requirements),
            ],
            check=True,
        )
    else:
        raise FileNotFoundError("requirements.txt not found!")


@task(name="Prepare Data")
def prepare_data_task(data_path):
    print("Preparing data...")
    return prepare_data(data_path)


@task(name="Train Random Forest")
def train_model_task(X_train, y_train):
    print("Training Random Forest...")
    return train_model(X_train, y_train)


@task(name="Train Logistic Regression")
def train_logistic_regression_task(X_train, y_train):
    print("Training Logistic Regression...")
    return train_logistic_regression(X_train, y_train)


@task(name="Save Model")
def save_model_task(model):
    print("Saving model...")
    save_model(model)


@task(name="Load Model")
def load_model_task():
    print("Loading model...")
    return load_model()


@task(name="Evaluate Model")
def evaluate_model_task(
    model,
    X_test,
    y_test,
    model_name="Random Forest",
):
    print(f"Evaluating {model_name}...")

    return evaluate_model(
        model,
        X_test,
        y_test,
        model_name=model_name,
    )


# ==========================================
# 3. CODE QUALITY TASKS
# ==========================================

@task(name="Format Code")
def format_code():
    print("Formatting Python code with Black...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "black",
            *PROJECT_FILES,
        ],
        check=True,
    )


@task(name="Check Code Quality")
def check_code_quality():
    print("Checking code quality with Flake8...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "flake8",
            *PROJECT_FILES,
        ],
        check=True,
    )


@task(name="Check Code Security")
def check_code_security():
    print("Checking code security with Bandit...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-q",
            "--skip",
            "B404,B603",
            *PROJECT_FILES,
        ],
        check=True,
    )


@task(name="Run Unit Tests")
def run_unit_tests():
    print("Running unit tests with Pytest...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/",
            "-v",
        ],
        check=True,
    )


# ==========================================
# 4. FASTAPI TASK
# ==========================================

@task(name="Start FastAPI")
def start_api():

    project_dir = Path(__file__).resolve().parent
    app_file = project_dir / "app.py"

    if not app_file.exists():
        raise FileNotFoundError("app.py not found!")

    print("Starting FastAPI server...")

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],
        cwd=str(project_dir),
    )

    print(f"FastAPI started with PID: {process.pid}")

    return process.pid


# ==========================================
# 5. CODE FLOW
# ==========================================

@flow(name="code")
def code_flow():
    format_code()
    check_code_quality()
    check_code_security()
    run_unit_tests()


# ==========================================
# 6. MACHINE LEARNING FLOWS
# ==========================================

@flow(name="all")
def all_flow(data_path="Churn_Modelling.csv"):

    install_dependencies()

    code_flow()

    X_train, X_test, y_train, y_test = prepare_data_task(
        data_path
    )

    model = train_model_task(X_train, y_train)

    save_model_task(model)

    evaluate_model_task(
        model,
        X_test,
        y_test,
        "Random Forest",
    )


@flow(name="train")
def train_flow(data_path="Churn_Modelling.csv"):

    install_dependencies()

    X_train, X_test, y_train, y_test = prepare_data_task(
        data_path
    )

    model = train_model_task(X_train, y_train)

    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow(data_path="Churn_Modelling.csv"):

    _, X_test, _, y_test = prepare_data_task(data_path)

    model = load_model_task()

    evaluate_model_task(
        model,
        X_test,
        y_test,
        "Random Forest",
    )


# ==========================================
# 7. MODEL COMPARISON FLOW
# ==========================================

@flow(name="compare")
def compare_flow(data_path="Churn_Modelling.csv"):

    print("\n========== PREPARING DATA ==========")

    X_train, X_test, y_train, y_test = prepare_data_task(
        data_path
    )

    # Train Random Forest
    print("\n========== RANDOM FOREST ==========")

    random_forest = train_model_task(
        X_train,
        y_train,
    )

    # Train Logistic Regression
    print("\n========== LOGISTIC REGRESSION ==========")

    logistic_model = train_logistic_regression_task(
        X_train,
        y_train,
    )

    # Evaluate Random Forest
    print("\n========== EVALUATING RANDOM FOREST ==========")

    rf_accuracy, rf_matrix = evaluate_model_task(
        random_forest,
        X_test,
        y_test,
        "Random Forest",
    )

    # Evaluate Logistic Regression
    print("\n========== EVALUATING LOGISTIC REGRESSION ==========")

    lr_accuracy, lr_matrix = evaluate_model_task(
        logistic_model,
        X_test,
        y_test,
        "Logistic Regression",
    )

    # Compare results
    print("\n========== FINAL MODEL COMPARISON ==========")

    print(
        f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%"
    )

    print(
        f"Logistic Regression Accuracy: {lr_accuracy * 100:.2f}%"
    )

    if rf_accuracy > lr_accuracy:
        best_model = "Random Forest"
    elif lr_accuracy > rf_accuracy:
        best_model = "Logistic Regression"
    else:
        best_model = "Both models have equal accuracy"

    print(f"\nBest model: {best_model}")

    return {
        "random_forest_accuracy": rf_accuracy,
        "logistic_regression_accuracy": lr_accuracy,
        "best_model": best_model,
    }


# ==========================================
# 8. API FLOW
# ==========================================

@flow(name="api")
def api_flow():
    start_api()


# ==========================================
# 9. MAIN SCRIPT
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Prefect ML Pipeline"
    )

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "evaluate",
            "code",
            "api",
            "compare",
        ],
        required=True,
        help="Choose the flow to execute",
    )

    parser.add_argument(
        "--data",
        default="Churn_Modelling.csv",
        help="Path to dataset",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow(args.data)

    elif args.flow == "train":
        train_flow(args.data)

    elif args.flow == "evaluate":
        evaluate_flow(args.data)

    elif args.flow == "code":
        install_dependencies()
        code_flow()

    elif args.flow == "api":
        api_flow()

    elif args.flow == "compare":
        compare_flow(args.data)

