from pathlib import Path
import json
import pickle

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder


# =========================================================
# Configuration
# =========================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

MODEL_DIR_NAME = "models"

MODEL_FILE_NAME = (
    "recovery_probability_model.pkl"
)

METRICS_FILE_NAME = (
    "recovery_model_metrics.json"
)


# =========================================================
# Features
# =========================================================

NUMERIC_FEATURES = [
    "amount",
    "is_recurring",
    "account_age_days",
    "preferred_payment_hour",
    "avg_transaction_value",
    "payment_success_rate",
    "historical_recovery_rate",
    "notification_response_rate",
    "recovery_score",
    "recovery_window_hours",
    "attempt_number",
]


CATEGORICAL_FEATURES = [
    "payment_method",
    "payment_type",
    "failure_code",
    "failure_category",
    "customer_profile",
    "preferred_payment_method",
    "priority",
    "action",
]


TARGET_COLUMN = "action_success"

GROUP_COLUMN = "recovery_event_id"


# =========================================================
# Dataset Preparation
# =========================================================

def prepare_dataset(df: pd.DataFrame):
    """
    Prepare model features, target and groups.

    The recovery_event_id is NOT used as a feature.

    It is used only to ensure that all five actions from
    the same recovery event stay in the same split.
    """

    required_columns = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + [
            TARGET_COLUMN,
            GROUP_COLUMN,
        ]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(missing_columns)
        )

    model_df = df[
        required_columns
    ].copy()

    # -----------------------------------------------------
    # Boolean → integer
    # -----------------------------------------------------

    model_df["is_recurring"] = (
        model_df["is_recurring"]
        .astype(int)
    )

    # -----------------------------------------------------
    # Target
    # -----------------------------------------------------

    y = (
        model_df[TARGET_COLUMN]
        .astype(int)
    )

    # -----------------------------------------------------
    # Groups
    # -----------------------------------------------------

    groups = model_df[
        GROUP_COLUMN
    ].copy()

    # -----------------------------------------------------
    # Features
    # -----------------------------------------------------

    X = model_df[
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    ].copy()

    return X, y, groups


# =========================================================
# Preprocessor
# =========================================================

def build_preprocessor():
    """
    Build preprocessing pipeline.
    """

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


# =========================================================
# Train
# =========================================================

def train_model(
    X_train,
    y_train,
):
    """
    Train the recovery probability model.
    """

    preprocessor = (
        build_preprocessor()
    )

    X_train_processed = (
        preprocessor.fit_transform(
            X_train
        )
    )

    model = (
        HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=250,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
    )

    model.fit(
        X_train_processed,
        y_train,
    )

    return (
        preprocessor,
        model,
    )


# =========================================================
# Evaluation
# =========================================================

def evaluate_model(
    preprocessor,
    model,
    X_test,
    y_test,
):
    """
    Evaluate model on completely unseen recovery events.
    """

    X_test_processed = (
        preprocessor.transform(
            X_test
        )
    )

    predictions = (
        model.predict(
            X_test_processed
        )
    )

    probabilities = (
        model.predict_proba(
            X_test_processed
        )[:, 1]
    )

    accuracy = (
        accuracy_score(
            y_test,
            predictions,
        )
    )

    roc_auc = (
        roc_auc_score(
            y_test,
            probabilities,
        )
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "accuracy": float(
            accuracy
        ),

        "roc_auc": float(
            roc_auc
        ),

        "precision": float(
            report["1"]["precision"]
        ),

        "recall": float(
            report["1"]["recall"]
        ),

        "f1": float(
            report["1"]["f1-score"]
        ),

        "test_rows": int(
            len(y_test)
        ),
    }

    return metrics


# =========================================================
# Save Model
# =========================================================

def save_model(
    preprocessor,
    model,
    model_path: Path,
):
    """
    Save model and preprocessing pipeline.
    """

    artifact = {
        "preprocessor": preprocessor,
        "model": model,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
        "group_column": GROUP_COLUMN,
        "split_strategy": (
            "GroupShuffleSplit"
        ),
    }

    with open(
        model_path,
        "wb",
    ) as file:

        pickle.dump(
            artifact,
            file,
        )


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    print(
        "Loading action history..."
    )

    # -----------------------------------------------------
    # Project root
    # -----------------------------------------------------

    PROJECT_ROOT = (
        Path(__file__)
        .resolve()
        .parents[3]
    )

    DATA_DIR = (
        PROJECT_ROOT / "data"
    )

    MODEL_DIR = (
        PROJECT_ROOT / MODEL_DIR_NAME
    )

    DATA_PATH = (
        DATA_DIR
        / "recovery_action_history.csv"
    )

    MODEL_PATH = (
        MODEL_DIR
        / MODEL_FILE_NAME
    )

    METRICS_PATH = (
        MODEL_DIR
        / METRICS_FILE_NAME
    )

    # -----------------------------------------------------
    # Validate dataset
    # -----------------------------------------------------

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n"
            f"{DATA_PATH}\n\n"
            f"Run action_history_generator.py first."
        )

    # -----------------------------------------------------
    # Load
    # -----------------------------------------------------

    df = pd.read_csv(
        DATA_PATH
    )

    print(
        f"Loaded "
        f"{len(df):,} action observations."
    )

    print(
        f"Unique recovery events: "
        f"{df[GROUP_COLUMN].nunique():,}"
    )

    # -----------------------------------------------------
    # Prepare
    # -----------------------------------------------------

    print()
    print(
        "Preparing features..."
    )

    (
        X,
        y,
        groups,
    ) = prepare_dataset(
        df
    )

    print(
        f"Numeric features: "
        f"{len(NUMERIC_FEATURES)}"
    )

    print(
        f"Categorical features: "
        f"{len(CATEGORICAL_FEATURES)}"
    )

    print(
        f"Total raw features: "
        f"{X.shape[1]}"
    )

    print(
        f"Target positive rate: "
        f"{y.mean():.2%}"
    )

    # -----------------------------------------------------
    # Group split
    # -----------------------------------------------------

    print()
    print(
        "Creating group-based train/test split..."
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_indices, test_indices = next(
        splitter.split(
            X,
            y,
            groups=groups,
        )
    )

    X_train = X.iloc[
        train_indices
    ].copy()

    X_test = X.iloc[
        test_indices
    ].copy()

    y_train = y.iloc[
        train_indices
    ].copy()

    y_test = y.iloc[
        test_indices
    ].copy()

    train_groups = groups.iloc[
        train_indices
    ]

    test_groups = groups.iloc[
        test_indices
    ]

    # -----------------------------------------------------
    # Validate no group overlap
    # -----------------------------------------------------

    overlap = (
        set(train_groups)
        & set(test_groups)
    )

    if overlap:

        raise RuntimeError(
            "DATA LEAKAGE DETECTED!\n"
            f"{len(overlap)} recovery events "
            f"appear in both train and test."
        )

    print(
        "Group leakage check: PASS"
    )

    print(
        f"Training recovery events: "
        f"{train_groups.nunique():,}"
    )

    print(
        f"Testing recovery events: "
        f"{test_groups.nunique():,}"
    )

    print(
        f"Training rows: "
        f"{len(X_train):,}"
    )

    print(
        f"Testing rows: "
        f"{len(X_test):,}"
    )

    # -----------------------------------------------------
    # Train
    # -----------------------------------------------------

    print()
    print(
        "Training recovery probability model..."
    )

    (
        preprocessor,
        model,
    ) = train_model(
        X_train=X_train,
        y_train=y_train,
    )

    print(
        "Training complete."
    )

    # -----------------------------------------------------
    # Evaluate
    # -----------------------------------------------------

    print()
    print(
        "Evaluating on unseen recovery events..."
    )

    metrics = evaluate_model(
        preprocessor=preprocessor,
        model=model,
        X_test=X_test,
        y_test=y_test,
    )

    # Add split information.
    metrics[
        "train_recovery_events"
    ] = int(
        train_groups.nunique()
    )

    metrics[
        "test_recovery_events"
    ] = int(
        test_groups.nunique()
    )

    metrics[
        "split_strategy"
    ] = "GroupShuffleSplit"

    # -----------------------------------------------------
    # Display
    # -----------------------------------------------------

    print()
    print(
        "=" * 60
    )

    print(
        "GROUP-BASED MODEL EVALUATION"
    )

    print(
        "=" * 60
    )

    print(
        f"Accuracy : "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"ROC-AUC  : "
        f"{metrics['roc_auc']:.4f}"
    )

    print(
        f"Precision: "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Recall   : "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"F1       : "
        f"{metrics['f1']:.4f}"
    )

    print(
        f"Train events: "
        f"{metrics['train_recovery_events']:,}"
    )

    print(
        f"Test events: "
        f"{metrics['test_recovery_events']:,}"
    )

    print(
        "=" * 60
    )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_model(
        preprocessor=preprocessor,
        model=model,
        model_path=MODEL_PATH,
    )

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
        )

    print()
    print(
        "Model saved to:"
    )

    print(
        MODEL_PATH
    )

    print()
    print(
        "Metrics saved to:"
    )

    print(
        METRICS_PATH
    )

    print()
    print(
        "Group-based recovery predictor training complete."
    )