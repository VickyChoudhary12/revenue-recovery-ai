from pathlib import Path

import pandas as pd

from outcome_model import (
    ACTIONS,
    simulate_action,
)


# =========================================================
# Configuration
# =========================================================

# Set to True if you want every recovery event evaluated
# against every possible action.
GENERATE_ALL_ACTIONS = True


# =========================================================
# Main Generator
# =========================================================

def generate_action_history(
    customers_df: pd.DataFrame,
    payments_df: pd.DataFrame,
    recovery_events_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate historical recovery-action observations.

    For every recovery opportunity we simulate each possible
    recovery action and record the actual observed outcome.

    IMPORTANT:
    The hidden success probability is NOT stored.

    The ML model will only see:
        features + action + actual outcome
    """

    # -----------------------------------------------------
    # Build fast lookups.
    # -----------------------------------------------------

    customers_lookup = (
        customers_df
        .set_index("customer_id")
        .to_dict(orient="index")
    )

    payments_lookup = (
        payments_df
        .set_index("payment_id")
        .to_dict(orient="index")
    )

    action_history = []

    total_events = len(
        recovery_events_df
    )

    print()
    print(
        f"Generating action history for "
        f"{total_events:,} recovery events..."
    )

    # -----------------------------------------------------
    # Process recovery events.
    # -----------------------------------------------------

    for index, event in enumerate(
        recovery_events_df.to_dict(
            orient="records"
        ),
        start=1,
    ):

        customer_id = event[
            "customer_id"
        ]

        payment_id = event[
            "payment_id"
        ]

        customer = (
            customers_lookup[
                customer_id
            ].copy()
        )

        payment = (
            payments_lookup[
                payment_id
            ].copy()
        )

        # Restore identifiers removed by set_index().
        customer["customer_id"] = (
            customer_id
        )

        payment["payment_id"] = (
            payment_id
        )

        payment["customer_id"] = (
            customer_id
        )

        # -------------------------------------------------
        # Simulate every possible action.
        # -------------------------------------------------

        for action in ACTIONS:

            result = simulate_action(
                customer=customer,
                payment=payment,
                action=action,
            )

            # -------------------------------------------------
            # IMPORTANT:
            #
            # We deliberately DO NOT save:
            #
            # result["success_probability"]
            #
            # because that would leak the hidden simulator
            # ground truth into our ML training dataset.
            # -------------------------------------------------

            action_history.append(
                {
                    # -----------------------------------------
                    # IDs
                    # -----------------------------------------

                    "recovery_event_id": event[
                        "recovery_event_id"
                    ],

                    "payment_id": payment[
                        "payment_id"
                    ],

                    "customer_id": customer[
                        "customer_id"
                    ],

                    # -----------------------------------------
                    # Payment features
                    # -----------------------------------------

                    "amount": float(
                        payment["amount"]
                    ),

                    "currency": payment[
                        "currency"
                    ],

                    "payment_method": payment[
                        "payment_method"
                    ],

                    "payment_type": payment[
                        "payment_type"
                    ],

                    "is_recurring": bool(
                        payment["is_recurring"]
                    ),

                    "failure_code": payment[
                        "failure_code"
                    ],

                    "failure_category": payment[
                        "failure_category"
                    ],

                    "attempt_number": int(
                        payment["attempt_number"]
                    ),

                    # -----------------------------------------
                    # Payment timing
                    # -----------------------------------------

                    "payment_created_at": payment[
                        "created_at"
                    ],

                    # -----------------------------------------
                    # Customer features
                    # -----------------------------------------

                    "customer_profile": customer[
                        "customer_profile"
                    ],

                    "account_age_days": int(
                        customer[
                            "account_age_days"
                        ]
                    ),

                    "preferred_payment_method": (
                        customer[
                            "preferred_payment_method"
                        ]
                    ),

                    "preferred_payment_hour": int(
                        customer[
                            "preferred_payment_hour"
                        ]
                    ),

                    "avg_transaction_value": float(
                        customer[
                            "avg_transaction_value"
                        ]
                    ),

                    "payment_success_rate": float(
                        customer[
                            "payment_success_rate"
                        ]
                    ),

                    "historical_recovery_rate": float(
                        customer[
                            "historical_recovery_rate"
                        ]
                    ),

                    "notification_response_rate": (
                        float(
                            customer[
                                "notification_response_rate"
                            ]
                        )
                    ),

                    "consent_status": bool(
                        customer[
                            "consent_status"
                        ]
                    ),

                    # -----------------------------------------
                    # Recovery event features
                    # -----------------------------------------

                    "recovery_score": float(
                        event[
                            "recovery_score"
                        ]
                    ),

                    "priority": event[
                        "priority"
                    ],

                    "recovery_window_hours": int(
                        event[
                            "recovery_window_hours"
                        ]
                    ),

                    # -----------------------------------------
                    # Action
                    # -----------------------------------------

                    "action": action,

                    # -----------------------------------------
                    # Observed outcome
                    # -----------------------------------------

                    "action_success": bool(
                        result["success"]
                    ),

                    "recovered_amount": float(
                        result[
                            "recovered_amount"
                        ]
                    ),
                }
            )

        # -------------------------------------------------
        # Progress
        # -------------------------------------------------

        if (
            index % 500 == 0
            or index == total_events
        ):

            print(
                f"Processed "
                f"{index:,}/{total_events:,} "
                f"recovery events..."
            )

    return pd.DataFrame(
        action_history
    )


# =========================================================
# Dataset Validation
# =========================================================

def validate_action_history(
    df: pd.DataFrame,
) -> None:
    """
    Validate the generated training dataset.
    """

    print()
    print(
        "=" * 70
    )

    print(
        "ACTION HISTORY VALIDATION"
    )

    print(
        "=" * 70
    )

    # -----------------------------------------------------
    # Basic size.
    # -----------------------------------------------------

    print()
    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    # -----------------------------------------------------
    # Action distribution.
    # -----------------------------------------------------

    print()
    print(
        "Action distribution:"
    )

    print(
        df["action"].value_counts()
    )

    # -----------------------------------------------------
    # Outcome distribution.
    # -----------------------------------------------------

    print()
    print(
        "Overall action outcome:"
    )

    print(
        df[
            "action_success"
        ].value_counts()
    )

    print()

    print(
        "Success rate by action:"
    )

    action_success = (
        df.groupby("action")[
            "action_success"
        ]
        .mean()
        .sort_values(
            ascending=False
        )
        * 100
    )

    print(
        action_success.round(2)
    )

    # -----------------------------------------------------
    # Success rate by failure category.
    # -----------------------------------------------------

    print()
    print(
        "Success rate by failure category:"
    )

    category_success = (
        df.groupby(
            [
                "failure_category",
                "action",
            ]
        )[
            "action_success"
        ]
        .mean()
        .unstack()
        * 100
    )

    print(
        category_success.round(2)
    )

    # -----------------------------------------------------
    # Revenue recovery by action.
    # -----------------------------------------------------

    print()
    print(
        "Recovered revenue by action:"
    )

    revenue_by_action = (
        df.groupby("action")[
            "recovered_amount"
        ]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    print(
        revenue_by_action
        .apply(
            lambda x: f"₹{x:,.2f}"
        )
    )

    # -----------------------------------------------------
    # Missing values.
    # -----------------------------------------------------

    print()
    print(
        "Missing values:"
    )

    missing = (
        df.isnull()
        .sum()
    )

    missing = missing[
        missing > 0
    ]

    if len(missing) == 0:

        print(
            "No missing values."
        )

    else:

        print(
            missing
        )

    # -----------------------------------------------------
    # Ground-truth leakage check.
    # -----------------------------------------------------

    forbidden_columns = {
        "success_probability",
        "true_probability",
        "best_action",
    }

    leaked_columns = (
        forbidden_columns
        .intersection(
            set(df.columns)
        )
    )

    print()
    print(
        "Ground-truth leakage check:"
    )

    if leaked_columns:

        raise ValueError(
            "Potential ground-truth leakage detected: "
            f"{leaked_columns}"
        )

    print(
        "PASS - hidden probabilities are not present."
    )

    # -----------------------------------------------------
    # Expected row count.
    # -----------------------------------------------------

    unique_events = (
        df[
            "recovery_event_id"
        ]
        .nunique()
    )

    unique_actions = (
        df["action"]
        .nunique()
    )

    expected_rows = (
        unique_events
        * unique_actions
    )

    print()
    print(
        f"Unique recovery events: "
        f"{unique_events:,}"
    )

    print(
        f"Unique actions: "
        f"{unique_actions}"
    )

    print(
        f"Expected rows: "
        f"{expected_rows:,}"
    )

    print(
        f"Actual rows: "
        f"{len(df):,}"
    )

    if len(df) == expected_rows:

        print(
            "PASS - every event has every action."
        )

    else:

        print(
            "WARNING - row count does not match "
            "event × action combinations."
        )

    print()
    print(
        "=" * 70
    )


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    print(
        "Loading datasets..."
    )

    # -----------------------------------------------------
    # Locate project root.
    # -----------------------------------------------------

    PROJECT_ROOT = (
        Path(__file__)
        .resolve()
        .parents[3]
    )

    DATA_DIR = (
        PROJECT_ROOT / "data"
    )

    customers_path = (
        DATA_DIR / "customers.csv"
    )

    payments_path = (
        DATA_DIR / "payments.csv"
    )

    recovery_events_path = (
        DATA_DIR / "recovery_events.csv"
    )

    action_history_path = (
        DATA_DIR
        / "recovery_action_history.csv"
    )

    # -----------------------------------------------------
    # Validate input files.
    # -----------------------------------------------------

    required_files = [
        customers_path,
        payments_path,
        recovery_events_path,
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required file not found:\n"
                f"{file_path}"
            )

    # -----------------------------------------------------
    # Load datasets.
    # -----------------------------------------------------

    customers_df = pd.read_csv(
        customers_path
    )

    payments_df = pd.read_csv(
        payments_path
    )

    recovery_events_df = pd.read_csv(
        recovery_events_path
    )

    print(
        f"Loaded "
        f"{len(customers_df):,} customers."
    )

    print(
        f"Loaded "
        f"{len(payments_df):,} payments."
    )

    print(
        f"Loaded "
        f"{len(recovery_events_df):,} recovery events."
    )

    # -----------------------------------------------------
    # Generate action history.
    # -----------------------------------------------------

    action_history_df = (
        generate_action_history(
            customers_df=customers_df,
            payments_df=payments_df,
            recovery_events_df=(
                recovery_events_df
            ),
        )
    )

    # -----------------------------------------------------
    # Save.
    # -----------------------------------------------------

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    action_history_df.to_csv(
        action_history_path,
        index=False,
    )

    print()
    print(
        f"Generated "
        f"{len(action_history_df):,} "
        f"action observations."
    )

    print(
        f"Saved to: "
        f"{action_history_path}"
    )

    # -----------------------------------------------------
    # Validate.
    # -----------------------------------------------------

    validate_action_history(
        action_history_df
    )

    # -----------------------------------------------------
    # Sample.
    # -----------------------------------------------------

    print()
    print(
        "Sample action history:"
    )

    print()

    print(
        action_history_df[
            [
                "recovery_event_id",
                "payment_id",
                "customer_id",
                "action",
                "failure_category",
                "amount",
                "action_success",
                "recovered_amount",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

    print()
    print(
        "Action history generation complete."
    )