from pathlib import Path
import random
from datetime import datetime, timedelta

import pandas as pd


# =========================================================
# Configuration
# =========================================================

RANDOM_SEED = 42

random.seed(RANDOM_SEED)

MAX_RECOVERY_WINDOW_HOURS = 72


# =========================================================
# Recovery Rules
# =========================================================

# Failures that are generally recoverable through
# automated intervention.
AUTOMATED_RECOVERY_CATEGORIES = {
    "temporary",
    "payment_method",
    "customer_action",
}


# Failures that should not be automatically retried.
PERMANENT_FAILURE_CATEGORIES = {
    "permanent",
}


# Failure-specific recovery windows.
RECOVERY_WINDOWS = {
    "temporary": 48,
    "payment_method": 72,
    "customer_action": 48,
    "permanent": 0,
}


# =========================================================
# Helper Functions
# =========================================================

def calculate_priority(
    amount: float,
    customer_recovery_rate: float,
    failure_category: str,
) -> str:
    """
    Determine recovery priority.

    Priority is based on:
    - money at risk
    - historical recovery likelihood
    - failure category
    """

    recovery_rate = float(
        customer_recovery_rate
    )

    # Permanent failures should never receive
    # an automated recovery priority.
    if failure_category == "permanent":
        return "none"

    # High-value + strong recovery probability.
    if amount >= 10_000 and recovery_rate >= 0.60:
        return "critical"

    # Strong recovery probability.
    if recovery_rate >= 0.70:
        return "high"

    # Medium opportunity.
    if recovery_rate >= 0.40:
        return "medium"

    return "low"


def calculate_recovery_score(
    amount: float,
    historical_recovery_rate: float,
    payment_success_rate: float,
    failure_category: str,
) -> float:
    """
    Calculate a deterministic recovery opportunity score.

    This is NOT our future ML model.

    It is only used to create useful recovery-event
    metadata for the simulator.
    """

    if failure_category == "permanent":
        return 0.0

    # Normalize amount into a bounded score.
    amount_score = min(
        amount / 50_000,
        1.0,
    )

    recovery_score = (
        historical_recovery_rate * 0.50
        + payment_success_rate * 0.30
        + amount_score * 0.20
    )

    return round(
        min(max(recovery_score, 0.0), 1.0),
        4,
    )


def determine_initial_action(
    failure_category: str,
    recovery_score: float,
    payment_method: str,
) -> str:
    """
    Determine a simple initial recommendation.

    IMPORTANT:
    This is NOT the AI agent.

    It provides an initial baseline classification.
    """

    if failure_category == "permanent":
        return "stop_recovery"

    if failure_category == "temporary":

        if recovery_score >= 0.60:
            return "schedule_retry"

        return "send_reminder"

    if failure_category == "payment_method":

        return "create_payment_link"

    if failure_category == "customer_action":

        return "send_payment_link"

    return "manual_review"


def calculate_recovery_window(
    failure_category: str,
) -> int:
    """
    Return the allowed automated recovery window
    in hours.
    """

    return RECOVERY_WINDOWS.get(
        failure_category,
        MAX_RECOVERY_WINDOW_HOURS,
    )


def is_eligible_for_recovery(
    payment: dict,
) -> bool:
    """
    Determine whether a failed payment should create
    a recovery opportunity.
    """

    # Only failed payments can enter recovery.
    if payment["status"] != "failed":
        return False

    failure_category = (
        payment["failure_category"]
    )

    # Permanent failures are not eligible for
    # automated recovery.
    if (
        failure_category
        in PERMANENT_FAILURE_CATEGORIES
    ):
        return False

    # Must have a valid amount.
    if float(payment["amount"]) <= 0:
        return False

    return True


# =========================================================
# Recovery Event Generator
# =========================================================

def generate_recovery_event(
    payment: dict,
    customer: dict,
    event_number: int,
) -> dict:
    """
    Convert a failed payment into a recovery event.
    """

    amount = float(
        payment["amount"]
    )

    failure_category = (
        payment["failure_category"]
    )

    historical_recovery_rate = float(
        customer["historical_recovery_rate"]
    )

    payment_success_rate = float(
        customer["payment_success_rate"]
    )

    recovery_score = calculate_recovery_score(
        amount=amount,
        historical_recovery_rate=(
            historical_recovery_rate
        ),
        payment_success_rate=(
            payment_success_rate
        ),
        failure_category=failure_category,
    )

    priority = calculate_priority(
        amount=amount,
        customer_recovery_rate=(
            historical_recovery_rate
        ),
        failure_category=failure_category,
    )

    initial_action = determine_initial_action(
        failure_category=failure_category,
        recovery_score=recovery_score,
        payment_method=payment[
            "payment_method"
        ],
    )

    recovery_window_hours = (
        calculate_recovery_window(
            failure_category
        )
    )

    detected_at = datetime.fromisoformat(
        payment["created_at"]
    )

    recovery_deadline = (
        detected_at
        + timedelta(
            hours=recovery_window_hours
        )
    )

    return {
        "recovery_event_id": (
            f"REV_{event_number:07d}"
        ),

        "payment_id": payment[
            "payment_id"
        ],

        "customer_id": payment[
            "customer_id"
        ],

        "amount_at_risk": amount,

        "failure_code": payment[
            "failure_code"
        ],

        "failure_category": failure_category,

        "payment_method": payment[
            "payment_method"
        ],

        "is_recurring": payment[
            "is_recurring"
        ],

        "detected_at": detected_at.isoformat(),

        "recovery_window_hours": (
            recovery_window_hours
        ),

        "recovery_deadline": (
            recovery_deadline.isoformat()
        ),

        "recovery_score": recovery_score,

        "priority": priority,

        "initial_action": initial_action,

        "attempt_number": int(
            payment["attempt_number"]
        ),

        "status": "pending",
    }


def generate_recovery_events(
    payments_df: pd.DataFrame,
    customers_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate recovery events from eligible failed payments.
    """

    # Convert customer data into a fast lookup dictionary.
    customers_lookup = (
        customers_df
        .set_index("customer_id")
        .to_dict(orient="index")
    )

    recovery_events = []

    event_number = 1

    for payment in payments_df.to_dict(
        orient="records"
    ):

        if not is_eligible_for_recovery(
            payment
        ):
            continue

        customer_id = payment[
            "customer_id"
        ]

        customer = customers_lookup.get(
            customer_id
        )

        if customer is None:
            continue

        event = generate_recovery_event(
            payment=payment,
            customer=customer,
            event_number=event_number,
        )

        recovery_events.append(event)

        event_number += 1

    return pd.DataFrame(
        recovery_events
    )


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    print(
        "Loading payment and customer datasets..."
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

    # -----------------------------------------------------
    # Validate input files.
    # -----------------------------------------------------

    if not customers_path.exists():

        raise FileNotFoundError(
            f"Customer dataset not found:\n"
            f"{customers_path}\n\n"
            f"Run data_generator.py first."
        )

    if not payments_path.exists():

        raise FileNotFoundError(
            f"Payment dataset not found:\n"
            f"{payments_path}\n\n"
            f"Run payment_generator.py first."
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

    print(
        f"Loaded {len(customers_df):,} customers."
    )

    print(
        f"Loaded {len(payments_df):,} payments."
    )

    print()

    # -----------------------------------------------------
    # Generate recovery events.
    # -----------------------------------------------------

    print(
        "Identifying recovery opportunities..."
    )

    recovery_events_df = (
        generate_recovery_events(
            payments_df=payments_df,
            customers_df=customers_df,
        )
    )

    # -----------------------------------------------------
    # Save dataset.
    # -----------------------------------------------------

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    recovery_events_df.to_csv(
        recovery_events_path,
        index=False,
    )

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    print()

    print(
        f"Generated "
        f"{len(recovery_events_df):,} "
        f"recovery opportunities."
    )

    print(
        f"Saved to: "
        f"{recovery_events_path}"
    )

    print()

    print(
        "Recovery priority distribution:"
    )

    print(
        recovery_events_df[
            "priority"
        ].value_counts()
    )

    print()

    print(
        "Failure category distribution:"
    )

    print(
        recovery_events_df[
            "failure_category"
        ].value_counts()
    )

    print()

    print(
        "Initial action distribution:"
    )

    print(
        recovery_events_df[
            "initial_action"
        ].value_counts()
    )

    print()

    print(
        "Recurring recovery opportunities:"
    )

    print(
        recovery_events_df[
            "is_recurring"
        ].value_counts()
    )

    print()

    print(
        "Total revenue at risk:"
    )

    total_at_risk = (
        recovery_events_df[
            "amount_at_risk"
        ].sum()
    )

    print(
        f"₹{total_at_risk:,.2f}"
    )

    print()

    print(
        "Sample recovery events:"
    )

    print(
        recovery_events_df
        .head(10)
        .to_string(index=False)
    )

    print()

    print(
        "Recovery event generation complete."
    )