from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data"

BATCH_RESULTS_PATH = DATA_DIR / "agent_batch_results.csv"
BATCH_METRICS_PATH = DATA_DIR / "agent_batch_metrics.json"

RECOVERY_EVENTS_PATH = DATA_DIR / "recovery_events.csv"
PAYMENTS_PATH = DATA_DIR / "payments.csv"
CUSTOMERS_PATH = DATA_DIR / "customers.csv"

OUTPUT_CSV_PATH = DATA_DIR / "segment_evaluation_results.csv"
OUTPUT_JSON_PATH = DATA_DIR / "segment_evaluation_metrics.json"


# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_OUTCOMES = {
    "recovered",
    "failed",
    "pending",
}

KNOWN_ACTIONS = {
    "retry_now",
    "retry_later",
    "create_payment_link",
    "send_payment_link",
    "send_reminder",
    "manual_review",
}


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def money(value: Any) -> float:
    """
    Safely convert a value to a floating-point amount.
    """
    if value is None:
        return 0.0

    if isinstance(value, str):
        value = (
            value.replace("₹", "")
            .replace(",", "")
            .strip()
        )

    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def pct(numerator: float, denominator: float) -> float:
    """
    Percentage helper.
    """
    if denominator == 0:
        return 0.0

    return (numerator / denominator) * 100.0


def safe_string(value: Any, default: str = "unknown") -> str:
    """
    Normalize categorical values.
    """
    if value is None:
        return default

    value = str(value).strip()

    if not value:
        return default

    return value


def print_section(title: str) -> None:
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def print_subsection(title: str) -> None:
    print()
    print(title)
    print("-" * 80)


# ============================================================
# FILE VALIDATION
# ============================================================

def validate_required_files() -> None:
    required_files = [
        BATCH_RESULTS_PATH,
        RECOVERY_EVENTS_PATH,
        PAYMENTS_PATH,
        CUSTOMERS_PATH,
    ]

    missing = [
        path
        for path in required_files
        if not path.exists()
    ]

    if missing:
        message = "\n".join(
            f"  - {path}"
            for path in missing
        )

        raise FileNotFoundError(
            "Required evaluation files are missing:\n"
            + message
        )


# ============================================================
# DATA LOADING
# ============================================================

def load_data() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame | None,
]:
    print("Loading segment evaluation datasets...")

    validate_required_files()

    batch_df = pd.read_csv(
        BATCH_RESULTS_PATH
    )

    recovery_df = pd.read_csv(
        RECOVERY_EVENTS_PATH
    )

    payments_df = pd.read_csv(
        PAYMENTS_PATH
    )

    customers_df = pd.read_csv(
        CUSTOMERS_PATH
    )

    metrics_df = None

    if BATCH_METRICS_PATH.exists():
        try:
            with open(
                BATCH_METRICS_PATH,
                "r",
                encoding="utf-8",
            ) as file:
                metrics_data = json.load(file)

            if isinstance(metrics_data, dict):
                metrics_df = pd.DataFrame(
                    [metrics_data]
                )

        except Exception:
            metrics_df = None

    print(
        f"Loaded batch results: "
        f"{len(batch_df):,}"
    )

    print(
        f"Loaded recovery events: "
        f"{len(recovery_df):,}"
    )

    print(
        f"Loaded payments: "
        f"{len(payments_df):,}"
    )

    print(
        f"Loaded customers: "
        f"{len(customers_df):,}"
    )

    return (
        batch_df,
        recovery_df,
        payments_df,
        customers_df,
    )


# ============================================================
# COLUMN NORMALIZATION
# ============================================================

def normalize_columns(
    batch_df: pd.DataFrame,
    recovery_df: pd.DataFrame,
    payments_df: pd.DataFrame,
    customers_df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Normalize obvious identifier aliases.

    The evaluator is deliberately tolerant because the
    batch runner and simulator have evolved over several
    iterations.
    """

    def rename_first_existing(
        df: pd.DataFrame,
        candidates: List[str],
        target: str,
    ) -> pd.DataFrame:

        if target in df.columns:
            return df

        for candidate in candidates:
            if candidate in df.columns:
                return df.rename(
                    columns={
                        candidate: target
                    }
                )

        return df

    # Batch identifiers.
    batch_df = rename_first_existing(
        batch_df,
        [
            "recovery_event_id",
            "event_id",
            "recovery_id",
        ],
        "recovery_event_id",
    )

    batch_df = rename_first_existing(
        batch_df,
        [
            "payment_id",
        ],
        "payment_id",
    )

    batch_df = rename_first_existing(
        batch_df,
        [
            "customer_id",
        ],
        "customer_id",
    )

    # Recovery identifiers.
    recovery_df = rename_first_existing(
        recovery_df,
        [
            "recovery_event_id",
            "event_id",
            "recovery_id",
        ],
        "recovery_event_id",
    )

    recovery_df = rename_first_existing(
        recovery_df,
        [
            "payment_id",
        ],
        "payment_id",
    )

    recovery_df = rename_first_existing(
        recovery_df,
        [
            "customer_id",
        ],
        "customer_id",
    )

    # Payment identifiers.
    payments_df = rename_first_existing(
        payments_df,
        [
            "payment_id",
        ],
        "payment_id",
    )

    payments_df = rename_first_existing(
        payments_df,
        [
            "customer_id",
        ],
        "customer_id",
    )

    # Customer identifier.
    customers_df = rename_first_existing(
        customers_df,
        [
            "customer_id",
        ],
        "customer_id",
    )

    return (
        batch_df,
        recovery_df,
        payments_df,
        customers_df,
    )


# ============================================================
# SCHEMA VALIDATION
# ============================================================

def validate_schema(
    batch_df: pd.DataFrame,
    recovery_df: pd.DataFrame,
    payments_df: pd.DataFrame,
    customers_df: pd.DataFrame,
) -> None:

    print_subsection(
        "DATASET SCHEMA VALIDATION"
    )

    required_batch = {
        "recovery_event_id",
        "payment_id",
        "customer_id",
    }

    missing_batch = (
        required_batch
        - set(batch_df.columns)
    )

    if missing_batch:
        raise ValueError(
            "Batch results missing required "
            f"columns: {sorted(missing_batch)}"
        )

    required_recovery = {
        "recovery_event_id",
    }

    missing_recovery = (
        required_recovery
        - set(recovery_df.columns)
    )

    if missing_recovery:
        raise ValueError(
            "Recovery events missing required "
            f"columns: {sorted(missing_recovery)}"
        )

    required_payment = {
        "payment_id",
        "customer_id",
    }

    missing_payment = (
        required_payment
        - set(payments_df.columns)
    )

    if missing_payment:
        raise ValueError(
            "Payments missing required "
            f"columns: {sorted(missing_payment)}"
        )

    required_customer = {
        "customer_id",
    }

    missing_customer = (
        required_customer
        - set(customers_df.columns)
    )

    if missing_customer:
        raise ValueError(
            "Customers missing required "
            f"columns: {sorted(missing_customer)}"
        )

    print("Dataset schema validation: PASS")


# ============================================================
# BATCH COLUMN DISCOVERY
# ============================================================

def discover_batch_columns(
    batch_df: pd.DataFrame,
) -> Dict[str, str | None]:
    """
    Find the important batch-result columns.

    This makes the evaluator resilient to small naming
    changes in batch_runner.py.
    """

    aliases = {
        "action": [
            "ai_action",
            "selected_action",
            "action",
            "recommended_action",
        ],

        "outcome": [
            "outcome",
            "final_outcome",
            "verification_outcome",
            "status",
        ],

        "recovered_amount": [
            "recovered_amount",
            "actual_recovered_amount",
            "recovery_amount",
        ],

        "amount_at_risk": [
            "amount_at_risk",
            "amount",
            "revenue_at_risk",
        ],

        "predicted_probability": [
            "predicted_probability",
            "recovery_probability",
            "probability",
        ],

        "expected_recovery": [
            "expected_recovery",
            "expected_recovery_amount",
        ],
    }

    result: Dict[str, str | None] = {}

    for logical_name, candidates in aliases.items():

        result[logical_name] = None

        for candidate in candidates:
            if candidate in batch_df.columns:
                result[logical_name] = candidate
                break

    return result


# ============================================================
# BUILD MASTER EVALUATION DATASET
# ============================================================

def build_master_dataframe(
    batch_df: pd.DataFrame,
    recovery_df: pd.DataFrame,
    payments_df: pd.DataFrame,
    customers_df: pd.DataFrame,
) -> pd.DataFrame:

    print_subsection(
        "BUILDING MASTER EVALUATION DATASET"
    )

    columns = discover_batch_columns(
        batch_df
    )

    print("Detected batch columns:")

    for logical_name, column_name in columns.items():
        print(
            f"  {logical_name:24s}: "
            f"{column_name}"
        )

    required_action_column = (
        columns["action"]
    )

    if required_action_column is None:
        raise ValueError(
            "Could not find selected action "
            "column in agent_batch_results.csv.\n"
            f"Available columns: "
            f"{list(batch_df.columns)}"
        )

    required_outcome_column = (
        columns["outcome"]
    )

    if required_outcome_column is None:
        raise ValueError(
            "Could not find outcome column "
            "in agent_batch_results.csv.\n"
            f"Available columns: "
            f"{list(batch_df.columns)}"
        )

    # --------------------------------------------------------
    # Keep only columns required from the batch.
    # --------------------------------------------------------

    master = batch_df.copy()

    master["selected_action"] = (
        master[required_action_column]
        .map(safe_string)
    )

    master["observed_outcome"] = (
        master[required_outcome_column]
        .map(safe_string)
    )

    recovered_column = (
        columns["recovered_amount"]
    )

    if recovered_column:
        master["recovered_amount"] = (
            master[recovered_column]
            .map(money)
        )
    else:
        master["recovered_amount"] = 0.0

    amount_column = (
        columns["amount_at_risk"]
    )

    if amount_column:
        master["amount_at_risk"] = (
            master[amount_column]
            .map(money)
        )

    # --------------------------------------------------------
    # Merge recovery event metadata.
    # --------------------------------------------------------

    recovery_columns = [
        column
        for column in [
            "recovery_event_id",
            "priority",
            "recovery_score",
            "recovery_window_hours",
            "detected_at",
            "recovery_deadline",
        ]
        if column in recovery_df.columns
    ]

    recovery_meta = (
        recovery_df[
            recovery_columns
        ]
        .drop_duplicates(
            subset=["recovery_event_id"]
        )
    )

    master = master.merge(
        recovery_meta,
        on="recovery_event_id",
        how="left",
        suffixes=(
            "",
            "_recovery",
        ),
    )

    # --------------------------------------------------------
    # Merge payment metadata.
    # --------------------------------------------------------

    payment_columns = [
        column
        for column in [
            "payment_id",
            "customer_id",
            "amount",
            "currency",
            "payment_method",
            "payment_type",
            "failure_code",
            "failure_category",
            "attempt_number",
            "is_recurring",
            "created_at",
        ]
        if column in payments_df.columns
    ]

    payment_meta = (
        payments_df[
            payment_columns
        ]
        .drop_duplicates(
            subset=["payment_id"]
        )
    )

    master = master.merge(
        payment_meta,
        on="payment_id",
        how="left",
        suffixes=(
            "",
            "_payment",
        ),
    )

    # --------------------------------------------------------
    # Merge customer metadata.
    # --------------------------------------------------------

    customer_columns = [
        column
        for column in [
            "customer_id",
            "customer_profile",
            "preferred_payment_method",
            "account_age_days",
            "avg_transaction_value",
            "payment_success_rate",
            "historical_recovery_rate",
            "notification_response_rate",
            "consent_status",
        ]
        if column in customers_df.columns
    ]

    customer_meta = (
        customers_df[
            customer_columns
        ]
        .drop_duplicates(
            subset=["customer_id"]
        )
    )

    master = master.merge(
        customer_meta,
        on="customer_id",
        how="left",
        suffixes=(
            "",
            "_customer",
        ),
    )

    # --------------------------------------------------------
    # Resolve amount.
    # --------------------------------------------------------

    if "amount" in master.columns:
        payment_amount = (
            master["amount"]
            .map(money)
        )

        if "amount_at_risk" not in master.columns:
            master["amount_at_risk"] = (
                payment_amount
            )
        else:
            master["amount_at_risk"] = (
                master["amount_at_risk"]
                .where(
                    master["amount_at_risk"] > 0,
                    payment_amount,
                )
            )

    # --------------------------------------------------------
    # Derived outcome fields.
    # --------------------------------------------------------

    master["is_recovered"] = (
        master["observed_outcome"]
        .str.lower()
        .eq("recovered")
    )

    master["is_failed"] = (
        master["observed_outcome"]
        .str.lower()
        .eq("failed")
    )

    master["is_pending"] = (
        master["observed_outcome"]
        .str.lower()
        .eq("pending")
    )

    master["manual_review"] = (
        master["selected_action"]
        .str.lower()
        .eq("manual_review")
    )

    master["revenue_not_recovered"] = (
        master["amount_at_risk"].map(money)
        - master["recovered_amount"].map(money)
    )

    master["revenue_not_recovered"] = (
        master["revenue_not_recovered"]
        .clip(lower=0)
    )

    # --------------------------------------------------------
    # Normalize segmentation fields.
    # --------------------------------------------------------

    categorical_columns = [
        "failure_category",
        "failure_code",
        "payment_method",
        "payment_type",
        "customer_profile",
        "preferred_payment_method",
        "priority",
        "selected_action",
        "observed_outcome",
    ]

    for column in categorical_columns:
        if column in master.columns:
            master[column] = (
                master[column]
                .map(safe_string)
            )
        else:
            master[column] = "unknown"

    print(
        f"Master evaluation rows: "
        f"{len(master):,}"
    )

    return master


# ============================================================
# GENERIC SEGMENT ANALYSIS
# ============================================================

def analyze_segment(
    df: pd.DataFrame,
    dimension: str,
) -> pd.DataFrame:

    if dimension not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby(
            dimension,
            dropna=False,
        )
        .agg(
            events=(
                "recovery_event_id",
                "nunique",
            ),

            revenue_at_risk=(
                "amount_at_risk",
                "sum",
            ),

            recovered_revenue=(
                "recovered_amount",
                "sum",
            ),

            recovered_events=(
                "is_recovered",
                "sum",
            ),

            failed_events=(
                "is_failed",
                "sum",
            ),

            pending_events=(
                "is_pending",
                "sum",
            ),

            manual_reviews=(
                "manual_review",
                "sum",
            ),
        )
        .reset_index()
    )

    grouped["recovery_rate"] = (
        grouped["recovered_events"]
        / grouped["events"]
        * 100.0
    )

    grouped["failure_rate"] = (
        grouped["failed_events"]
        / grouped["events"]
        * 100.0
    )

    grouped["pending_rate"] = (
        grouped["pending_events"]
        / grouped["events"]
        * 100.0
    )

    grouped["manual_review_rate"] = (
        grouped["manual_reviews"]
        / grouped["events"]
        * 100.0
    )

    grouped["revenue_capture"] = np.where(
        grouped["revenue_at_risk"] > 0,
        grouped["recovered_revenue"]
        / grouped["revenue_at_risk"]
        * 100.0,
        0.0,
    )

    grouped["average_recovered_amount"] = np.where(
        grouped["recovered_events"] > 0,
        grouped["recovered_revenue"]
        / grouped["recovered_events"],
        0.0,
    )

    grouped["average_revenue_at_risk"] = np.where(
        grouped["events"] > 0,
        grouped["revenue_at_risk"]
        / grouped["events"],
        0.0,
    )

    return grouped.sort_values(
        by="recovered_revenue",
        ascending=False,
    )


# ============================================================
# ACTION ANALYSIS
# ============================================================

def analyze_actions(
    df: pd.DataFrame,
) -> pd.DataFrame:

    grouped = (
        df.groupby(
            "selected_action",
            dropna=False,
        )
        .agg(
            events=(
                "recovery_event_id",
                "nunique",
            ),

            revenue_at_risk=(
                "amount_at_risk",
                "sum",
            ),

            recovered_revenue=(
                "recovered_amount",
                "sum",
            ),

            recovered_events=(
                "is_recovered",
                "sum",
            ),

            failed_events=(
                "is_failed",
                "sum",
            ),

            pending_events=(
                "is_pending",
                "sum",
            ),
        )
        .reset_index()
    )

    grouped["recovery_rate"] = (
        grouped["recovered_events"]
        / grouped["events"]
        * 100.0
    )

    grouped["failure_rate"] = (
        grouped["failed_events"]
        / grouped["events"]
        * 100.0
    )

    grouped["pending_rate"] = (
        grouped["pending_events"]
        / grouped["events"]
        * 100.0
    )

    grouped["revenue_capture"] = np.where(
        grouped["revenue_at_risk"] > 0,
        grouped["recovered_revenue"]
        / grouped["revenue_at_risk"]
        * 100.0,
        0.0,
    )

    grouped["average_recovered_amount"] = np.where(
        grouped["recovered_events"] > 0,
        grouped["recovered_revenue"]
        / grouped["recovered_events"],
        0.0,
    )

    return grouped.sort_values(
        by="recovered_revenue",
        ascending=False,
    )


# ============================================================
# ACTION × SEGMENT ANALYSIS
# ============================================================

def analyze_action_by_segment(
    df: pd.DataFrame,
    dimension: str,
) -> pd.DataFrame:

    if dimension not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby(
            [
                dimension,
                "selected_action",
            ],
            dropna=False,
        )
        .agg(
            events=(
                "recovery_event_id",
                "nunique",
            ),

            revenue_at_risk=(
                "amount_at_risk",
                "sum",
            ),

            recovered_revenue=(
                "recovered_amount",
                "sum",
            ),

            recovered_events=(
                "is_recovered",
                "sum",
            ),
        )
        .reset_index()
    )

    grouped["recovery_rate"] = np.where(
        grouped["events"] > 0,
        grouped["recovered_events"]
        / grouped["events"]
        * 100.0,
        0.0,
    )

    grouped["revenue_capture"] = np.where(
        grouped["revenue_at_risk"] > 0,
        grouped["recovered_revenue"]
        / grouped["revenue_at_risk"]
        * 100.0,
        0.0,
    )

    return grouped.sort_values(
        by=[
            dimension,
            "recovered_revenue",
        ],
        ascending=[
            True,
            False,
        ],
    )


# ============================================================
# TOP / WORST SEGMENTS
# ============================================================

def get_top_segments(
    segment_df: pd.DataFrame,
    dimension: str,
    minimum_events: int = 25,
) -> List[Dict[str, Any]]:

    if segment_df.empty:
        return []

    filtered = segment_df[
        segment_df["events"]
        >= minimum_events
    ].copy()

    if filtered.empty:
        filtered = segment_df.copy()

    filtered = filtered.sort_values(
        by="revenue_capture",
        ascending=False,
    )

    return (
        filtered.head(5)
        .replace(
            {
                np.nan: None,
            }
        )
        .to_dict(
            orient="records"
        )
    )


def get_worst_segments(
    segment_df: pd.DataFrame,
    dimension: str,
    minimum_events: int = 25,
) -> List[Dict[str, Any]]:

    if segment_df.empty:
        return []

    filtered = segment_df[
        segment_df["events"]
        >= minimum_events
    ].copy()

    if filtered.empty:
        filtered = segment_df.copy()

    filtered = filtered.sort_values(
        by="revenue_capture",
        ascending=True,
    )

    return (
        filtered.head(5)
        .replace(
            {
                np.nan: None,
            }
        )
        .to_dict(
            orient="records"
        )
    )


# ============================================================
# OVERALL METRICS
# ============================================================

def calculate_overall_metrics(
    df: pd.DataFrame,
) -> Dict[str, Any]:

    events = int(
        df["recovery_event_id"]
        .nunique()
    )

    revenue_at_risk = float(
        df["amount_at_risk"]
        .map(money)
        .sum()
    )

    recovered_revenue = float(
        df["recovered_amount"]
        .map(money)
        .sum()
    )

    recovered_events = int(
        df["is_recovered"]
        .sum()
    )

    failed_events = int(
        df["is_failed"]
        .sum()
    )

    pending_events = int(
        df["is_pending"]
        .sum()
    )

    manual_reviews = int(
        df["manual_review"]
        .sum()
    )

    return {
        "events": events,

        "revenue_at_risk": (
            revenue_at_risk
        ),

        "recovered_revenue": (
            recovered_revenue
        ),

        "unrecovered_revenue": max(
            revenue_at_risk
            - recovered_revenue,
            0.0,
        ),

        "recovered_events": (
            recovered_events
        ),

        "failed_events": (
            failed_events
        ),

        "pending_events": (
            pending_events
        ),

        "manual_review_events": (
            manual_reviews
        ),

        "recovery_rate": pct(
            recovered_events,
            events,
        ),

        "failure_rate": pct(
            failed_events,
            events,
        ),

        "pending_rate": pct(
            pending_events,
            events,
        ),

        "manual_review_rate": pct(
            manual_reviews,
            events,
        ),

        "revenue_capture": pct(
            recovered_revenue,
            revenue_at_risk,
        ),

        "average_recovered_amount": (
            recovered_revenue
            / recovered_events
            if recovered_events
            else 0.0
        ),

        "average_revenue_at_risk": (
            revenue_at_risk
            / events
            if events
            else 0.0
        ),
    }


# ============================================================
# ACTION MIX
# ============================================================

def calculate_action_mix(
    df: pd.DataFrame,
) -> Dict[str, Dict[str, Any]]:

    counts = (
        df["selected_action"]
        .value_counts()
    )

    total = len(df)

    result = {}

    for action, count in counts.items():

        result[str(action)] = {
            "events": int(count),

            "percentage": pct(
                count,
                total,
            ),
        }

    return result


# ============================================================
# DATA QUALITY
# ============================================================

def calculate_data_quality(
    df: pd.DataFrame,
) -> Dict[str, Any]:

    expected_outcome_mask = (
        df["observed_outcome"]
        .str.lower()
        .isin(EXPECTED_OUTCOMES)
    )

    unknown_actions = sorted(
        set(
            df["selected_action"]
            .dropna()
            .astype(str)
        )
        - KNOWN_ACTIONS
    )

    return {
        "rows": int(len(df)),

        "unique_recovery_events": int(
            df["recovery_event_id"]
            .nunique()
        ),

        "duplicate_event_rows": int(
            df["recovery_event_id"]
            .duplicated()
            .sum()
        ),

        "unknown_outcome_rows": int(
            (~expected_outcome_mask)
            .sum()
        ),

        "unknown_actions": (
            unknown_actions
        ),

        "missing_failure_category": int(
            (
                df["failure_category"]
                == "unknown"
            ).sum()
        ),

        "missing_failure_code": int(
            (
                df["failure_code"]
                == "unknown"
            ).sum()
        ),

        "missing_payment_method": int(
            (
                df["payment_method"]
                == "unknown"
            ).sum()
        ),

        "missing_customer_profile": int(
            (
                df["customer_profile"]
                == "unknown"
            ).sum()
        ),
    }


# ============================================================
# PRINT SEGMENT TABLE
# ============================================================

def print_segment_table(
    title: str,
    df: pd.DataFrame,
    dimension: str,
) -> None:

    print_subsection(title)

    if df.empty:
        print("No data available.")
        return

    display_columns = [
        dimension,
        "events",
        "revenue_at_risk",
        "recovered_revenue",
        "recovery_rate",
        "revenue_capture",
        "failure_rate",
        "pending_rate",
    ]

    display_columns = [
        column
        for column in display_columns
        if column in df.columns
    ]

    display = df[
        display_columns
    ].copy()

    if "revenue_at_risk" in display:
        display["revenue_at_risk"] = (
            display["revenue_at_risk"]
            .map(
                lambda x:
                f"₹{x:,.2f}"
            )
        )

    if "recovered_revenue" in display:
        display["recovered_revenue"] = (
            display["recovered_revenue"]
            .map(
                lambda x:
                f"₹{x:,.2f}"
            )
        )

    for column in [
        "recovery_rate",
        "revenue_capture",
        "failure_rate",
        "pending_rate",
    ]:
        if column in display.columns:
            display[column] = (
                display[column]
                .map(
                    lambda x:
                    f"{x:.2f}%"
                )
            )

    print(
        display.to_string(
            index=False
        )
    )


# ============================================================
# PRINT ACTION TABLE
# ============================================================

def print_action_table(
    df: pd.DataFrame,
) -> None:

    print_subsection(
        "ACTION PERFORMANCE"
    )

    display = df.copy()

    if display.empty:
        print("No action data available.")
        return

    display["revenue_at_risk"] = (
        display["revenue_at_risk"]
        .map(
            lambda x:
            f"₹{x:,.2f}"
        )
    )

    display["recovered_revenue"] = (
        display["recovered_revenue"]
        .map(
            lambda x:
            f"₹{x:,.2f}"
        )
    )

    for column in [
        "recovery_rate",
        "revenue_capture",
        "failure_rate",
        "pending_rate",
    ]:
        if column in display.columns:
            display[column] = (
                display[column]
                .map(
                    lambda x:
                    f"{x:.2f}%"
                )
            )

    print(
        display.to_string(
            index=False
        )
    )


# ============================================================
# JSON SERIALIZATION
# ============================================================

def make_json_safe(
    value: Any,
) -> Any:

    if isinstance(
        value,
        dict,
    ):
        return {
            str(key): make_json_safe(
                item
            )
            for key, item in value.items()
        }

    if isinstance(
        value,
        list,
    ):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(
        value,
        tuple,
    ):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(
        value,
        (
            np.integer,
            np.int64,
            np.int32,
        ),
    ):
        return int(value)

    if isinstance(
        value,
        (
            np.floating,
            np.float64,
            np.float32,
        ),
    ):
        return float(value)

    if isinstance(
        value,
        np.bool_,
    ):
        return bool(value)

    if pd.isna(value):
        return None

    return value


# ============================================================
# MAIN EVALUATION
# ============================================================

def run_segment_evaluation() -> Dict[str, Any]:

    print()
    print(
        "=" * 80
    )
    print(
        "REVENUE RECOVERY - SEGMENT EVALUATION"
    )
    print(
        "=" * 80
    )

    (
        batch_df,
        recovery_df,
        payments_df,
        customers_df,
    ) = load_data()

    (
        batch_df,
        recovery_df,
        payments_df,
        customers_df,
    ) = normalize_columns(
        batch_df,
        recovery_df,
        payments_df,
        customers_df,
    )

    validate_schema(
        batch_df,
        recovery_df,
        payments_df,
        customers_df,
    )

    master = build_master_dataframe(
        batch_df,
        recovery_df,
        payments_df,
        customers_df,
    )

    # --------------------------------------------------------
    # Overall
    # --------------------------------------------------------

    overall = calculate_overall_metrics(
        master
    )

    # --------------------------------------------------------
    # Segments
    # --------------------------------------------------------

    dimensions = [
        "failure_category",
        "failure_code",
        "payment_method",
        "payment_type",
        "customer_profile",
        "preferred_payment_method",
        "priority",
    ]

    segment_results = {}

    for dimension in dimensions:
        segment_results[dimension] = (
            analyze_segment(
                master,
                dimension,
            )
        )

    # --------------------------------------------------------
    # Action performance
    # --------------------------------------------------------

    action_results = analyze_actions(
        master
    )

    # --------------------------------------------------------
    # Action × segment
    # --------------------------------------------------------

    action_by_segment = {}

    for dimension in [
        "failure_category",
        "failure_code",
        "payment_method",
        "customer_profile",
        "priority",
    ]:
        action_by_segment[dimension] = (
            analyze_action_by_segment(
                master,
                dimension,
            )
        )

    # --------------------------------------------------------
    # Print overall
    # --------------------------------------------------------

    print_section(
        "OVERALL RECOVERY PERFORMANCE"
    )

    print(
        f"Recovery events       : "
        f"{overall['events']:,}"
    )

    print(
        f"Recovered events      : "
        f"{overall['recovered_events']:,}"
    )

    print(
        f"Failed events         : "
        f"{overall['failed_events']:,}"
    )

    print(
        f"Pending events        : "
        f"{overall['pending_events']:,}"
    )

    print(
        f"Manual review         : "
        f"{overall['manual_review_events']:,}"
    )

    print(
        f"Revenue at risk       : "
        f"₹{overall['revenue_at_risk']:,.2f}"
    )

    print(
        f"Recovered revenue     : "
        f"₹{overall['recovered_revenue']:,.2f}"
    )

    print(
        f"Revenue capture       : "
        f"{overall['revenue_capture']:.2f}%"
    )

    print(
        f"Recovery rate         : "
        f"{overall['recovery_rate']:.2f}%"
    )

    print(
        f"Failure rate          : "
        f"{overall['failure_rate']:.2f}%"
    )

    print(
        f"Pending rate          : "
        f"{overall['pending_rate']:.2f}%"
    )

    print(
        f"Manual review rate    : "
        f"{overall['manual_review_rate']:.2f}%"
    )

    # --------------------------------------------------------
    # Action performance
    # --------------------------------------------------------

    print_action_table(
        action_results
    )

    # --------------------------------------------------------
    # Segment tables
    # --------------------------------------------------------

    pretty_names = {
        "failure_category":
            "FAILURE CATEGORY ANALYSIS",

        "failure_code":
            "FAILURE CODE ANALYSIS",

        "payment_method":
            "PAYMENT METHOD ANALYSIS",

        "payment_type":
            "PAYMENT TYPE ANALYSIS",

        "customer_profile":
            "CUSTOMER PROFILE ANALYSIS",

        "preferred_payment_method":
            "PREFERRED PAYMENT METHOD ANALYSIS",

        "priority":
            "PRIORITY ANALYSIS",
    }

    for dimension in dimensions:

        print_segment_table(
            pretty_names[
                dimension
            ],
            segment_results[
                dimension
            ],
            dimension,
        )

    # --------------------------------------------------------
    # Action × failure category
    # --------------------------------------------------------

    action_category = (
        action_by_segment[
            "failure_category"
        ]
    )

    print_subsection(
        "ACTION × FAILURE CATEGORY"
    )

    if not action_category.empty:

        display = action_category.copy()

        display["recovered_revenue"] = (
            display["recovered_revenue"]
            .map(
                lambda x:
                f"₹{x:,.2f}"
            )
        )

        display["recovery_rate"] = (
            display["recovery_rate"]
            .map(
                lambda x:
                f"{x:.2f}%"
            )
        )

        display["revenue_capture"] = (
            display["revenue_capture"]
            .map(
                lambda x:
                f"{x:.2f}%"
            )
        )

        print(
            display.to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # Action × customer profile
    # --------------------------------------------------------

    profile_action = (
        action_by_segment[
            "customer_profile"
        ]
    )

    print_subsection(
        "ACTION × CUSTOMER PROFILE"
    )

    if not profile_action.empty:

        display = profile_action.copy()

        display["recovered_revenue"] = (
            display["recovered_revenue"]
            .map(
                lambda x:
                f"₹{x:,.2f}"
            )
        )

        display["recovery_rate"] = (
            display["recovery_rate"]
            .map(
                lambda x:
                f"{x:.2f}%"
            )
        )

        display["revenue_capture"] = (
            display["revenue_capture"]
            .map(
                lambda x:
                f"{x:.2f}%"
            )
        )

        print(
            display.to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # Top / worst segments
    # --------------------------------------------------------

    top_segments = {}
    worst_segments = {}

    for dimension in dimensions:

        top_segments[
            dimension
        ] = get_top_segments(
            segment_results[
                dimension
            ],
            dimension,
        )

        worst_segments[
            dimension
        ] = get_worst_segments(
            segment_results[
                dimension
            ],
            dimension,
        )

    # --------------------------------------------------------
    # Action mix
    # --------------------------------------------------------

    action_mix = calculate_action_mix(
        master
    )

    print_subsection(
        "ACTION MIX"
    )

    for action, values in action_mix.items():

        print(
            f"{action:25s} "
            f"{values['events']:6d} "
            f"({values['percentage']:6.2f}%)"
        )

    # --------------------------------------------------------
    # Data quality
    # --------------------------------------------------------

    data_quality = calculate_data_quality(
        master
    )

    print_subsection(
        "DATA QUALITY"
    )

    print(
        json.dumps(
            data_quality,
            indent=2,
        )
    )

    # --------------------------------------------------------
    # Build JSON report
    # --------------------------------------------------------

    report = {
        "evaluation": {
            "name":
                "Revenue Recovery Segment Evaluation",

            "version":
                "1.0",

            "source":
                "agent_batch_results.csv",
        },

        "overall":
            overall,

        "action_mix":
            action_mix,

        "action_performance":
            action_results
            .replace(
                {
                    np.nan: None
                }
            )
            .to_dict(
                orient="records"
            ),

        "segments": {},

        "action_by_segment": {},

        "top_segments":
            top_segments,

        "worst_segments":
            worst_segments,

        "data_quality":
            data_quality,
    }

    for dimension in dimensions:

        report["segments"][
            dimension
        ] = (
            segment_results[
                dimension
            ]
            .replace(
                {
                    np.nan: None
                }
            )
            .to_dict(
                orient="records"
            )
        )

    for dimension, result_df in (
        action_by_segment.items()
    ):

        report["action_by_segment"][
            dimension
        ] = (
            result_df
            .replace(
                {
                    np.nan: None
                }
            )
            .to_dict(
                orient="records"
            )
        )

    report = make_json_safe(
        report
    )

    # --------------------------------------------------------
    # Save detailed CSV
    # --------------------------------------------------------

    master.to_csv(
        OUTPUT_CSV_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Save JSON metrics
    # --------------------------------------------------------

    with open(
        OUTPUT_JSON_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print_section(
        "SEGMENT EVALUATION COMPLETE"
    )

    print(
        f"Events evaluated      : "
        f"{overall['events']:,}"
    )

    print(
        f"Recovery rate         : "
        f"{overall['recovery_rate']:.2f}%"
    )

    print(
        f"Revenue capture       : "
        f"{overall['revenue_capture']:.2f}%"
    )

    print(
        f"Recovered revenue     : "
        f"₹{overall['recovered_revenue']:,.2f}"
    )

    print()
    print(
        "Detailed results saved to:"
    )
    print(
        OUTPUT_CSV_PATH
    )

    print()
    print(
        "Segment metrics saved to:"
    )
    print(
        OUTPUT_JSON_PATH
    )

    print()
    print(
        "Segment evaluation complete."
    )

    return report


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        run_segment_evaluation()

    except KeyboardInterrupt:

        print()
        print(
            "Segment evaluation interrupted."
        )
        sys.exit(130)

    except Exception as exc:

        print()
        print(
            "=" * 80
        )
        print(
            "SEGMENT EVALUATION FAILED"
        )
        print(
            "=" * 80
        )
        print(
            f"Error type : "
            f"{type(exc).__name__}"
        )
        print(
            f"Error      : "
            f"{exc}"
        )

        raise