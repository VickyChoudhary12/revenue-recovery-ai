from pathlib import Path
import csv
import json
import sys
import time
from datetime import datetime, timezone

import pandas as pd


# =========================================================
# PROJECT PATHS
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

# D:\revenue-recovery-agent
PROJECT_ROOT = CURRENT_FILE.parents[3]

# D:\revenue-recovery-agent\backend\app
APP_DIR = PROJECT_ROOT / "backend" / "app"

AGENT_DIR = APP_DIR / "agent"


# =========================================================
# IMPORT PATH
# =========================================================

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(AGENT_DIR),
    )


# =========================================================
# IMPORT AGENT
# =========================================================

from revenue_recovery_agent import (
    RevenueRecoveryAgent,
)


# =========================================================
# DATA PATHS
# =========================================================

DATA_DIR = PROJECT_ROOT / "data"

CUSTOMERS_PATH = (
    DATA_DIR / "customers.csv"
)

PAYMENTS_PATH = (
    DATA_DIR / "payments.csv"
)

RECOVERY_EVENTS_PATH = (
    DATA_DIR / "recovery_events.csv"
)

BATCH_FEEDBACK_PATH = (
    DATA_DIR / "batch_recovery_feedback.jsonl"
)

BATCH_RESULTS_PATH = (
    DATA_DIR / "agent_batch_results.csv"
)

BATCH_METRICS_PATH = (
    DATA_DIR / "agent_batch_metrics.json"
)

BATCH_TRACE_PATH = (
    DATA_DIR / "agent_execution_traces.jsonl"
)


# =========================================================
# CONFIGURATION
# =========================================================

RANDOM_SEED = 2026

PROGRESS_INTERVAL = 100

# If True, the batch stops on the first error.
# This is intentionally True while we validate the
# integration.
STOP_ON_ERROR = True


# =========================================================
# UTILITY
# =========================================================

def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def clean_value(value):

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    # Convert numpy scalar types into native Python types.
    if hasattr(value, "item"):

        try:
            return value.item()
        except Exception:
            pass

    return value


def clean_record(record):

    return {
        key: clean_value(value)
        for key, value in record.items()
    }


def json_safe(value):

    if isinstance(
        value,
        dict,
    ):

        return {
            str(key): json_safe(val)
            for key, val in value.items()
        }

    if isinstance(
        value,
        (list, tuple),
    ):

        return [
            json_safe(item)
            for item in value
        ]

    if hasattr(
        value,
        "item",
    ):

        try:
            return value.item()
        except Exception:
            pass

    if isinstance(
        value,
        Path,
    ):

        return str(value)

    return value


# =========================================================
# RESET OUTPUT FILES
# =========================================================

def reset_batch_files():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_files = [
        BATCH_FEEDBACK_PATH,
        BATCH_RESULTS_PATH,
        BATCH_METRICS_PATH,
        BATCH_TRACE_PATH,
    ]

    for path in output_files:

        if path.exists():

            path.unlink()


# =========================================================
# LOAD DATASETS
# =========================================================

def load_datasets():

    print(
        "Loading datasets..."
    )

    if not CUSTOMERS_PATH.exists():

        raise FileNotFoundError(
            f"Customers dataset not found:\n"
            f"{CUSTOMERS_PATH}"
        )

    if not PAYMENTS_PATH.exists():

        raise FileNotFoundError(
            f"Payments dataset not found:\n"
            f"{PAYMENTS_PATH}"
        )

    if not RECOVERY_EVENTS_PATH.exists():

        raise FileNotFoundError(
            f"Recovery events dataset not found:\n"
            f"{RECOVERY_EVENTS_PATH}"
        )

    customers = pd.read_csv(
        CUSTOMERS_PATH
    )

    payments = pd.read_csv(
        PAYMENTS_PATH
    )

    recovery_events = pd.read_csv(
        RECOVERY_EVENTS_PATH
    )

    print(
        f"Loaded {len(customers):,} customers."
    )

    print(
        f"Loaded {len(payments):,} payments."
    )

    print(
        f"Loaded {len(recovery_events):,} "
        "recovery events."
    )

    return (
        customers,
        payments,
        recovery_events,
    )


# =========================================================
# VALIDATE DATASETS
# =========================================================

def validate_datasets(
    customers,
    payments,
    recovery_events,
):

    required_customer_fields = [
        "customer_id",
        "customer_profile",
    ]

    required_payment_fields = [
        "payment_id",
        "customer_id",
        "amount",
        "currency",
        "payment_method",
        "payment_type",
        "created_at",
        "failure_code",
        "failure_category",
        "attempt_number",
        "is_recurring",
    ]

    required_recovery_fields = [
        "recovery_event_id",
        "payment_id",
        "customer_id",
        "amount_at_risk",
        "failure_code",
        "failure_category",
        "payment_method",
        "is_recurring",
        "detected_at",
        "recovery_window_hours",
        "recovery_deadline",
        "recovery_score",
        "priority",
        "initial_action",
        "attempt_number",
        "status",
    ]

    for field in required_customer_fields:

        if field not in customers.columns:

            raise ValueError(
                "customers.csv is missing "
                f"required field: {field}"
            )

    for field in required_payment_fields:

        if field not in payments.columns:

            raise ValueError(
                "payments.csv is missing "
                f"required field: {field}"
            )

    for field in required_recovery_fields:

        if field not in recovery_events.columns:

            raise ValueError(
                "recovery_events.csv is missing "
                f"required field: {field}"
            )

    print(
        "Dataset schema validation: PASS"
    )


# =========================================================
# CREATE FAST LOOKUPS
# =========================================================

def create_indexes(
    customers,
    payments,
):

    customer_index = {}

    for record in customers.to_dict(
        orient="records"
    ):

        record = clean_record(
            record
        )

        customer_id = str(
            record["customer_id"]
        )

        customer_index[
            customer_id
        ] = record

    payment_index = {}

    for record in payments.to_dict(
        orient="records"
    ):

        record = clean_record(
            record
        )

        payment_id = str(
            record["payment_id"]
        )

        payment_index[
            payment_id
        ] = record

    print(
        f"Customer index: "
        f"{len(customer_index):,}"
    )

    print(
        f"Payment index: "
        f"{len(payment_index):,}"
    )

    return (
        customer_index,
        payment_index,
    )


# =========================================================
# APPEND JSONL
# =========================================================

def append_jsonl(
    path,
    record,
):

    safe_record = json_safe(
        record
    )

    with open(
        path,
        "a",
        encoding="utf-8",
    ) as file:

        file.write(
            json.dumps(
                safe_record,
                ensure_ascii=False,
            )
            + "\n"
        )


# =========================================================
# RESULT WRITER
# =========================================================

class ResultWriter:

    def __init__(
        self,
        path,
    ):

        self.path = path

        self.fieldnames = None

    def write(
        self,
        record,
    ):

        record = json_safe(
            record
        )

        if self.fieldnames is None:

            self.fieldnames = list(
                record.keys()
            )

            with open(
                self.path,
                "w",
                newline="",
                encoding="utf-8",
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=self.fieldnames,
                    extrasaction="ignore",
                )

                writer.writeheader()

        else:

            # Add newly encountered columns.
            new_fields = [
                key
                for key in record.keys()
                if key not in self.fieldnames
            ]

            if new_fields:

                self.fieldnames.extend(
                    new_fields
                )

                existing_rows = []

                if self.path.exists():

                    with open(
                        self.path,
                        "r",
                        newline="",
                        encoding="utf-8",
                    ) as file:

                        existing_rows = list(
                            csv.DictReader(file)
                        )

                with open(
                    self.path,
                    "w",
                    newline="",
                    encoding="utf-8",
                ) as file:

                    writer = csv.DictWriter(
                        file,
                        fieldnames=self.fieldnames,
                        extrasaction="ignore",
                    )

                    writer.writeheader()

                    for row in existing_rows:

                        writer.writerow(row)

        with open(
            self.path,
            "a",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=self.fieldnames,
                extrasaction="ignore",
            )

            writer.writerow(record)


# =========================================================
# EXTRACT RESULT
# =========================================================

def extract_result(
    trace,
    recovery_event,
):

    stages = trace.get(
        "stages",
        {}
    )

    decision = stages.get(
        "decide",
        {}
    )

    execution = stages.get(
        "act",
        {}
    )

    feedback = stages.get(
        "verify",
        {}
    )

    amount_at_risk = float(
        recovery_event.get(
            "amount_at_risk",
            0,
        )
        or 0
    )

    recovered_amount = float(
        trace.get(
            "recovered_amount",
            feedback.get(
                "recovered_amount",
                0,
            )
            or 0,
        )
        or 0
    )

    return {
        "agent_run_id": trace.get(
            "agent_run_id"
        ),

        "recovery_event_id": recovery_event.get(
            "recovery_event_id"
        ),

        "payment_id": recovery_event.get(
            "payment_id"
        ),

        "customer_id": recovery_event.get(
            "customer_id"
        ),

        "amount_at_risk": amount_at_risk,

        "failure_code": recovery_event.get(
            "failure_code"
        ),

        "failure_category": recovery_event.get(
            "failure_category"
        ),

        "priority": recovery_event.get(
            "priority"
        ),

        "ai_action": trace.get(
            "selected_action",
            decision.get(
                "recommended_action"
            ),
        ),

        "predicted_probability": decision.get(
            "predicted_probability"
        ),

        "expected_recovery": decision.get(
            "expected_recovery"
        ),

        "decision_score": decision.get(
            "decision_score"
        ),

        "execution_status": execution.get(
            "status"
        ),

        "action_id": execution.get(
            "action_id"
        ),

        "outcome": feedback.get(
            "outcome"
        ),

        "recovered_amount": recovered_amount,

        "feedback_id": feedback.get(
            "feedback_id"
        ),

        "recovery_success": (
            feedback.get(
                "outcome"
            )
            == "recovered"
        ),

        "status": "completed",
    }


# =========================================================
# RUN BATCH
# =========================================================

def run_batch():

    print()
    print(
        "=" * 80
    )

    print(
        "REVENUE RECOVERY AGENT - BATCH RUN"
    )

    print(
        "=" * 80
    )

    # -----------------------------------------------------
    # Reset output files.
    # -----------------------------------------------------

    reset_batch_files()

    # -----------------------------------------------------
    # Load datasets.
    # -----------------------------------------------------

    (
        customers,
        payments,
        recovery_events,
    ) = load_datasets()

    print()

    validate_datasets(
        customers,
        payments,
        recovery_events,
    )

    # -----------------------------------------------------
    # Create indexes.
    # -----------------------------------------------------

    print()

    (
        customer_index,
        payment_index,
    ) = create_indexes(
        customers,
        payments,
    )

    # -----------------------------------------------------
    # Initialize agent.
    # -----------------------------------------------------

    print()
    print(
        "Initializing agent..."
    )

    agent = RevenueRecoveryAgent(
        seed=RANDOM_SEED,
        feedback_path=(
            BATCH_FEEDBACK_PATH
        ),
    )

    print(
        "Agent ready."
    )

    # -----------------------------------------------------
    # Result writer.
    # -----------------------------------------------------

    result_writer = ResultWriter(
        BATCH_RESULTS_PATH
    )

    # -----------------------------------------------------
    # Counters.
    # -----------------------------------------------------

    total_events = len(
        recovery_events
    )

    processed_events = 0

    completed_events = 0

    failed_events = 0

    skipped_events = 0

    recovered_events = 0

    total_recovered_revenue = 0.0

    total_revenue_at_risk = 0.0

    started_at = time.perf_counter()

    # -----------------------------------------------------
    # Batch start.
    # -----------------------------------------------------

    print()
    print(
        f"Processing {total_events:,} "
        "recovery events..."
    )

    print()

    # =====================================================
    # PROCESS EVENTS
    # =====================================================

    for position, row in enumerate(
        recovery_events.to_dict(
            orient="records"
        ),
        start=1,
    ):

        recovery_event = clean_record(
            row
        )

        recovery_event_id = str(
            recovery_event[
                "recovery_event_id"
            ]
        )

        customer_id = str(
            recovery_event[
                "customer_id"
            ]
        )

        payment_id = str(
            recovery_event[
                "payment_id"
            ]
        )

        # -------------------------------------------------
        # Lookup customer.
        # -------------------------------------------------

        if customer_id not in customer_index:

            skipped_events += 1

            result_writer.write(
                {
                    "recovery_event_id":
                        recovery_event_id,

                    "payment_id":
                        payment_id,

                    "customer_id":
                        customer_id,

                    "status":
                        "skipped",

                    "error":
                        "Customer not found",
                }
            )

            processed_events += 1

            continue

        # -------------------------------------------------
        # Lookup payment.
        # -------------------------------------------------

        if payment_id not in payment_index:

            skipped_events += 1

            result_writer.write(
                {
                    "recovery_event_id":
                        recovery_event_id,

                    "payment_id":
                        payment_id,

                    "customer_id":
                        customer_id,

                    "status":
                        "skipped",

                    "error":
                        "Payment not found",
                }
            )

            processed_events += 1

            continue

        # -------------------------------------------------
        # Load associated records.
        # -------------------------------------------------

        customer = dict(
            customer_index[
                customer_id
            ]
        )

        payment = dict(
            payment_index[
                payment_id
            ]
        )

        # -------------------------------------------------
        # Run agent.
        # -------------------------------------------------

        try:

            trace = agent.run(
                recovery_event=(
                    recovery_event
                ),

                customer=customer,

                payment=payment,

                verbose=False,
            )

            result = extract_result(
                trace,
                recovery_event,
            )

            result_writer.write(
                result
            )

            append_jsonl(
                BATCH_TRACE_PATH,
                trace,
            )

            completed_events += 1

            amount_at_risk = float(
                recovery_event.get(
                    "amount_at_risk",
                    0,
                )
                or 0
            )

            recovered_amount = float(
                result.get(
                    "recovered_amount",
                    0,
                )
                or 0
            )

            total_revenue_at_risk += (
                amount_at_risk
            )

            total_recovered_revenue += (
                recovered_amount
            )

            if result.get(
                "recovery_success"
            ):

                recovered_events += 1

        except Exception as exc:

            failed_events += 1

            error_record = {
                "recovery_event_id":
                    recovery_event_id,

                "payment_id":
                    payment_id,

                "customer_id":
                    customer_id,

                "status":
                    "failed",

                "error_type":
                    type(exc).__name__,

                "error":
                    str(exc),
            }

            result_writer.write(
                error_record
            )

            # -------------------------------------------------
            # IMPORTANT:
            #
            # Stop immediately during integration testing.
            # This prevents 6,898 meaningless failures.
            # -------------------------------------------------

            print()
            print(
                "=" * 80
            )

            print(
                "BATCH EXECUTION FAILED"
            )

            print(
                "=" * 80
            )

            print(
                f"Event position : "
                f"{position}/{total_events}"
            )

            print(
                f"Recovery event : "
                f"{recovery_event_id}"
            )

            print(
                f"Payment        : "
                f"{payment_id}"
            )

            print(
                f"Customer       : "
                f"{customer_id}"
            )

            print(
                f"Error type     : "
                f"{type(exc).__name__}"
            )

            print(
                f"Error          : "
                f"{exc}"
            )

            print(
                "=" * 80
            )

            print()

            if STOP_ON_ERROR:

                print(
                    "Stopping batch because "
                    "STOP_ON_ERROR=True."
                )

                print(
                    "Fix the first error before "
                    "running the complete batch."
                )

                raise

        # -------------------------------------------------
        # Progress.
        # -------------------------------------------------

        processed_events += 1

        if (
            position % PROGRESS_INTERVAL == 0
            or position == total_events
        ):

            elapsed = (
                time.perf_counter()
                - started_at
            )

            events_per_second = (
                position / elapsed
                if elapsed > 0
                else 0
            )

            print(
                f"Processed "
                f"{position:,}/{total_events:,}"
                f" | Completed: "
                f"{completed_events:,}"
                f" | Failed: "
                f"{failed_events:,}"
                f" | Skipped: "
                f"{skipped_events:,}"
                f" | Speed: "
                f"{events_per_second:,.2f} "
                f"events/sec"
            )

    # =====================================================
    # FINAL METRICS
    # =====================================================

    elapsed = (
        time.perf_counter()
        - started_at
    )

    recovery_rate = (
        recovered_events
        / completed_events
        if completed_events > 0
        else 0.0
    )

    revenue_capture = (
        total_recovered_revenue
        / total_revenue_at_risk
        if total_revenue_at_risk > 0
        else 0.0
    )

    # -----------------------------------------------------
    # Read results for distributions.
    # -----------------------------------------------------

    if BATCH_RESULTS_PATH.exists():

        results_df = pd.read_csv(
            BATCH_RESULTS_PATH
        )

    else:

        results_df = pd.DataFrame()

    action_distribution = {}

    outcome_distribution = {}

    if not results_df.empty:

        completed_df = results_df[
            results_df["status"]
            == "completed"
        ]

        if (
            not completed_df.empty
            and "ai_action"
            in completed_df.columns
        ):

            action_distribution = {
                str(key): int(value)
                for key, value
                in completed_df[
                    "ai_action"
                ]
                .value_counts()
                .items()
            }

        if (
            not completed_df.empty
            and "outcome"
            in completed_df.columns
        ):

            outcome_distribution = {
                str(key): int(value)
                for key, value
                in completed_df[
                    "outcome"
                ]
                .value_counts()
                .items()
            }

    # =====================================================
    # LEARNING
    # =====================================================

    print()
    print(
        "Running final learning analysis..."
    )

    learning_result = agent.learn()

    # =====================================================
    # METRICS OBJECT
    # =====================================================

    metrics = {
        "experiment":
            "revenue_recovery_agent_batch",

        "generated_at":
            utc_now(),

        "random_seed":
            RANDOM_SEED,

        "datasets": {
            "customers":
                int(len(customers)),

            "payments":
                int(len(payments)),

            "recovery_events":
                int(len(recovery_events)),
        },

        "execution": {
            "total_events":
                int(total_events),

            "processed_events":
                int(processed_events),

            "completed_events":
                int(completed_events),

            "failed_events":
                int(failed_events),

            "skipped_events":
                int(skipped_events),

            "runtime_seconds":
                float(elapsed),

            "events_per_second":
                float(
                    total_events / elapsed
                    if elapsed > 0
                    else 0
                ),
        },

        "recovery": {
            "recovered_events":
                int(recovered_events),

            "recovery_rate":
                float(recovery_rate),

            "revenue_at_risk":
                float(
                    total_revenue_at_risk
                ),

            "recovered_revenue":
                float(
                    total_recovered_revenue
                ),

            "revenue_capture":
                float(revenue_capture),
        },

        "action_distribution":
            action_distribution,

        "outcome_distribution":
            outcome_distribution,

        "learning":
            json_safe(
                learning_result
            ),
    }

    # =====================================================
    # SAVE METRICS
    # =====================================================

    with open(
        BATCH_METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # =====================================================
    # FINAL OUTPUT
    # =====================================================

    print()
    print(
        "=" * 80
    )

    print(
        "BATCH EVALUATION COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        f"Recovery events: "
        f"{total_events:,}"
    )

    print(
        f"Processed: "
        f"{processed_events:,}"
    )

    print(
        f"Completed: "
        f"{completed_events:,}"
    )

    print(
        f"Failed: "
        f"{failed_events:,}"
    )

    print(
        f"Skipped: "
        f"{skipped_events:,}"
    )

    print()

    print(
        f"Recovered events: "
        f"{recovered_events:,}"
    )

    print(
        f"Recovery rate: "
        f"{recovery_rate:.2%}"
    )

    print(
        f"Revenue at risk: "
        f"₹{total_revenue_at_risk:,.2f}"
    )

    print(
        f"Recovered revenue: "
        f"₹{total_recovered_revenue:,.2f}"
    )

    print(
        f"Revenue capture: "
        f"{revenue_capture:.2%}"
    )

    print()

    print(
        "Action distribution:"
    )

    for action, count in sorted(
        action_distribution.items()
    ):

        percentage = (
            count
            / completed_events
            * 100
            if completed_events
            else 0
        )

        print(
            f"  {action:<24}"
            f"{count:>6} "
            f"({percentage:>6.2f}%)"
        )

    print()

    print(
        "Outcome distribution:"
    )

    for outcome, count in sorted(
        outcome_distribution.items()
    ):

        print(
            f"  {outcome:<24}"
            f"{count:>6}"
        )

    print()

    print(
        "Results saved to:"
    )

    print(
        BATCH_RESULTS_PATH
    )

    print()

    print(
        "Metrics saved to:"
    )

    print(
        BATCH_METRICS_PATH
    )

    print()

    print(
        "Execution traces saved to:"
    )

    print(
        BATCH_TRACE_PATH
    )

    print()

    print(
        "Batch run complete."
    )

    return metrics


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    run_batch()