from pathlib import Path
import json

import pandas as pd

import sys

CURRENT_FILE = Path(__file__).resolve()

APP_DIR = CURRENT_FILE.parents[1]

SIMULATOR_DIR = APP_DIR / "simulator"
DECISION_DIR = APP_DIR / "decision"

sys.path.insert(
    0,
    str(SIMULATOR_DIR),
)

sys.path.insert(
    0,
    str(DECISION_DIR),
)

from outcome_model import (
    calculate_hidden_outcomes,
)

from policy_engine import (
    RevenueRecoveryPolicy,
)


# =========================================================
# Configuration
# =========================================================

ACTIONS = [
    "retry_now",
    "retry_later",
    "create_payment_link",
    "send_payment_link",
    "send_reminder",
]


# =========================================================
# Utility
# =========================================================

def money(value: float) -> str:
    """Format INR values."""

    return f"₹{value:,.2f}"


# =========================================================
# Model Loader
# =========================================================

def load_policy_engine(
    project_root: Path,
):
    """
    Load the trained recovery model through the policy
    engine.
    """

    model_path = (
        project_root
        / "models"
        / "recovery_probability_model.pkl"
    )

    return RevenueRecoveryPolicy(
        model_path=model_path
    )


# =========================================================
# Hidden World Lookup
# =========================================================

def build_lookups(
    customers_df: pd.DataFrame,
    payments_df: pd.DataFrame,
):
    """
    Build customer/payment dictionaries.
    """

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

    return (
        customers_lookup,
        payments_lookup,
    )


# =========================================================
# Oracle Evaluation
# =========================================================

def calculate_oracle_decision(
    customer: dict,
    payment: dict,
):
    """
    Calculate the hidden-world best action.

    This information is ONLY used for evaluation.
    """

    outcomes = calculate_hidden_outcomes(
        customer=customer,
        payment=payment,
    )

    best_action = max(
        outcomes,
        key=outcomes.get,
    )

    best_probability = outcomes[
        best_action
    ]

    return (
        best_action,
        best_probability,
        outcomes,
    )


# =========================================================
# Baseline Policies
# =========================================================

def baseline_action(
    baseline_name: str,
) -> str:
    """
    Return the action used by a baseline policy.
    """

    if baseline_name in ACTIONS:

        return baseline_name

    raise ValueError(
        f"Unknown baseline: "
        f"{baseline_name}"
    )


# =========================================================
# Evaluate One Event
# =========================================================

def evaluate_event(
    engine,
    event: dict,
    customer: dict,
    payment: dict,
):
    """
    Evaluate one recovery event.

    Compare:

        AI policy
        Hidden oracle
        Static baselines
    """

    # -----------------------------------------------------
    # AI decision
    # -----------------------------------------------------

    ai_decision = engine.decide(
        customer=customer,
        payment=payment,
        recovery_event=event,
    )

    ai_action = ai_decision[
        "recommended_action"
    ]

    # -----------------------------------------------------
    # Hidden oracle
    # -----------------------------------------------------

    (
        oracle_action,
        oracle_probability,
        hidden_outcomes,
    ) = calculate_oracle_decision(
        customer=customer,
        payment=payment,
    )

    amount = float(
        payment["amount"]
    )

    # -----------------------------------------------------
    # AI expected revenue
    # -----------------------------------------------------

    ai_expected_revenue = float(
        ai_decision[
            "expected_recovery"
        ]
    )

    # -----------------------------------------------------
    # Oracle expected revenue
    # -----------------------------------------------------

    oracle_expected_revenue = (
        oracle_probability
        * amount
    )

    # -----------------------------------------------------
    # Baselines
    # -----------------------------------------------------

    baseline_results = {}

    for baseline_name in ACTIONS:

        action = baseline_action(
            baseline_name
        )

        probability = float(
            hidden_outcomes[
                action
            ]
        )

        expected_revenue = (
            probability
            * amount
        )

        baseline_results[
            baseline_name
        ] = {
            "action": action,
            "probability": probability,
            "expected_revenue": (
                expected_revenue
            ),
        }

    # -----------------------------------------------------
    # Action agreement
    # -----------------------------------------------------

    action_match = (
        ai_action
        == oracle_action
    )

    # -----------------------------------------------------
    # Regret
    # -----------------------------------------------------

    regret = max(
        0.0,
        oracle_expected_revenue
        - ai_expected_revenue,
    )

    return {
        "recovery_event_id": event[
            "recovery_event_id"
        ],

        "payment_id": payment[
            "payment_id"
        ],

        "customer_id": customer[
            "customer_id"
        ],

        "amount": amount,

        "failure_code": payment[
            "failure_code"
        ],

        "failure_category": payment[
            "failure_category"
        ],

        "customer_profile": customer[
            "customer_profile"
        ],

        "ai_action": ai_action,

        "ai_probability": float(
            ai_decision[
                "predicted_probability"
            ]
        ),

        "ai_expected_revenue": (
            ai_expected_revenue
        ),

        "oracle_action": oracle_action,

        "oracle_probability": float(
            oracle_probability
        ),

        "oracle_expected_revenue": (
            oracle_expected_revenue
        ),

        "action_match": action_match,

        "regret": float(
            regret
        ),

        "baseline_results": (
            baseline_results
        ),
    }


# =========================================================
# Aggregate Metrics
# =========================================================

def calculate_metrics(
    results_df: pd.DataFrame,
):
    """
    Calculate overall policy performance.
    """

    total_events = len(
        results_df
    )

    total_revenue_at_risk = (
        results_df[
            "amount"
        ].sum()
    )

    ai_expected_revenue = (
        results_df[
            "ai_expected_revenue"
        ].sum()
    )

    oracle_expected_revenue = (
        results_df[
            "oracle_expected_revenue"
        ].sum()
    )

    # -----------------------------------------------------
    # Baseline metrics
    # -----------------------------------------------------

    baseline_revenue = {}

    baseline_probability = {}

    for baseline_name in ACTIONS:

        revenue_column = (
            f"baseline_{baseline_name}"
        )

        probability_column = (
            f"baseline_{baseline_name}"
            "_probability"
        )

        baseline_revenue[
            baseline_name
        ] = float(
            results_df[
                revenue_column
            ].sum()
        )

        baseline_probability[
            baseline_name
        ] = float(
            results_df[
                probability_column
            ].mean()
        )

    # -----------------------------------------------------
    # Action accuracy
    # -----------------------------------------------------

    action_match_rate = (
        results_df[
            "action_match"
        ].mean()
    )

    # -----------------------------------------------------
    # Regret
    # -----------------------------------------------------

    total_regret = (
        results_df[
            "regret"
        ].sum()
    )

    average_regret = (
        results_df[
            "regret"
        ].mean()
    )

    # -----------------------------------------------------
    # Revenue capture
    # -----------------------------------------------------

    ai_revenue_capture = (
        ai_expected_revenue
        / oracle_expected_revenue
        if oracle_expected_revenue > 0
        else 0.0
    )

    ai_risk_capture = (
        ai_expected_revenue
        / total_revenue_at_risk
        if total_revenue_at_risk > 0
        else 0.0
    )

    oracle_risk_capture = (
        oracle_expected_revenue
        / total_revenue_at_risk
        if total_revenue_at_risk > 0
        else 0.0
    )

    # -----------------------------------------------------
    # Baseline improvements
    # -----------------------------------------------------

    baseline_improvements = {}

    for baseline_name, revenue in (
        baseline_revenue.items()
    ):

        improvement = (
            ai_expected_revenue
            - revenue
        )

        improvement_percentage = (
            improvement / revenue
            if revenue > 0
            else 0.0
        )

        baseline_improvements[
            baseline_name
        ] = {
            "revenue": float(
                revenue
            ),

            "absolute_improvement": float(
                improvement
            ),

            "percentage_improvement": float(
                improvement_percentage
            ),
        }

    return {
        "total_events": int(
            total_events
        ),

        "total_revenue_at_risk": float(
            total_revenue_at_risk
        ),

        "ai_expected_revenue": float(
            ai_expected_revenue
        ),

        "oracle_expected_revenue": float(
            oracle_expected_revenue
        ),

        "ai_revenue_capture_vs_oracle": float(
            ai_revenue_capture
        ),

        "ai_revenue_capture_vs_risk": float(
            ai_risk_capture
        ),

        "oracle_revenue_capture_vs_risk": float(
            oracle_risk_capture
        ),

        "action_match_rate": float(
            action_match_rate
        ),

        "total_regret": float(
            total_regret
        ),

        "average_regret": float(
            average_regret
        ),

        "baseline_revenue": baseline_revenue,

        "baseline_probability": (
            baseline_probability
        ),

        "baseline_improvements": (
            baseline_improvements
        ),
    }


# =========================================================
# Action Distribution
# =========================================================

def calculate_action_distribution(
    results_df: pd.DataFrame,
):
    """
    Calculate AI action distribution.
    """

    counts = (
        results_df[
            "ai_action"
        ]
        .value_counts()
    )

    percentages = (
        results_df[
            "ai_action"
        ]
        .value_counts(
            normalize=True
        )
        * 100
    )

    return pd.DataFrame(
        {
            "count": counts,
            "percentage": percentages,
        }
    )


# =========================================================
# Category Analysis
# =========================================================

def calculate_category_analysis(
    results_df: pd.DataFrame,
):
    """
    Analyze performance by failure category.
    """

    analysis = (
        results_df
        .groupby(
            "failure_category"
        )
        .agg(
            events=(
                "recovery_event_id",
                "count",
            ),

            revenue_at_risk=(
                "amount",
                "sum",
            ),

            ai_expected_revenue=(
                "ai_expected_revenue",
                "sum",
            ),

            oracle_expected_revenue=(
                "oracle_expected_revenue",
                "sum",
            ),

            action_match_rate=(
                "action_match",
                "mean",
            ),

            average_regret=(
                "regret",
                "mean",
            ),
        )
    )

    analysis[
        "ai_vs_oracle_capture"
    ] = (
        analysis[
            "ai_expected_revenue"
        ]
        / analysis[
            "oracle_expected_revenue"
        ]
    )

    return analysis


# =========================================================
# Print Summary
# =========================================================

def print_summary(
    metrics: dict,
    action_distribution: pd.DataFrame,
    category_analysis: pd.DataFrame,
):
    """
    Print human-readable evaluation report.
    """

    print()
    print(
        "=" * 80
    )

    print(
        "REVENUE RECOVERY POLICY EVALUATION"
    )

    print(
        "=" * 80
    )

    # -----------------------------------------------------
    # Overall
    # -----------------------------------------------------

    print()
    print(
        "OVERALL"
    )

    print(
        "-" * 80
    )

    print(
        f"Recovery events: "
        f"{metrics['total_events']:,}"
    )

    print(
        f"Revenue at risk: "
        f"{money(metrics['total_revenue_at_risk'])}"
    )

    print(
        f"AI expected recovery: "
        f"{money(metrics['ai_expected_revenue'])}"
    )

    print(
        f"Oracle expected recovery: "
        f"{money(metrics['oracle_expected_revenue'])}"
    )

    print(
        f"AI capture vs oracle: "
        f"{metrics['ai_revenue_capture_vs_oracle']:.2%}"
    )

    print(
        f"AI capture of revenue at risk: "
        f"{metrics['ai_revenue_capture_vs_risk']:.2%}"
    )

    print(
        f"Oracle capture of revenue at risk: "
        f"{metrics['oracle_revenue_capture_vs_risk']:.2%}"
    )

    print(
        f"Oracle action agreement: "
        f"{metrics['action_match_rate']:.2%}"
    )

    print(
        f"Total regret: "
        f"{money(metrics['total_regret'])}"
    )

    print(
        f"Average regret/event: "
        f"{money(metrics['average_regret'])}"
    )

    # -----------------------------------------------------
    # Action distribution
    # -----------------------------------------------------

    print()
    print(
        "AI ACTION DISTRIBUTION"
    )

    print(
        "-" * 80
    )

    print(
        action_distribution.round(2)
    )

    # -----------------------------------------------------
    # Baselines
    # -----------------------------------------------------

    print()
    print(
        "BASELINE COMPARISON"
    )

    print(
        "-" * 80
    )

    for (
        baseline_name,
        data,
    ) in metrics[
        "baseline_improvements"
    ].items():

        print(
            f"{baseline_name:<24}"
            f"Revenue: "
            f"{money(data['revenue'])}"
        )

        print(
            f"{'':24}"
            f"AI improvement: "
            f"{money(data['absolute_improvement'])}"
        )

        print(
            f"{'':24}"
            f"Improvement %: "
            f"{data['percentage_improvement']:.2%}"
        )

    # -----------------------------------------------------
    # Failure category
    # -----------------------------------------------------

    print()
    print(
        "FAILURE CATEGORY ANALYSIS"
    )

    print(
        "-" * 80
    )

    display_df = (
        category_analysis.copy()
    )

    display_df[
        "revenue_at_risk"
    ] = display_df[
        "revenue_at_risk"
    ].apply(
        money
    )

    display_df[
        "ai_expected_revenue"
    ] = display_df[
        "ai_expected_revenue"
    ].apply(
        money
    )

    display_df[
        "oracle_expected_revenue"
    ] = display_df[
        "oracle_expected_revenue"
    ].apply(
        money
    )

    display_df[
        "ai_vs_oracle_capture"
    ] = (
        display_df[
            "ai_vs_oracle_capture"
        ]
        .map(
            lambda x: f"{x:.2%}"
        )
    )

    display_df[
        "action_match_rate"
    ] = (
        display_df[
            "action_match_rate"
        ]
        .map(
            lambda x: f"{x:.2%}"
        )
    )

    display_df[
        "average_regret"
    ] = display_df[
        "average_regret"
    ].apply(
        money
    )

    print(
        display_df.to_string()
    )

    print()
    print(
        "=" * 80
    )


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    print(
        "Loading evaluation datasets..."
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

    MODEL_PATH = (
        PROJECT_ROOT
        / "models"
        / "recovery_probability_model.pkl"
    )

    CUSTOMERS_PATH = (
        DATA_DIR / "customers.csv"
    )

    PAYMENTS_PATH = (
        DATA_DIR / "payments.csv"
    )

    RECOVERY_EVENTS_PATH = (
        DATA_DIR / "recovery_events.csv"
    )

    RESULTS_PATH = (
        DATA_DIR
        / "policy_evaluation_results.csv"
    )

    METRICS_PATH = (
        DATA_DIR
        / "policy_evaluation_metrics.json"
    )

    # -----------------------------------------------------
    # Validate files
    # -----------------------------------------------------

    required_files = [
        MODEL_PATH,
        CUSTOMERS_PATH,
        PAYMENTS_PATH,
        RECOVERY_EVENTS_PATH,
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required file not found:\n"
                f"{file_path}"
            )

    # -----------------------------------------------------
    # Load datasets
    # -----------------------------------------------------

    customers_df = pd.read_csv(
        CUSTOMERS_PATH
    )

    payments_df = pd.read_csv(
        PAYMENTS_PATH
    )

    recovery_events_df = pd.read_csv(
        RECOVERY_EVENTS_PATH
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
    # Build lookups
    # -----------------------------------------------------

    (
        customers_lookup,
        payments_lookup,
    ) = build_lookups(
        customers_df,
        payments_df,
    )

    # -----------------------------------------------------
    # Load policy engine
    # -----------------------------------------------------

    print()
    print(
        "Loading policy engine..."
    )

    engine = load_policy_engine(
        PROJECT_ROOT
    )

    print(
        "Policy engine loaded."
    )

    # -----------------------------------------------------
    # Evaluate
    # -----------------------------------------------------

    print()
    print(
        "Evaluating recovery events..."
    )

    results = []

    total_events = len(
        recovery_events_df
    )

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

        # Restore IDs.
        customer[
            "customer_id"
        ] = customer_id

        payment[
            "payment_id"
        ] = payment_id

        payment[
            "customer_id"
        ] = customer_id

        result = evaluate_event(
            engine=engine,
            event=event,
            customer=customer,
            payment=payment,
        )

        results.append(
            result
        )

        if (
            index % 500 == 0
            or index == total_events
        ):

            print(
                f"Evaluated "
                f"{index:,}/{total_events:,} "
                f"events..."
            )

    # -----------------------------------------------------
    # Convert results
    # -----------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    # -----------------------------------------------------
    # Expand baseline metrics
    # -----------------------------------------------------

    for baseline_name in ACTIONS:

        results_df[
            f"baseline_{baseline_name}"
        ] = results_df[
            "baseline_results"
        ].apply(
            lambda x: x[
                baseline_name
            ]["expected_revenue"]
        )

        results_df[
            f"baseline_{baseline_name}"
            "_probability"
        ] = results_df[
            "baseline_results"
        ].apply(
            lambda x: x[
                baseline_name
            ]["probability"]
        )

    # -----------------------------------------------------
    # Calculate metrics
    # -----------------------------------------------------

    metrics = calculate_metrics(
        results_df
    )

    action_distribution = (
        calculate_action_distribution(
            results_df
        )
    )

    category_analysis = (
        calculate_category_analysis(
            results_df
        )
    )

    # -----------------------------------------------------
    # Print
    # -----------------------------------------------------

    print_summary(
        metrics=metrics,
        action_distribution=(
            action_distribution
        ),
        category_analysis=(
            category_analysis
        ),
    )

    # -----------------------------------------------------
    # Save detailed results
    # -----------------------------------------------------

    results_to_save = (
        results_df.drop(
            columns=[
                "baseline_results"
            ],
            errors="ignore",
        )
    )

    results_to_save.to_csv(
        RESULTS_PATH,
        index=False,
    )

    # -----------------------------------------------------
    # Save metrics
    # -----------------------------------------------------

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
        "Detailed results saved to:"
    )

    print(
        RESULTS_PATH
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
        "Policy evaluation complete."
    )