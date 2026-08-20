from pathlib import Path
import hashlib

import pandas as pd


# =========================================================
# Configuration
# =========================================================

RANDOM_SEED = 42

ACTIONS = [
    "retry_now",
    "retry_later",
    "create_payment_link",
    "send_payment_link",
    "send_reminder",
]


# =========================================================
# Utility Functions
# =========================================================

def clamp(
    value: float,
    minimum: float = 0.03,
    maximum: float = 0.92,
) -> float:
    """
    Keep probability inside a realistic range.

    We intentionally avoid 0% / 100% probabilities.
    The hidden world should contain uncertainty.
    """

    return max(
        minimum,
        min(maximum, value),
    )


def stable_random(
    identifier: str,
    low: float = 0.0,
    high: float = 1.0,
) -> float:
    """
    Generate a deterministic pseudo-random value.

    The same identifier always produces the same value.
    This makes our simulator reproducible.
    """

    digest = hashlib.sha256(
        identifier.encode("utf-8")
    ).hexdigest()

    integer_value = int(
        digest[:16],
        16,
    )

    normalized = (
        integer_value
        / float(16**16 - 1)
    )

    return low + (
        normalized * (high - low)
    )


# =========================================================
# Customer Behavior
# =========================================================

def get_customer_behavior_score(
    customer: dict,
) -> float:
    """
    Calculate a hidden general customer recovery score.

    This is simulator state.

    The AI agent does NOT receive this as a single value.
    """

    historical_recovery = float(
        customer[
            "historical_recovery_rate"
        ]
    )

    notification_response = float(
        customer[
            "notification_response_rate"
        ]
    )

    payment_success = float(
        customer[
            "payment_success_rate"
        ]
    )

    return (
        historical_recovery * 0.45
        + notification_response * 0.25
        + payment_success * 0.30
    )


# =========================================================
# Hidden Ground-Truth Probability
# =========================================================

def get_action_probability(
    customer: dict,
    payment: dict,
    action: str,
) -> float:
    """
    Calculate the hidden probability that a recovery
    action successfully recovers the payment.

    IMPORTANT:
    This is the simulator's ground truth.

    The future AI agent must NEVER receive this value
    directly.
    """

    profile = customer[
        "customer_profile"
    ]

    failure_category = payment[
        "failure_category"
    ]

    failure_code = payment[
        "failure_code"
    ]

    payment_method = payment[
        "payment_method"
    ]

    is_recurring = bool(
        payment["is_recurring"]
    )

    payment_hour = pd.to_datetime(
        payment["created_at"]
    ).hour

    preferred_hour = int(
        customer[
            "preferred_payment_hour"
        ]
    )

    customer_score = (
        get_customer_behavior_score(
            customer
        )
    )

    # -----------------------------------------------------
    # Moderate baseline.
    # -----------------------------------------------------

    probability = (
        0.20
        + customer_score * 0.35
    )

    # =====================================================
    # FAILURE-SPECIFIC EFFECT
    # =====================================================

    # -----------------------------------------------------
    # Temporary failures
    # -----------------------------------------------------

    if failure_category == "temporary":

        if action == "retry_now":
            probability += 0.12

        elif action == "retry_later":
            probability += 0.20

        elif action == "create_payment_link":
            probability += 0.02

        elif action == "send_payment_link":
            probability += 0.01

        elif action == "send_reminder":
            probability -= 0.04

        # Network/bank issues generally benefit from
        # waiting before retrying.
        if failure_code in {
            "BANK_TIMEOUT",
            "NETWORK_ERROR",
            "GATEWAY_TIMEOUT",
            "UPI_TIMEOUT",
            "WALLET_TIMEOUT",
        }:

            if action == "retry_later":
                probability += 0.08

            elif action == "retry_now":
                probability -= 0.05

    # -----------------------------------------------------
    # Payment-method failures
    # -----------------------------------------------------

    elif failure_category == "payment_method":

        if action == "retry_now":
            probability -= 0.18

        elif action == "retry_later":
            probability -= 0.10

        elif action == "create_payment_link":
            probability += 0.18

        elif action == "send_payment_link":
            probability += 0.16

        elif action == "send_reminder":
            probability += 0.02

        # Card-specific problems are generally better
        # handled by offering another payment route.
        if failure_code in {
            "CARD_EXPIRED",
            "CARD_BLOCKED",
        }:

            if action in {
                "create_payment_link",
                "send_payment_link",
            }:
                probability += 0.08

            elif action in {
                "retry_now",
                "retry_later",
            }:
                probability -= 0.05

        # UPI failures can benefit from a later retry
        # or an alternative payment flow.
        if failure_code in {
            "UPI_DECLINED",
            "UPI_TIMEOUT",
        }:

            if action == "retry_later":
                probability += 0.06

            elif action in {
                "create_payment_link",
                "send_payment_link",
            }:
                probability += 0.05

    # -----------------------------------------------------
    # Customer-action failures
    # -----------------------------------------------------

    elif failure_category == "customer_action":

        if action == "retry_now":
            probability -= 0.10

        elif action == "retry_later":
            probability += 0.04

        elif action == "create_payment_link":
            probability += 0.13

        elif action == "send_payment_link":
            probability += 0.17

        elif action == "send_reminder":
            probability += 0.08

        # Customer responsiveness influences recovery.
        if failure_code in {
            "OTP_FAILED",
            "AUTHENTICATION_REQUIRED",
        }:

            response_rate = float(
                customer[
                    "notification_response_rate"
                ]
            )

            probability += (
                response_rate - 0.50
            ) * 0.15

    # -----------------------------------------------------
    # Permanent failures
    # -----------------------------------------------------

    elif failure_category == "permanent":

        # Permanent failures should be difficult to recover.
        probability -= 0.35

    # =====================================================
    # CUSTOMER PROFILE EFFECTS
    # =====================================================

    if profile == "loyal":

        probability += 0.07

    elif profile == "evening_payer":

        distance = abs(
            payment_hour
            - preferred_hour
        )

        if action == "retry_later":

            if distance <= 3:
                probability += 0.12
            else:
                probability -= 0.04

        elif action == "retry_now":

            if distance > 3:
                probability -= 0.05

    elif profile == "low_engagement":

        if action == "send_reminder":
            probability -= 0.12

        elif action in {
            "send_payment_link",
            "create_payment_link",
        }:
            probability -= 0.06

    elif profile == "recovery_resistant":

        probability -= 0.16

    elif profile == "high_value":

        # High-value should affect the economic value
        # of the opportunity, NOT payment willingness.
        probability += 0.00

    elif profile == "price_sensitive":

        if action in {
            "send_payment_link",
            "create_payment_link",
        }:
            probability += 0.03

    elif profile == "upi_preferred":

        if (
            payment_method == "upi"
            and action == "retry_later"
        ):
            probability += 0.05

    elif profile == "card_preferred":

        if (
            payment_method == "card"
            and action == "retry_later"
        ):
            probability += 0.04

    # =====================================================
    # Payment Method Preference
    # =====================================================

    preferred_method = customer[
        "preferred_payment_method"
    ]

    if payment_method == preferred_method:

        probability += 0.03

    else:

        probability -= 0.02

    # =====================================================
    # Recurring Payment Effect
    # =====================================================

    if is_recurring:

        probability += 0.03

    # =====================================================
    # Amount Effect
    # =====================================================

    amount = float(
        payment["amount"]
    )

    # Large transactions don't automatically become
    # easier to recover.
    if amount > 25_000:

        probability -= 0.03

    elif amount < 500:

        probability -= 0.02

    # =====================================================
    # Deterministic Customer/Event Variation
    # =====================================================

    # IMPORTANT FIX:
    #
    # customer dictionaries come from:
    #
    # customers_df.set_index("customer_id")
    #
    # therefore customer["customer_id"] does not exist.
    #
    # The payment dictionary DOES contain customer_id.
    #
    variation_key = (
        f"{payment['customer_id']}:"
        f"{payment['payment_id']}:"
        f"{action}"
    )

    variation = stable_random(
        variation_key,
        low=-0.035,
        high=0.035,
    )

    probability += variation

    # =====================================================
    # Final Probability
    # =====================================================

    return round(
        clamp(probability),
        4,
    )


# =========================================================
# Calculate All Hidden Outcomes
# =========================================================

def calculate_hidden_outcomes(
    customer: dict,
    payment: dict,
) -> dict:
    """
    Calculate hidden recovery probability for every
    possible action.
    """

    return {
        action: get_action_probability(
            customer=customer,
            payment=payment,
            action=action,
        )
        for action in ACTIONS
    }


# =========================================================
# Simulate One Action
# =========================================================

def simulate_action(
    customer: dict,
    payment: dict,
    action: str,
) -> dict:
    """
    Simulate execution of one recovery action.

    Returns:
        action
        success_probability
        success
        recovered_amount
    """

    probability = (
        get_action_probability(
            customer=customer,
            payment=payment,
            action=action,
        )
    )

    event_id = (
        f"{payment['payment_id']}:"
        f"{action}:"
        f"{RANDOM_SEED}"
    )

    random_value = stable_random(
        event_id
    )

    success = (
        random_value < probability
    )

    amount = float(
        payment["amount"]
    )

    recovered_amount = (
        amount
        if success
        else 0.0
    )

    return {
        "action": action,
        "success_probability": probability,
        "success": success,
        "recovered_amount": recovered_amount,
    }


# =========================================================
# Sanity Test
# =========================================================

def run_sanity_test(
    customers_df: pd.DataFrame,
    payments_df: pd.DataFrame,
    recovery_events_df: pd.DataFrame,
) -> None:
    """
    Evaluate whether the hidden simulator produces
    sensible and non-trivial action rankings.
    """

    # -----------------------------------------------------
    # Build lookups while RETAINING IDs inside dictionaries.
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

    ranking_rows = []

    # -----------------------------------------------------
    # Evaluate every recovery event.
    # -----------------------------------------------------

    for _, event in recovery_events_df.iterrows():

        customer_id = event["customer_id"]
        payment_id = event["payment_id"]

        customer = customers_lookup[customer_id].copy()
        payment = payments_lookup[payment_id].copy()

        # The IDs are removed by set_index(), so restore them.
        customer["customer_id"] = customer_id
        payment["payment_id"] = payment_id
        payment["customer_id"] = customer_id

        outcomes = calculate_hidden_outcomes(
            customer=customer,
            payment=payment,
        )

        best_action = max(
            outcomes,
            key=outcomes.get,
        )

        best_probability = outcomes[best_action]

        probability_values = list(
            outcomes.values()
        )

        probability_spread = (
            max(probability_values)
            - min(probability_values)
        )

        ranking_rows.append(
            {
                "recovery_event_id": event[
                    "recovery_event_id"
                ],

                "failure_category": payment[
                    "failure_category"
                ],

                "failure_code": payment[
                    "failure_code"
                ],

                "profile": customer[
                    "customer_profile"
                ],

                "best_action": best_action,

                "best_probability": best_probability,

                "probability_spread": probability_spread,
            }
        )

    ranking_df = pd.DataFrame(
        ranking_rows
    )

    # =====================================================
    # Best Action By Failure Category
    # =====================================================

    print()
    print(
        "Best action by failure category:"
    )

    category_action = pd.crosstab(
        ranking_df["failure_category"],
        ranking_df["best_action"],
    )

    print(category_action)

    # =====================================================
    # Best Action By Failure Code
    # =====================================================

    print()
    print(
        "Best action by failure code:"
    )

    code_action = pd.crosstab(
        ranking_df["failure_code"],
        ranking_df["best_action"],
    )

    print(code_action)

    # =====================================================
    # Best Action By Customer Profile
    # =====================================================

    print()
    print(
        "Best action by customer profile:"
    )

    profile_action = pd.crosstab(
        ranking_df["profile"],
        ranking_df["best_action"],
    )

    print(profile_action)

    # =====================================================
    # Probability Statistics
    # =====================================================

    print()
    print(
        "Best-action probability statistics:"
    )

    print(
        ranking_df[
            "best_probability"
        ].describe()
    )

    print()
    print(
        "Probability spread statistics:"
    )

    print(
        ranking_df[
            "probability_spread"
        ].describe()
    )

    # =====================================================
    # Overall Best Action Distribution
    # =====================================================

    print()
    print(
        "Overall best-action distribution:"
    )

    action_distribution = (
        ranking_df["best_action"]
        .value_counts()
    )

    print(action_distribution)

    print()

    action_percentages = (
        ranking_df["best_action"]
        .value_counts(normalize=True)
        * 100
    )

    print(
        action_percentages.round(2)
    )

    # =====================================================
    # Example Events
    # =====================================================

    print()
    print(
        "Example hidden decisions:"
    )

    print(
        "-" * 80
    )

    for _, event in (
        recovery_events_df.head(10).iterrows()
    ):

        customer_id = event["customer_id"]
        payment_id = event["payment_id"]

        customer = customers_lookup[
            customer_id
        ].copy()

        payment = payments_lookup[
            payment_id
        ].copy()

        # Restore IDs.
        customer["customer_id"] = customer_id
        payment["payment_id"] = payment_id
        payment["customer_id"] = customer_id

        outcomes = calculate_hidden_outcomes(
            customer=customer,
            payment=payment,
        )

        best_action = max(
            outcomes,
            key=outcomes.get,
        )

        print()
        print(
            f"{event['recovery_event_id']} | "
            f"{payment['failure_code']} | "
            f"{customer['customer_profile']}"
        )

        print(
            f"Amount: "
            f"₹{float(payment['amount']):,.2f}"
        )

        for action, probability in outcomes.items():

            marker = (
                " <-- BEST"
                if action == best_action
                else ""
            )

            print(
                f"  {action:<22}"
                f"{probability:.2%}"
                f"{marker}"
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

    # -----------------------------------------------------
    # Validate files.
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
        f"{len(recovery_events_df):,} "
        f"recovery events."
    )

    # -----------------------------------------------------
    # Run hidden-world sanity test.
    # -----------------------------------------------------

    print()
    print(
        "=" * 80
    )

    print(
        "HIDDEN WORLD SANITY TEST"
    )

    print(
        "=" * 80
    )

    run_sanity_test(
        customers_df=customers_df,
        payments_df=payments_df,
        recovery_events_df=recovery_events_df,
    )

    print()
    print(
        "Outcome model ready."
    )