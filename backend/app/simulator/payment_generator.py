from pathlib import Path
import random
from datetime import datetime, timedelta

import pandas as pd


# =========================================================
# Configuration
# =========================================================

RANDOM_SEED = 42
NUM_HISTORICAL_PAYMENTS = 50_000

random.seed(RANDOM_SEED)


# =========================================================
# Payment Configuration
# =========================================================

PAYMENT_METHODS = [
    "upi",
    "card",
    "netbanking",
    "wallet",
]

PAYMENT_TYPES = [
    "one_time",
    "subscription",
]


# ---------------------------------------------------------
# Failure codes by context
# ---------------------------------------------------------

GENERAL_TEMPORARY_FAILURES = [
    "BANK_TIMEOUT",
    "NETWORK_ERROR",
    "GATEWAY_TIMEOUT",
]

CARD_FAILURES = [
    "CARD_EXPIRED",
    "CARD_BLOCKED",
]

UPI_FAILURES = [
    "UPI_TIMEOUT",
    "UPI_DECLINED",
]

NETBANKING_FAILURES = [
    "BANK_TIMEOUT",
    "NETBANKING_DECLINED",
]

WALLET_FAILURES = [
    "WALLET_DECLINED",
    "WALLET_TIMEOUT",
]

CUSTOMER_ACTION_FAILURES = [
    "AUTHENTICATION_REQUIRED",
    "OTP_FAILED",
]

MANDATE_FAILURES = [
    "MANDATE_EXPIRED",
    "MANDATE_REJECTED",
]

PERMANENT_FAILURES = [
    "ACCOUNT_CLOSED",
    "PAYMENT_METHOD_DISABLED",
    "CUSTOMER_BLOCKED",
]


# =========================================================
# Helper Functions
# =========================================================

def choose_payment_method(customer: dict) -> str:
    """
    Choose payment method based on customer behavior.
    """

    profile = customer["customer_profile"]
    preferred = customer["preferred_payment_method"]

    # Strong preference for UPI/card customers.
    if profile in {
        "upi_preferred",
        "card_preferred",
    }:
        if random.random() < 0.85:
            return preferred

    # General preference.
    if random.random() < 0.65:
        return preferred

    return random.choice(PAYMENT_METHODS)


def choose_payment_type() -> str:
    """
    Generate one-time vs subscription payments.
    """

    return random.choices(
        PAYMENT_TYPES,
        weights=[0.40, 0.60],
        k=1,
    )[0]


def generate_amount(customer: dict) -> float:
    """
    Generate a transaction amount around the customer's
    average transaction value.
    """

    average = float(
        customer["avg_transaction_value"]
    )

    variation = random.uniform(
        0.70,
        1.30,
    )

    amount = average * variation

    # Round to nearest ₹10.
    amount = round(amount / 10) * 10

    return max(100, amount)


def generate_payment_time(
    customer: dict,
    base_date: datetime,
) -> datetime:
    """
    Generate payment timestamp while respecting the
    customer's preferred payment hour.
    """

    preferred_hour = int(
        customer["preferred_payment_hour"]
    )

    # Evening/behavioral preference.
    if random.random() < 0.70:

        hour = max(
            0,
            min(
                23,
                preferred_hour
                + random.randint(-2, 2),
            ),
        )

    else:

        hour = random.randint(
            0,
            23,
        )

    minute = random.randint(
        0,
        59,
    )

    second = random.randint(
        0,
        59,
    )

    return base_date.replace(
        hour=hour,
        minute=minute,
        second=second,
        microsecond=0,
    )


# =========================================================
# Failure Generation
# =========================================================

def choose_failure_category(
    customer: dict,
    payment_method: str,
    is_recurring: bool,
) -> str:
    """
    Select a logically appropriate failure category.
    """

    profile = customer["customer_profile"]

    # Recovery-resistant customers have a higher chance
    # of difficult/permanent failures.
    if profile == "recovery_resistant":

        categories = [
            "temporary",
            "payment_method",
            "customer_action",
            "permanent",
        ]

        weights = [
            0.25,
            0.25,
            0.20,
            0.30,
        ]

    elif payment_method == "card":

        categories = [
            "temporary",
            "payment_method",
            "customer_action",
            "permanent",
        ]

        weights = [
            0.35,
            0.35,
            0.20,
            0.10,
        ]

    elif is_recurring:

        categories = [
            "temporary",
            "payment_method",
            "customer_action",
            "permanent",
        ]

        weights = [
            0.40,
            0.20,
            0.30,
            0.10,
        ]

    else:

        categories = [
            "temporary",
            "payment_method",
            "customer_action",
            "permanent",
        ]

        weights = [
            0.45,
            0.15,
            0.30,
            0.10,
        ]

    return random.choices(
        categories,
        weights=weights,
        k=1,
    )[0]


def choose_failure_code(
    category: str,
    payment_method: str,
    is_recurring: bool,
) -> str:
    """
    Choose a failure code that is consistent with
    payment method and payment type.
    """

    # -----------------------------------------------------
    # Permanent failures
    # -----------------------------------------------------

    if category == "permanent":

        return random.choice(
            PERMANENT_FAILURES
        )

    # -----------------------------------------------------
    # Customer-action failures
    # -----------------------------------------------------

    if category == "customer_action":

        # Recurring payments can require mandate actions.
        if is_recurring and random.random() < 0.45:

            return random.choice(
                MANDATE_FAILURES
            )

        return random.choice(
            CUSTOMER_ACTION_FAILURES
        )

    # -----------------------------------------------------
    # Payment-method failures
    # -----------------------------------------------------

    if category == "payment_method":

        if payment_method == "card":

            return random.choice(
                CARD_FAILURES
            )

        if payment_method == "upi":

            return random.choice(
                UPI_FAILURES
            )

        if payment_method == "netbanking":

            return random.choice(
                NETBANKING_FAILURES
            )

        if payment_method == "wallet":

            return random.choice(
                WALLET_FAILURES
            )

    # -----------------------------------------------------
    # Temporary failures
    # -----------------------------------------------------

    if category == "temporary":

        # Method-specific temporary failures.
        if payment_method == "upi":
            choices = (
                GENERAL_TEMPORARY_FAILURES
                + ["UPI_TIMEOUT"]
            )

        elif payment_method == "netbanking":
            choices = (
                GENERAL_TEMPORARY_FAILURES
                + ["BANK_TIMEOUT"]
            )

        elif payment_method == "wallet":
            choices = (
                GENERAL_TEMPORARY_FAILURES
                + ["WALLET_TIMEOUT"]
            )

        else:
            choices = GENERAL_TEMPORARY_FAILURES

        return random.choice(
            choices
        )

    # Fallback.
    return random.choice(
        GENERAL_TEMPORARY_FAILURES
    )


def generate_failure(
    customer: dict,
    payment_method: str,
    is_recurring: bool,
):
    """
    Generate a logically consistent failure category
    and failure code.
    """

    category = choose_failure_category(
        customer=customer,
        payment_method=payment_method,
        is_recurring=is_recurring,
    )

    code = choose_failure_code(
        category=category,
        payment_method=payment_method,
        is_recurring=is_recurring,
    )

    return category, code


# =========================================================
# Payment Generation
# =========================================================

def generate_payment(
    customer: dict,
    payment_number: int,
) -> dict:
    """
    Generate one historical payment.
    """

    customer_id = customer[
        "customer_id"
    ]

    payment_method = (
        choose_payment_method(customer)
    )

    payment_type = (
        choose_payment_type()
    )

    is_recurring = (
        payment_type == "subscription"
    )

    amount = generate_amount(
        customer
    )

    # -----------------------------------------------------
    # Historical timestamp
    # -----------------------------------------------------

    days_ago = random.randint(
        1,
        730,
    )

    base_date = (
        datetime.now()
        - timedelta(days=days_ago)
    )

    created_at = generate_payment_time(
        customer=customer,
        base_date=base_date,
    )

    # -----------------------------------------------------
    # Success / failure probability
    # -----------------------------------------------------

    success_rate = float(
        customer["payment_success_rate"]
    )

    # Preferred payment methods perform slightly better.
    if (
        payment_method
        == customer[
            "preferred_payment_method"
        ]
    ):

        effective_success_rate = min(
            0.995,
            success_rate + 0.03,
        )

    else:

        effective_success_rate = max(
            0.20,
            success_rate - 0.05,
        )

    is_success = (
        random.random()
        < effective_success_rate
    )

    # -----------------------------------------------------
    # Build result
    # -----------------------------------------------------

    if is_success:

        status = "success"

        failure_category = None
        failure_code = None

    else:

        status = "failed"

        (
            failure_category,
            failure_code,
        ) = generate_failure(
            customer=customer,
            payment_method=payment_method,
            is_recurring=is_recurring,
        )

    return {
        "payment_id": (
            f"PAY_{payment_number:07d}"
        ),

        "customer_id": customer_id,

        "amount": amount,

        "currency": "INR",

        "payment_method": payment_method,

        "payment_type": payment_type,

        "created_at": created_at.isoformat(),

        "status": status,

        "failure_code": failure_code,

        "failure_category": failure_category,

        "attempt_number": 1,

        "is_recurring": is_recurring,
    }


# =========================================================
# Payment Dataset Generator
# =========================================================

def generate_payments(
    customers_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate historical payments for the customer base.
    """

    customers = (
        customers_df
        .to_dict(orient="records")
    )

    payments = []

    for payment_number in range(
        1,
        NUM_HISTORICAL_PAYMENTS + 1,
    ):

        customer = random.choice(
            customers
        )

        payment = generate_payment(
            customer=customer,
            payment_number=payment_number,
        )

        payments.append(payment)

    return pd.DataFrame(
        payments
    )


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    print(
        "Loading customer dataset..."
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

    # -----------------------------------------------------
    # Validate customer dataset.
    # -----------------------------------------------------

    if not customers_path.exists():

        raise FileNotFoundError(
            f"Customer dataset not found:\n"
            f"{customers_path}\n\n"
            f"Run data_generator.py first."
        )

    # -----------------------------------------------------
    # Load customers.
    # -----------------------------------------------------

    customers_df = pd.read_csv(
        customers_path
    )

    print(
        f"Loaded {len(customers_df):,} customers."
    )

    print()
    print(
        "Generating historical payments..."
    )

    # -----------------------------------------------------
    # Generate payments.
    # -----------------------------------------------------

    payments_df = generate_payments(
        customers_df
    )

    # -----------------------------------------------------
    # Save.
    # -----------------------------------------------------

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    payments_df.to_csv(
        payments_path,
        index=False,
    )

    # -----------------------------------------------------
    # Summary.
    # -----------------------------------------------------

    print()

    print(
        f"Generated "
        f"{len(payments_df):,} payments."
    )

    print(
        f"Saved to: {payments_path}"
    )

    print()

    print(
        "Payment status distribution:"
    )

    print(
        payments_df[
            "status"
        ].value_counts()
    )

    print()

    print(
        "Payment type distribution:"
    )

    print(
        payments_df[
            "payment_type"
        ].value_counts()
    )

    print()

    print(
        "Payment method distribution:"
    )

    print(
        payments_df[
            "payment_method"
        ].value_counts()
    )

    print()

    print(
        "Failure category distribution:"
    )

    print(
        payments_df[
            payments_df["status"]
            == "failed"
        ]["failure_category"]
        .value_counts()
    )

    print()

    print(
        "Failure code distribution:"
    )

    print(
        payments_df[
            payments_df["status"]
            == "failed"
        ]["failure_code"]
        .value_counts()
        .head(20)
    )

    print()

    print(
        "Payment generation complete."
    )