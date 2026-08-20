from pathlib import Path
import random
from datetime import datetime, timedelta

import pandas as pd
from faker import Faker


# =========================================================
# Configuration
# =========================================================

NUM_CUSTOMERS = 10_000
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
Faker.seed(RANDOM_SEED)

fake = Faker()


# =========================================================
# Customer Profiles
# =========================================================

CUSTOMER_PROFILES = {
    "loyal": {
        "weight": 0.20,
        "success_rate": (0.90, 0.99),
        "recovery_rate": (0.75, 0.95),
        "notification_response": (0.70, 0.95),
    },
    "upi_preferred": {
        "weight": 0.15,
        "success_rate": (0.80, 0.95),
        "recovery_rate": (0.65, 0.90),
        "notification_response": (0.50, 0.85),
    },
    "card_preferred": {
        "weight": 0.15,
        "success_rate": (0.80, 0.95),
        "recovery_rate": (0.60, 0.85),
        "notification_response": (0.50, 0.80),
    },
    "evening_payer": {
        "weight": 0.10,
        "success_rate": (0.80, 0.94),
        "recovery_rate": (0.70, 0.90),
        "notification_response": (0.55, 0.85),
    },
    "price_sensitive": {
        "weight": 0.10,
        "success_rate": (0.65, 0.85),
        "recovery_rate": (0.45, 0.70),
        "notification_response": (0.40, 0.70),
    },
    "low_engagement": {
        "weight": 0.10,
        "success_rate": (0.55, 0.75),
        "recovery_rate": (0.25, 0.50),
        "notification_response": (0.15, 0.40),
    },
    "high_value": {
        "weight": 0.10,
        "success_rate": (0.85, 0.97),
        "recovery_rate": (0.65, 0.90),
        "notification_response": (0.60, 0.90),
    },
    "recovery_resistant": {
        "weight": 0.10,
        "success_rate": (0.40, 0.65),
        "recovery_rate": (0.10, 0.35),
        "notification_response": (0.10, 0.30),
    },
}


PAYMENT_METHODS = [
    "upi",
    "card",
    "netbanking",
    "wallet",
]


# =========================================================
# Helper Functions
# =========================================================

def choose_profile() -> str:
    """
    Select a customer profile using weighted probabilities.
    """

    profiles = list(CUSTOMER_PROFILES.keys())
    weights = [
        CUSTOMER_PROFILES[profile]["weight"]
        for profile in profiles
    ]

    return random.choices(
        profiles,
        weights=weights,
        k=1,
    )[0]


def generate_customer(customer_number: int) -> dict:
    """
    Generate one synthetic customer.
    """

    profile_name = choose_profile()
    profile = CUSTOMER_PROFILES[profile_name]

    # Random account creation date between
    # 30 and 1500 days ago.
    created_at = datetime.now() - timedelta(
        days=random.randint(30, 1500)
    )

    account_age_days = (
        datetime.now() - created_at
    ).days

    # High-value customers have larger
    # average transaction amounts.
    if profile_name == "high_value":
        avg_transaction_value = random.randint(
            10_000,
            50_000,
        )
    else:
        avg_transaction_value = random.randint(
            500,
            10_000,
        )

    # Payment method preference.
    if profile_name == "upi_preferred":
        preferred_payment_method = "upi"

    elif profile_name == "card_preferred":
        preferred_payment_method = "card"

    else:
        preferred_payment_method = random.choice(
            PAYMENT_METHODS
        )

    # Payment time preference.
    if profile_name == "evening_payer":
        preferred_payment_hour = random.randint(
            18,
            21,
        )
    else:
        preferred_payment_hour = random.randint(
            9,
            21,
        )

    return {
        "customer_id": f"CUST_{customer_number:06d}",

        "customer_name": fake.name(),

        "customer_profile": profile_name,

        "account_age_days": account_age_days,

        "preferred_payment_method": (
            preferred_payment_method
        ),

        "preferred_payment_hour": (
            preferred_payment_hour
        ),

        "avg_transaction_value": (
            avg_transaction_value
        ),

        "payment_success_rate": round(
            random.uniform(
                *profile["success_rate"]
            ),
            4,
        ),

        "historical_recovery_rate": round(
            random.uniform(
                *profile["recovery_rate"]
            ),
            4,
        ),

        "notification_response_rate": round(
            random.uniform(
                *profile["notification_response"]
            ),
            4,
        ),

        "consent_status": (
            random.random() < 0.95
        ),

        "created_at": created_at.isoformat(),
    }


# =========================================================
# Customer Dataset Generator
# =========================================================

def generate_customers() -> pd.DataFrame:
    """
    Generate the complete synthetic customer dataset.
    """

    customers = []

    for customer_number in range(
        1,
        NUM_CUSTOMERS + 1,
    ):
        customer = generate_customer(
            customer_number
        )

        customers.append(customer)

    return pd.DataFrame(customers)


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    print("Generating synthetic customers...")

    # Generate dataset.
    df = generate_customers()

    # -----------------------------------------------------
    # Resolve project root reliably.
    #
    # data_generator.py
    #      ↓
    # simulator
    #      ↓
    # app
    #      ↓
    # backend
    #      ↓
    # revenue-recovery-agent  ← project root
    # -----------------------------------------------------

    PROJECT_ROOT = (
        Path(__file__)
        .resolve()
        .parents[3]
    )

    # Data directory.
    DATA_DIR = PROJECT_ROOT / "data"

    # Create data directory if it doesn't exist.
    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Output file.
    output_path = (
        DATA_DIR / "customers.csv"
    )

    # Save dataset.
    df.to_csv(
        output_path,
        index=False,
    )

    # -----------------------------------------------------
    # Output information
    # -----------------------------------------------------

    print()
    print(
        f"Generated {len(df):,} customers."
    )

    print(
        f"Saved to: {output_path}"
    )

    print()
    print("Customer profile distribution:")

    print(
        df["customer_profile"]
        .value_counts()
    )

    print()
    print("Sample customers:")

    print(
        df.head(5).to_string(
            index=False
        )
    )

    print()
    print("Customer generation complete.")