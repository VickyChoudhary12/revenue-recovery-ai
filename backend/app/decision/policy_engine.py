from pathlib import Path
import pickle
from typing import Dict, Any

import pandas as pd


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


# Maximum number of automatic retry attempts.
MAX_RETRY_ATTEMPTS = 2


# Minimum customer consent required for automated
# customer-facing recovery actions.
REQUIRES_CONSENT = {
    "create_payment_link",
    "send_payment_link",
    "send_reminder",
}


# Actions that represent an actual retry.
RETRY_ACTIONS = {
    "retry_now",
    "retry_later",
}


# Approximate action friction/cost.

# These are not payment processing fees.
# They represent relative operational/customer friction
# used by the policy engine.
ACTION_FRICTION = {
    "retry_now": 0.08,
    "retry_later": 0.04,
    "create_payment_link": 0.06,
    "send_payment_link": 0.08,
    "send_reminder": 0.03,
}


# =========================================================
# Policy Engine
# =========================================================

class RevenueRecoveryPolicy:
    """
    Converts ML recovery probabilities into an economic
    recovery decision.

    The ML model predicts:

        P(recovery | customer, payment, action)

    The policy engine converts that prediction into:

        expected_recovery_value

    and selects the safest/highest-value action.
    """

    def __init__(
        self,
        model_path: str | Path,
    ):
        self.model_path = Path(
            model_path
        )

        self.preprocessor = None
        self.model = None

        self.numeric_features = []
        self.categorical_features = []

        self.load_model()

    # =====================================================
    # Model Loading
    # =====================================================

    def load_model(self):
        """
        Load the trained recovery prediction artifact.
        """

        if not self.model_path.exists():

            raise FileNotFoundError(
                f"Recovery model not found:\n"
                f"{self.model_path}\n\n"
                f"Run recovery_predictor.py first."
            )

        with open(
            self.model_path,
            "rb",
        ) as file:

            artifact = pickle.load(
                file
            )

        self.preprocessor = artifact[
            "preprocessor"
        ]

        self.model = artifact[
            "model"
        ]

        self.numeric_features = (
            artifact[
                "numeric_features"
            ]
        )

        self.categorical_features = (
            artifact[
                "categorical_features"
            ]
        )

    # =====================================================
    # Feature Construction
    # =====================================================

    def build_feature_row(
        self,
        customer: Dict[str, Any],
        payment: Dict[str, Any],
        recovery_event: Dict[str, Any],
        action: str,
    ) -> pd.DataFrame:
        """
        Build exactly the feature structure expected by
        the trained ML model.
        """

        row = {
            # -------------------------------------------------
            # Numeric features
            # -------------------------------------------------

            "amount": float(
                payment["amount"]
            ),

            "is_recurring": int(
                bool(
                    payment["is_recurring"]
                )
            ),

            "account_age_days": int(
                customer[
                    "account_age_days"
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

            "notification_response_rate": float(
                customer[
                    "notification_response_rate"
                ]
            ),

            "recovery_score": float(
                recovery_event[
                    "recovery_score"
                ]
            ),

            "recovery_window_hours": int(
                recovery_event[
                    "recovery_window_hours"
                ]
            ),

            "attempt_number": int(
                payment[
                    "attempt_number"
                ]
            ),

            # -------------------------------------------------
            # Categorical features
            # -------------------------------------------------

            "payment_method": payment[
                "payment_method"
            ],

            "payment_type": payment[
                "payment_type"
            ],

            "failure_code": payment[
                "failure_code"
            ],

            "failure_category": payment[
                "failure_category"
            ],

            "customer_profile": customer[
                "customer_profile"
            ],

            "preferred_payment_method": customer[
                "preferred_payment_method"
            ],

            "priority": recovery_event[
                "priority"
            ],

            "action": action,
        }

        return pd.DataFrame(
            [row]
        )

    # =====================================================
    # Eligibility
    # =====================================================

    def is_action_eligible(
        self,
        customer: Dict[str, Any],
        payment: Dict[str, Any],
        recovery_event: Dict[str, Any],
        action: str,
    ) -> tuple[bool, str]:
        """
        Determine whether an action is allowed.

        This is policy logic, not ML.
        """

        # -------------------------------------------------
        # Permanent failures
        # -------------------------------------------------

        if (
            payment["failure_category"]
            == "permanent"
        ):

            return (
                False,
                "Permanent payment failure.",
            )

        # -------------------------------------------------
        # Consent
        # -------------------------------------------------

        consent_status = bool(
            customer[
                "consent_status"
            ]
        )

        if (
            action in REQUIRES_CONSENT
            and not consent_status
        ):

            return (
                False,
                "Customer consent is required.",
            )

        # -------------------------------------------------
        # Retry limits
        # -------------------------------------------------

        attempt_number = int(
            payment[
                "attempt_number"
            ]
        )

        if (
            action in RETRY_ACTIONS
            and attempt_number >= MAX_RETRY_ATTEMPTS
        ):

            return (
                False,
                "Maximum retry attempts reached.",
            )

        # -------------------------------------------------
        # Recovery window
        # -------------------------------------------------

        detected_at = pd.to_datetime(
            recovery_event[
                "detected_at"
            ]
        )

        deadline = pd.to_datetime(
            recovery_event[
                "recovery_deadline"
            ]
        )

        if deadline <= detected_at:

            return (
                False,
                "Recovery window has expired.",
            )

        # -------------------------------------------------
        # Action-specific rules
        # -------------------------------------------------

        failure_category = payment[
            "failure_category"
        ]

        failure_code = payment[
            "failure_code"
        ]

        if action == "retry_now":

            # Retrying permanent or customer-action
            # failures is generally not useful.
            if failure_category == "customer_action":

                return (
                    False,
                    "Customer action is required before retry.",
                )

        if action == "retry_later":

            if failure_category == "customer_action":

                return (
                    False,
                    "Customer action is required first.",
                )

        # -------------------------------------------------
        # All checks passed.
        # -------------------------------------------------

        return (
            True,
            "Action eligible.",
        )

    # =====================================================
    # Prediction
    # =====================================================

    def predict_probability(
        self,
        customer: Dict[str, Any],
        payment: Dict[str, Any],
        recovery_event: Dict[str, Any],
        action: str,
    ) -> float:
        """
        Predict recovery probability for one action.
        """

        feature_row = (
            self.build_feature_row(
                customer=customer,
                payment=payment,
                recovery_event=recovery_event,
                action=action,
            )
        )

        transformed = (
            self.preprocessor.transform(
                feature_row
            )
        )

        probability = (
            self.model.predict_proba(
                transformed
            )[0][1]
        )

        return float(
            probability
        )

    # =====================================================
    # Evaluate All Actions
    # =====================================================

    def evaluate_actions(
        self,
        customer: Dict[str, Any],
        payment: Dict[str, Any],
        recovery_event: Dict[str, Any],
    ) -> list[Dict[str, Any]]:
        """
        Generate ML predictions and expected revenue
        for every possible action.
        """

        evaluations = []

        amount = float(
            payment["amount"]
        )

        for action in ACTIONS:

            eligible, reason = (
                self.is_action_eligible(
                    customer=customer,
                    payment=payment,
                    recovery_event=recovery_event,
                    action=action,
                )
            )

            if not eligible:

                evaluations.append(
                    {
                        "action": action,
                        "eligible": False,
                        "reason": reason,
                        "predicted_probability": 0.0,
                        "expected_recovery": 0.0,
                        "friction": ACTION_FRICTION[
                            action
                        ],
                    }
                )

                continue

            probability = (
                self.predict_probability(
                    customer=customer,
                    payment=payment,
                    recovery_event=recovery_event,
                    action=action,
                )
            )

            expected_recovery = (
                probability * amount
            )

            friction = ACTION_FRICTION[
                action
            ]

            # Small penalty for action friction.
            decision_score = (
                expected_recovery
                * (1.0 - friction)
            )

            evaluations.append(
                {
                    "action": action,
                    "eligible": True,
                    "reason": reason,
                    "predicted_probability": (
                        probability
                    ),
                    "expected_recovery": (
                        expected_recovery
                    ),
                    "friction": friction,
                    "decision_score": (
                        decision_score
                    ),
                }
            )

        return evaluations

    # =====================================================
    # Decision
    # =====================================================

    def decide(
        self,
        customer: Dict[str, Any],
        payment: Dict[str, Any],
        recovery_event: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Select the best recovery action.

        Decision hierarchy:

            1. Check policy eligibility.
            2. Predict recovery probability.
            3. Calculate expected revenue.
            4. Apply action friction.
            5. Select highest-value action.
        """

        evaluations = (
            self.evaluate_actions(
                customer=customer,
                payment=payment,
                recovery_event=recovery_event,
            )
        )

        eligible_actions = [
            evaluation
            for evaluation in evaluations
            if evaluation["eligible"]
        ]

        # -------------------------------------------------
        # No eligible actions.
        # -------------------------------------------------

        if not eligible_actions:

            return {
                "recommended_action": (
                    "manual_review"
                ),

                "predicted_probability": 0.0,

                "amount_at_risk": float(
                    payment["amount"]
                ),

                "expected_recovery": 0.0,

                "decision_score": 0.0,

                "reason": (
                    "No automated recovery action "
                    "is currently eligible."
                ),

                "action_evaluations": evaluations,
            }

        # -------------------------------------------------
        # Select highest decision score.
        # -------------------------------------------------

        best = max(
            eligible_actions,
            key=lambda item: item[
                "decision_score"
            ],
        )

        # -------------------------------------------------
        # Build explanation.
        # -------------------------------------------------

        failure_category = payment[
            "failure_category"
        ]

        failure_code = payment[
            "failure_code"
        ]

        probability = (
            best[
                "predicted_probability"
            ]
        )

        expected_recovery = (
            best[
                "expected_recovery"
            ]
        )

        action = best[
            "action"
        ]

        reason = (
            f"{action} has the highest predicted "
            f"recovery value for {failure_code} "
            f"({failure_category}). "
            f"Predicted recovery probability is "
            f"{probability:.1%}, giving an estimated "
            f"recovery of "
            f"₹{expected_recovery:,.2f}."
        )

        return {
            "recommended_action": action,

            "predicted_probability": probability,

            "amount_at_risk": float(
                payment["amount"]
            ),

            "expected_recovery": (
                expected_recovery
            ),

            "decision_score": best[
                "decision_score"
            ],

            "reason": reason,

            "action_evaluations": evaluations,
        }


# =========================================================
# Demo
# =========================================================

if __name__ == "__main__":

    print(
        "Loading recovery model..."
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

    # -----------------------------------------------------
    # Validate files.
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
    # Load datasets.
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

    # -----------------------------------------------------
    # Build lookups.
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

    # -----------------------------------------------------
    # Create policy engine.
    # -----------------------------------------------------

    engine = RevenueRecoveryPolicy(
        model_path=MODEL_PATH
    )

    print(
        "Recovery model loaded."
    )

    # -----------------------------------------------------
    # Select first recovery event.
    # -----------------------------------------------------

    event = (
        recovery_events_df
        .iloc[0]
        .to_dict()
    )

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
    customer["customer_id"] = (
        customer_id
    )

    payment["payment_id"] = (
        payment_id
    )

    payment["customer_id"] = (
        customer_id
    )

    # -----------------------------------------------------
    # Make decision.
    # -----------------------------------------------------

    decision = engine.decide(
        customer=customer,
        payment=payment,
        recovery_event=event,
    )

    # -----------------------------------------------------
    # Display.
    # -----------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "REVENUE RECOVERY POLICY DECISION"
    )

    print(
        "=" * 70
    )

    print()
    print(
        f"Recovery event : "
        f"{event['recovery_event_id']}"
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
        f"Amount         : "
        f"₹{float(payment['amount']):,.2f}"
    )

    print(
        f"Failure        : "
        f"{payment['failure_code']}"
    )

    print(
        f"Category       : "
        f"{payment['failure_category']}"
    )

    print()
    print(
        "ACTION EVALUATION"
    )

    print(
        "-" * 70
    )

    for evaluation in (
        decision[
            "action_evaluations"
        ]
    ):

        action = evaluation[
            "action"
        ]

        if not evaluation[
            "eligible"
        ]:

            print(
                f"{action:<24}"
                f"INELIGIBLE"
            )

            print(
                f"  Reason: "
                f"{evaluation['reason']}"
            )

            continue

        print(
            f"{action:<24}"
            f"Probability: "
            f"{evaluation['predicted_probability']:.2%}"
        )

        print(
            f"{'':24}"
            f"Expected: "
            f"₹{evaluation['expected_recovery']:,.2f}"
        )

        print(
            f"{'':24}"
            f"Decision score: "
            f"{evaluation['decision_score']:,.2f}"
        )

    print()
    print(
        "=" * 70
    )

    print(
        f"RECOMMENDED ACTION: "
        f"{decision['recommended_action']}"
    )

    print(
        f"Predicted recovery: "
        f"{decision['predicted_probability']:.2%}"
    )

    print(
        f"Expected recovery: "
        f"₹{decision['expected_recovery']:,.2f}"
    )

    print()
    print(
        f"Reason: "
        f"{decision['reason']}"
    )

    print()
    print(
        "Policy engine test complete."
    )