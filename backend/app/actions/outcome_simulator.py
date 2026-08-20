from pathlib import Path
from datetime import datetime, timezone
import json
import random
import sys


# =========================================================
# Import hidden outcome model
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

APP_DIR = CURRENT_FILE.parents[1]

SIMULATOR_DIR = APP_DIR / "simulator"

if str(SIMULATOR_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(SIMULATOR_DIR),
    )

from outcome_model import (
    calculate_hidden_outcomes,
)


# =========================================================
# Configuration
# =========================================================

OUTCOME_RECOVERED = "recovered"
OUTCOME_FAILED = "failed"
OUTCOME_PENDING = "pending"

VALID_OUTCOMES = {
    OUTCOME_RECOVERED,
    OUTCOME_FAILED,
    OUTCOME_PENDING,
}


# Actions whose results can happen asynchronously.
ASYNC_ACTIONS = {
    "retry_later",
    "send_payment_link",
    "send_reminder",
}


# =========================================================
# Required Payment Schema
# =========================================================

REQUIRED_PAYMENT_FIELDS = [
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


# =========================================================
# Outcome Simulator
# =========================================================

class OutcomeSimulator:
    """
    Simulates the real-world result of a recovery action.

    The hidden outcome model represents the simulated
    environment/oracle.

    The agent does NOT receive the hidden probability.

    The agent only observes:

        recovered
        failed
        pending

    and the resulting recovered amount.
    """

    def __init__(
        self,
        seed: int | None = 42,
        feedback_log_path: str | Path | None = None,
    ):
        self.random = random.Random(seed)

        # -------------------------------------------------
        # In-memory outcome state.
        # -------------------------------------------------

        self.outcomes = {}

        # -------------------------------------------------
        # Feedback log.
        # -------------------------------------------------

        if feedback_log_path is None:

            project_root = (
                Path(__file__)
                .resolve()
                .parents[3]
            )

            feedback_log_path = (
                project_root
                / "data"
                / "recovery_feedback.jsonl"
            )

        self.feedback_log_path = Path(
            feedback_log_path
        )

        self.feedback_log_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    # =====================================================
    # Utilities
    # =====================================================

    def _timestamp(self) -> str:
        """
        Return timezone-aware UTC timestamp.
        """

        return datetime.now(
            timezone.utc
        ).isoformat()

    # =====================================================
    # Feedback Log
    # =====================================================

    def _write_feedback_log(
        self,
        record: dict,
    ):
        """
        Append feedback record to JSONL log.
        """

        with open(
            self.feedback_log_path,
            "a",
            encoding="utf-8",
        ) as file:

            file.write(
                json.dumps(
                    record,
                    default=str,
                )
                + "\n"
            )

    # =====================================================
    # Payment Validation
    # =====================================================

    def _validate_payment(
        self,
        payment: dict,
    ):
        """
        Validate that payment contains the complete schema
        required by the hidden outcome model.
        """

        if not isinstance(
            payment,
            dict,
        ):
            raise TypeError(
                "Payment must be a dictionary."
            )

        missing_payment_fields = [
            field
            for field in REQUIRED_PAYMENT_FIELDS
            if field not in payment
        ]

        if missing_payment_fields:

            raise ValueError(
                "Payment is missing required fields: "
                + ", ".join(
                    missing_payment_fields
                )
            )

    # =====================================================
    # Customer Validation
    # =====================================================

    def _validate_customer(
        self,
        customer: dict,
    ):
        """
        Validate minimum customer information.
        """

        if not isinstance(
            customer,
            dict,
        ):
            raise TypeError(
                "Customer must be a dictionary."
            )

        if "customer_id" not in customer:

            raise ValueError(
                "Customer is missing required field: "
                "customer_id"
            )

    # =====================================================
    # Recovery Event Validation
    # =====================================================

    def _validate_recovery_event(
        self,
        recovery_event: dict,
    ):
        """
        Validate recovery event.
        """

        if not isinstance(
            recovery_event,
            dict,
        ):
            raise TypeError(
                "Recovery event must be a dictionary."
            )

        required_fields = [
            "recovery_event_id",
            "payment_id",
            "customer_id",
        ]

        missing_fields = [
            field
            for field in required_fields
            if field not in recovery_event
        ]

        if missing_fields:

            raise ValueError(
                "Recovery event is missing "
                "required fields: "
                + ", ".join(
                    missing_fields
                )
            )

    # =====================================================
    # Hidden Probability
    # =====================================================

    def _get_hidden_probability(
        self,
        action: str,
        customer: dict,
        payment: dict,
    ) -> float:
        """
        Retrieve hidden action probability from the
        simulated environment.

        IMPORTANT:

        This value must never be returned to the agent.
        """

        hidden_outcomes = (
            calculate_hidden_outcomes(
                customer=customer,
                payment=payment,
            )
        )

        if action not in hidden_outcomes:

            raise ValueError(
                "Hidden outcome model does not "
                f"support action: {action}"
            )

        probability = float(
            hidden_outcomes[action]
        )

        if not 0.0 <= probability <= 1.0:

            raise ValueError(
                f"Invalid hidden probability: "
                f"{probability}"
            )

        return probability

    # =====================================================
    # Idempotency
    # =====================================================

    def _existing_outcome(
        self,
        recovery_event_id: str,
        action: str,
    ):
        """
        Return an existing outcome for the same
        recovery event and action.
        """

        return self.outcomes.get(
            (
                recovery_event_id,
                action,
            )
        )

    # =====================================================
    # Feedback ID
    # =====================================================

    def _generate_feedback_id(self) -> str:
        """
        Generate unique feedback ID.
        """

        random_bits = (
            self.random.getrandbits(
                48
            )
        )

        return (
            "FDB_"
            + random_bits
            .to_bytes(
                6,
                "big",
            )
            .hex()
            .upper()
        )

    # =====================================================
    # Simulate Outcome
    # =====================================================

    def simulate(
        self,
        action: str,
        recovery_event: dict,
        payment: dict,
        customer: dict,
        execution: dict | None = None,
    ) -> dict:
        """
        Simulate the outcome of a recovery action.

        Parameters
        ----------
        action:
            The action selected by the policy engine.

        recovery_event:
            Recovery opportunity information.

        payment:
            Payment information.

        customer:
            Customer information.

        execution:
            Result returned by ActionExecutor.

        Returns
        -------
        dict
            Observed feedback record.

        IMPORTANT
        ---------
        The returned record does NOT contain the hidden
        probability used internally by the simulator.
        """

        # -------------------------------------------------
        # Validate inputs.
        # -------------------------------------------------

        self._validate_recovery_event(
            recovery_event
        )

        self._validate_payment(
            payment
        )

        self._validate_customer(
            customer
        )

        if not action:

            raise ValueError(
                "Action cannot be empty."
            )

        # -------------------------------------------------
        # Extract IDs.
        # -------------------------------------------------

        recovery_event_id = str(
            recovery_event[
                "recovery_event_id"
            ]
        )

        payment_id = str(
            payment[
                "payment_id"
            ]
        )

        customer_id = str(
            customer[
                "customer_id"
            ]
        )

        # -------------------------------------------------
        # Idempotency.
        # -------------------------------------------------

        existing = (
            self._existing_outcome(
                recovery_event_id,
                action,
            )
        )

        if existing:

            return {
                **existing,
                "idempotent_replay": True,
            }

        # -------------------------------------------------
        # Validate execution if supplied.
        # -------------------------------------------------

        if execution is not None:

            if not isinstance(
                execution,
                dict,
            ):
                raise TypeError(
                    "Execution must be a dictionary."
                )

        # -------------------------------------------------
        # Get hidden probability.
        #
        # This is used ONLY by the simulated world.
        # -------------------------------------------------

        hidden_probability = (
            self._get_hidden_probability(
                action=action,
                customer=customer,
                payment=payment,
            )
        )

        # -------------------------------------------------
        # Sample the simulated world.
        #
        # The agent never sees this probability.
        # -------------------------------------------------

        random_value = (
            self.random.random()
        )

        recovered = (
            random_value
            < hidden_probability
        )

        # -------------------------------------------------
        # Determine observed outcome.
        # -------------------------------------------------

        if recovered:

            outcome = (
                OUTCOME_RECOVERED
            )

        elif action in ASYNC_ACTIONS:

            # Some asynchronous actions may not have
            # reached a final state yet.
            pending_probability = 0.20

            pending_draw = (
                self.random.random()
            )

            if (
                pending_draw
                < pending_probability
            ):

                outcome = (
                    OUTCOME_PENDING
                )

            else:

                outcome = (
                    OUTCOME_FAILED
                )

        else:

            outcome = (
                OUTCOME_FAILED
            )

        # -------------------------------------------------
        # Validate generated outcome.
        # -------------------------------------------------

        if outcome not in VALID_OUTCOMES:

            raise RuntimeError(
                f"Invalid simulated outcome: "
                f"{outcome}"
            )

        # -------------------------------------------------
        # Calculate recovered amount.
        # -------------------------------------------------

        if outcome == OUTCOME_RECOVERED:

            recovered_amount = float(
                payment[
                    "amount"
                ]
            )

        else:

            recovered_amount = 0.0

        # -------------------------------------------------
        # Create feedback record.
        #
        # IMPORTANT:
        # hidden_probability is intentionally NOT stored.
        # -------------------------------------------------

        record = {
            "feedback_id": (
                self._generate_feedback_id()
            ),

            "recovery_event_id": (
                recovery_event_id
            ),

            "payment_id": payment_id,

            "customer_id": customer_id,

            "action": action,

            "outcome": outcome,

            "recovered_amount": (
                recovered_amount
            ),

            "currency": payment.get(
                "currency",
                "INR",
            ),

            "observed_at": (
                self._timestamp()
            ),

            "execution_action_id": (
                execution.get(
                    "action_id"
                )
                if execution
                else None
            ),

            "execution_status": (
                execution.get(
                    "status"
                )
                if execution
                else None
            ),

            "metadata": {
                "environment": (
                    "simulated"
                ),

                "verification_source": (
                    "outcome_simulator"
                ),
            },
        }

        # -------------------------------------------------
        # Final leakage protection.
        # -------------------------------------------------

        if "hidden_probability" in record:

            raise RuntimeError(
                "Hidden probability leakage detected."
            )

        # -------------------------------------------------
        # Store.
        # -------------------------------------------------

        key = (
            recovery_event_id,
            action,
        )

        self.outcomes[
            key
        ] = record

        # -------------------------------------------------
        # Persist feedback.
        # -------------------------------------------------

        self._write_feedback_log(
            record
        )

        return record

    # =====================================================
    # Verify
    # =====================================================

    def verify(
        self,
        recovery_event_id: str,
        action: str,
    ) -> dict | None:
        """
        Return the observed outcome for an action.
        """

        return self.outcomes.get(
            (
                recovery_event_id,
                action,
            )
        )

    # =====================================================
    # Get All Feedback
    # =====================================================

    def get_all_feedback(self):
        """
        Return all observed feedback.
        """

        return list(
            self.outcomes.values()
        )


# =========================================================
# Demo / Test
# =========================================================

if __name__ == "__main__":

    print(
        "Testing Outcome Simulator..."
    )

    # -----------------------------------------------------
    # Demo customer
    # -----------------------------------------------------

    customer = {
        "customer_id": "CUST_DEMO_001",

        "customer_profile": "high_value",

        "account_age_days": 1200,

        "preferred_payment_method": "upi",

        "preferred_payment_hour": 20,

        "avg_transaction_value": 18000,

        "payment_success_rate": 0.92,

        "historical_recovery_rate": 0.72,

        "notification_response_rate": 0.85,

        "consent_status": True,
    }

    # -----------------------------------------------------
    # Demo payment
    #
    # This matches the fields expected by outcome_model.py.
    # -----------------------------------------------------

    payment = {
        "payment_id": "PAY_DEMO_001",

        "customer_id": "CUST_DEMO_001",

        "amount": 25000,

        "currency": "INR",

        "payment_method": "upi",

        "payment_type": "subscription",

        "failure_code": "UPI_DECLINED",

        "failure_category": "payment_method",

        "attempt_number": 1,

        "is_recurring": True,

        "created_at": "2026-08-20T19:00:00",
    }

    # -----------------------------------------------------
    # Demo recovery event
    # -----------------------------------------------------

    recovery_event = {
        "recovery_event_id": (
            "REV_DEMO_001"
        ),

        "payment_id": (
            "PAY_DEMO_001"
        ),

        "customer_id": (
            "CUST_DEMO_001"
        ),

        "recovery_window_hours": 48,
    }

    # -----------------------------------------------------
    # Demo action execution
    # -----------------------------------------------------

    execution = {
        "action_id": (
            "ACT_DEMO_001"
        ),

        "status": "executed",
    }

    # -----------------------------------------------------
    # Create simulator
    # -----------------------------------------------------

    simulator = OutcomeSimulator(
        seed=42
    )

    # -----------------------------------------------------
    # Simulate outcome
    # -----------------------------------------------------

    result = simulator.simulate(
        action="create_payment_link",

        recovery_event=recovery_event,

        payment=payment,

        customer=customer,

        execution=execution,
    )

    # -----------------------------------------------------
    # Display observed outcome
    # -----------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "OBSERVED OUTCOME"
    )

    print(
        "=" * 70
    )

    print(
        json.dumps(
            result,
            indent=4,
        )
    )

    # -----------------------------------------------------
    # Verify
    # -----------------------------------------------------

    verified = simulator.verify(
        recovery_event_id=(
            "REV_DEMO_001"
        ),

        action=(
            "create_payment_link"
        ),
    )

    print()
    print(
        "VERIFICATION"
    )

    print(
        "-" * 70
    )

    if verified is None:

        print(
            "Verification failed: "
            "no outcome found."
        )

    else:

        print(
            f"Outcome: "
            f"{verified['outcome']}"
        )

        print(
            f"Recovered amount: "
            f"₹{verified['recovered_amount']:,.2f}"
        )

        print(
            f"Payment ID: "
            f"{verified['payment_id']}"
        )

        print(
            f"Action: "
            f"{verified['action']}"
        )

    # -----------------------------------------------------
    # Idempotency test
    # -----------------------------------------------------

    second_result = simulator.simulate(
        action="create_payment_link",

        recovery_event=recovery_event,

        payment=payment,

        customer=customer,

        execution=execution,
    )

    print()
    print(
        "IDEMPOTENCY TEST"
    )

    print(
        "-" * 70
    )

    print(
        "Same feedback ID: "
        f"{result['feedback_id'] == second_result['feedback_id']}"
    )

    print(
        "Idempotent replay: "
        f"{second_result.get('idempotent_replay', False)}"
    )

    # -----------------------------------------------------
    # Hidden-world leakage test
    # -----------------------------------------------------

    print()
    print(
        "HIDDEN-WORLD LEAKAGE CHECK"
    )

    print(
        "-" * 70
    )

    if "hidden_probability" in result:

        print(
            "FAIL - hidden probability leaked!"
        )

    else:

        print(
            "PASS - hidden probability is not "
            "exposed to the agent."
        )

    # -----------------------------------------------------
    # Check that probability is not stored in metadata.
    # -----------------------------------------------------

    metadata_text = json.dumps(
        result.get(
            "metadata",
            {}
        )
    )

    if (
        "hidden_probability"
        in metadata_text
    ):

        print(
            "FAIL - hidden probability found "
            "inside metadata!"
        )

    else:

        print(
            "PASS - metadata contains no "
            "hidden probability."
        )

    # -----------------------------------------------------
    # Feedback log
    # -----------------------------------------------------

    print()
    print(
        "Feedback log:"
    )

    print(
        simulator.feedback_log_path
    )

    print()
    print(
        "Outcome simulator test complete."
    )