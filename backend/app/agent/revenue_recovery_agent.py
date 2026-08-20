from pathlib import Path
import json
import sys
from datetime import datetime, timezone


# =========================================================
# PROJECT PATHS
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

# D:\revenue-recovery-agent
PROJECT_ROOT = CURRENT_FILE.parents[3]

# D:\revenue-recovery-agent\backend\app
APP_DIR = PROJECT_ROOT / "backend" / "app"

DECISION_DIR = APP_DIR / "decision"
ACTIONS_DIR = APP_DIR / "actions"
SIMULATOR_DIR = APP_DIR / "simulator"
LEARNING_DIR = APP_DIR / "learning"


# =========================================================
# PYTHON IMPORT PATHS
# =========================================================

for directory in [
    APP_DIR,
    DECISION_DIR,
    ACTIONS_DIR,
    SIMULATOR_DIR,
    LEARNING_DIR,
]:
    directory_string = str(directory)

    if directory_string not in sys.path:
        sys.path.insert(
            0,
            directory_string,
        )


# =========================================================
# IMPORTS
# =========================================================

from policy_engine import RevenueRecoveryPolicy
from action_executor import ActionExecutor
from outcome_simulator import OutcomeSimulator
from feedback_learner import FeedbackLearner


# =========================================================
# REVENUE RECOVERY AGENT
# =========================================================

class RevenueRecoveryAgent:
    """
    End-to-end autonomous Revenue Recovery Agent.

    Lifecycle:

        DETECT
            ↓
        UNDERSTAND
            ↓
        PREDICT
            ↓
        DECIDE
            ↓
        ACT
            ↓
        VERIFY
            ↓
        LEARN

    Important:
    The agent never receives the hidden-world outcome
    probabilities used by the simulator.
    """

    # =====================================================
    # INITIALIZATION
    # =====================================================

    def __init__(
        self,
        seed: int | None = 42,
        feedback_path: str | Path | None = None,
    ):

        print(
            "Initializing Revenue Recovery Agent..."
        )

        # -------------------------------------------------
        # Model
        # -------------------------------------------------

        model_path = (
            PROJECT_ROOT
            / "models"
            / "recovery_probability_model.pkl"
        )

        if not model_path.exists():

            raise FileNotFoundError(
                "Recovery probability model was not found:\n"
                f"{model_path}"
            )

        # -------------------------------------------------
        # Policy Engine
        # -------------------------------------------------

        self.policy_engine = (
            RevenueRecoveryPolicy(
                model_path=model_path
            )
        )

        # -------------------------------------------------
        # Action Executor
        # -------------------------------------------------

        self.action_executor = (
            ActionExecutor()
        )

        # -------------------------------------------------
        # Outcome Simulator
        # -------------------------------------------------

        self.feedback_path = (
            Path(feedback_path)
            if feedback_path is not None
            else None
        )

        if self.feedback_path is not None:

            try:

                self.outcome_simulator = (
                    OutcomeSimulator(
                        seed=seed,
                        feedback_log_path=(
                            self.feedback_path
                        ),
                    )
                )

            except TypeError:

                # Backward compatibility with the existing
                # OutcomeSimulator implementation.
                self.outcome_simulator = (
                    OutcomeSimulator(
                        seed=seed
                    )
                )

        else:

            self.outcome_simulator = (
                OutcomeSimulator(
                    seed=seed
                )
            )

        # -------------------------------------------------
        # Feedback Learner
        # -------------------------------------------------

        if self.feedback_path is not None:

            try:

                self.feedback_learner = (
                    FeedbackLearner(
                        feedback_path=(
                            self.feedback_path
                        )
                    )
                )

            except TypeError:

                # Backward compatibility.
                self.feedback_learner = (
                    FeedbackLearner()
                )

        else:

            self.feedback_learner = (
                FeedbackLearner()
            )

        # -------------------------------------------------
        # Execution History
        # -------------------------------------------------

        self.execution_history = []

        print(
            "Revenue Recovery Agent initialized."
        )

    # =====================================================
    # TIMESTAMP
    # =====================================================

    @staticmethod
    def _timestamp() -> str:

        return datetime.now(
            timezone.utc
        ).isoformat()

    # =====================================================
    # ID GENERATOR
    # =====================================================

    @staticmethod
    def _generate_action_id(
        prefix: str = "ACT",
    ) -> str:

        timestamp = (
            datetime.now(
                timezone.utc
            ).strftime(
                "%Y%m%d%H%M%S%f"
            )
        )

        return (
            f"{prefix}_{timestamp}"
        )

    # =====================================================
    # DETECT
    # =====================================================

    def detect(
        self,
        recovery_event: dict,
    ) -> dict:
        """
        Detect a revenue recovery opportunity.
        """

        required_fields = [
            "recovery_event_id",
            "payment_id",
            "customer_id",
            "amount_at_risk",
            "failure_code",
            "failure_category",
            "detected_at",
        ]

        missing_fields = [
            field
            for field in required_fields
            if field not in recovery_event
        ]

        if missing_fields:

            raise ValueError(
                "Recovery event is missing required fields: "
                + ", ".join(
                    missing_fields
                )
            )

        return {
            "stage": "detect",

            "status": "success",

            "recovery_event_id": (
                recovery_event[
                    "recovery_event_id"
                ]
            ),

            "payment_id": (
                recovery_event[
                    "payment_id"
                ]
            ),

            "customer_id": (
                recovery_event[
                    "customer_id"
                ]
            ),

            "amount_at_risk": float(
                recovery_event[
                    "amount_at_risk"
                ]
            ),

            "failure_code": (
                recovery_event[
                    "failure_code"
                ]
            ),

            "failure_category": (
                recovery_event[
                    "failure_category"
                ]
            ),

            "detected_at": (
                recovery_event[
                    "detected_at"
                ]
            ),

            "timestamp": (
                self._timestamp()
            ),
        }

    # =====================================================
    # UNDERSTAND
    # =====================================================

    def understand(
        self,
        recovery_event: dict,
        customer: dict,
        payment: dict,
    ) -> dict:
        """
        Understand customer, payment, and failure context.
        """

        required_customer_fields = [
            "customer_id",
            "customer_profile",
        ]

        missing_customer_fields = [
            field
            for field in required_customer_fields
            if field not in customer
        ]

        if missing_customer_fields:

            raise ValueError(
                "Customer is missing required fields: "
                + ", ".join(
                    missing_customer_fields
                )
            )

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

        missing_payment_fields = [
            field
            for field in required_payment_fields
            if field not in payment
        ]

        if missing_payment_fields:

            raise ValueError(
                "Payment is missing required fields: "
                + ", ".join(
                    missing_payment_fields
                )
            )

        return {
            "stage": "understand",

            "status": "success",

            "customer_id": (
                customer[
                    "customer_id"
                ]
            ),

            "customer_profile": (
                customer[
                    "customer_profile"
                ]
            ),

            "payment_id": (
                payment[
                    "payment_id"
                ]
            ),

            "payment_method": (
                payment[
                    "payment_method"
                ]
            ),

            "payment_type": (
                payment[
                    "payment_type"
                ]
            ),

            "is_recurring": bool(
                payment[
                    "is_recurring"
                ]
            ),

            "failure_code": (
                recovery_event[
                    "failure_code"
                ]
            ),

            "failure_category": (
                recovery_event[
                    "failure_category"
                ]
            ),

            "amount": float(
                payment[
                    "amount"
                ]
            ),

            "currency": (
                payment[
                    "currency"
                ]
            ),

            "timestamp": (
                self._timestamp()
            ),
        }

    # =====================================================
    # DECIDE
    # =====================================================

    def decide(
        self,
        recovery_event: dict,
        customer: dict,
        payment: dict,
    ) -> dict:
        """
        Ask the policy engine to evaluate recovery actions
        and select the action with the best expected value.
        """

        decision = (
            self.policy_engine.decide(
                customer=customer,
                payment=payment,
                recovery_event=recovery_event,
            )
        )

        if not isinstance(
            decision,
            dict,
        ):

            raise RuntimeError(
                "Policy engine returned an invalid "
                "decision object."
            )

        recommended_action = (
            decision.get(
                "recommended_action"
            )
        )

        if not recommended_action:

            recommended_action = (
                decision.get(
                    "selected_action"
                )
            )

        if not recommended_action:

            recommended_action = (
                decision.get(
                    "action"
                )
            )

        if not recommended_action:

            raise RuntimeError(
                "Policy engine did not return "
                "a recommended action."
            )

        return {
            "stage": "decide",

            "status": "success",

            "recommended_action": (
                recommended_action
            ),

            "predicted_probability": (
                decision.get(
                    "predicted_probability"
                )
            ),

            "expected_recovery": (
                decision.get(
                    "expected_recovery"
                )
            ),

            "decision_score": (
                decision.get(
                    "decision_score"
                )
            ),

            "reason": (
                decision.get(
                    "reason"
                )
            ),

            # IMPORTANT: preserve the complete action evaluation
            # vector returned by RevenueRecoveryPolicy. The
            # Predict stage uses this exact data to show all
            # candidate actions and their probabilities.
            "action_evaluations": (
                decision.get(
                    "action_evaluations",
                    [],
                )
            ),

            "decision": decision,

            "timestamp": (
                self._timestamp()
            ),
        }

    # =====================================================
    # ACT
    # =====================================================

    def act(
        self,
        action: str,
        recovery_event: dict,
        payment: dict,
        customer: dict,
    ) -> dict:
        """
        Execute the selected recovery action.

        Automated actions are passed to ActionExecutor.

        manual_review is different:
        it represents human escalation and therefore
        must NOT be sent to ActionExecutor.
        """

        # =================================================
        # MANUAL REVIEW
        # =================================================

        if action == "manual_review":

            action_id = (
                self._generate_action_id(
                    prefix="ACT_MANUAL"
                )
            )

            execution = {
                "action_id": action_id,

                "recovery_event_id": (
                    recovery_event[
                        "recovery_event_id"
                    ]
                ),

                "payment_id": (
                    payment[
                        "payment_id"
                    ]
                ),

                "customer_id": (
                    customer[
                        "customer_id"
                    ]
                ),

                "action": "manual_review",

                "status": (
                    "manual_review_required"
                ),

                "created_at": (
                    self._timestamp()
                ),

                "executed_at": None,

                "metadata": {
                    "environment": (
                        "simulated"
                    ),

                    "execution_mode": (
                        "human_escalation"
                    ),

                    "requires_human_intervention": (
                        True
                    ),

                    "reason": (
                        "Policy engine determined "
                        "that automated recovery should "
                        "not be attempted."
                    ),
                },
            }

            return execution

        # =================================================
        # AUTOMATED ACTION
        # =================================================

        execution = (
            self.action_executor.execute(
                action=action,
                recovery_event=recovery_event,
                payment=payment,
                customer=customer,
            )
        )

        if not isinstance(
            execution,
            dict,
        ):

            raise RuntimeError(
                "Action executor returned "
                "an invalid result."
            )

        return execution

    # =====================================================
    # VERIFY
    # =====================================================

    def verify(
        self,
        action: str,
        recovery_event: dict,
        payment: dict,
        customer: dict,
        execution: dict,
    ) -> dict:
        """
        Verify the observed outcome.

        For automated payment actions, the hidden-world
        simulator determines the observed outcome.

        For manual_review, there is no automated recovery
        outcome, so the event remains pending.
        """

        # =================================================
        # MANUAL REVIEW
        # =================================================

        if action == "manual_review":

            return {
                "feedback_id": (
                    "FDB_MANUAL_"
                    + datetime.now(
                        timezone.utc
                    ).strftime(
                        "%Y%m%d%H%M%S%f"
                    )
                ),

                "recovery_event_id": (
                    recovery_event[
                        "recovery_event_id"
                    ]
                ),

                "payment_id": (
                    payment[
                        "payment_id"
                    ]
                ),

                "customer_id": (
                    customer[
                        "customer_id"
                    ]
                ),

                "action": "manual_review",

                "outcome": "pending",

                "recovered_amount": 0.0,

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
                ),

                "execution_status": (
                    execution.get(
                        "status"
                    )
                ),

                "metadata": {
                    "environment": (
                        "simulated"
                    ),

                    "verification_source": (
                        "manual_review"
                    ),

                    "requires_human_intervention": (
                        True
                    ),

                    "hidden_probability_exposed": (
                        False
                    ),
                },
            }

        # =================================================
        # AUTOMATED ACTION
        # =================================================

        feedback = (
            self.outcome_simulator.simulate(
                action=action,

                recovery_event=recovery_event,

                payment=payment,

                customer=customer,

                execution=execution,
            )
        )

        if not isinstance(
            feedback,
            dict,
        ):

            raise RuntimeError(
                "Outcome simulator returned "
                "an invalid feedback object."
            )

        return feedback

    # =====================================================
    # LEARN
    # =====================================================

    def learn(self) -> dict:
        """
        Analyze accumulated observed feedback.

        This does not automatically retrain the production
        model. It produces learning signals for future
        policy/model calibration.
        """

        # -------------------------------------------------
        # Load feedback
        # -------------------------------------------------

        feedback_df = (
            self.feedback_learner
            .load_feedback()
        )

        if feedback_df is None:

            return {
                "stage": "learn",

                "status": "no_feedback",

                "observations": 0,

                "timestamp": (
                    self._timestamp()
                ),
            }

        if feedback_df.empty:

            return {
                "stage": "learn",

                "status": "no_feedback",

                "observations": 0,

                "timestamp": (
                    self._timestamp()
                ),
            }

        # -------------------------------------------------
        # Basic statistics
        # -------------------------------------------------

        statistics = (
            self.feedback_learner
            .calculate_basic_statistics(
                feedback_df
            )
        )

        # -------------------------------------------------
        # Action performance
        # -------------------------------------------------

        action_performance = (
            self.feedback_learner
            .calculate_action_performance(
                feedback_df
            )
        )

        # -------------------------------------------------
        # Learning signals
        # -------------------------------------------------

        learning_signals = (
            self.feedback_learner
            .generate_learning_signals(
                feedback_df
            )
        )

        # -------------------------------------------------
        # Convert DataFrame safely
        # -------------------------------------------------

        if action_performance is not None:

            try:

                action_performance_records = (
                    action_performance
                    .reset_index()
                    .to_dict(
                        orient="records"
                    )
                )

            except Exception:

                action_performance_records = []

        else:

            action_performance_records = []

        return {
            "stage": "learn",

            "status": "success",

            "observations": int(
                len(feedback_df)
            ),

            "statistics": statistics,

            "learning_signals": (
                learning_signals
            ),

            "action_performance": (
                action_performance_records
            ),

            "timestamp": (
                self._timestamp()
            ),
        }

    # =====================================================
    # FULL AGENT RUN
    # =====================================================

    def run(
        self,
        recovery_event: dict,
        customer: dict,
        payment: dict,
        verbose: bool = True,
    ) -> dict:
        """
        Execute the complete autonomous recovery lifecycle:

        DETECT
        UNDERSTAND
        PREDICT
        DECIDE
        ACT
        VERIFY
        LEARN
        """

        agent_run_id = (
            "RUN_"
            + datetime.now(
                timezone.utc
            ).strftime(
                "%Y%m%d%H%M%S%f"
            )
        )

        trace = {
            "agent_run_id": (
                agent_run_id
            ),

            "started_at": (
                self._timestamp()
            ),

            "stages": {},
        }

        # =================================================
        # 1. DETECT
        # =================================================

        if verbose:

            print()

            print(
                "=" * 70
            )

            print(
                "[1] DETECT"
            )

            print(
                "-" * 70
            )

        detection = self.detect(
            recovery_event
        )

        trace[
            "stages"
        ][
            "detect"
        ] = detection

        if verbose:

            print(
                "Recovery event: "
                f"{detection['recovery_event_id']}"
            )

            print(
                "Payment: "
                f"{detection['payment_id']}"
            )

            print(
                "Amount at risk: "
                f"₹{detection['amount_at_risk']:,.2f}"
            )

            print(
                "Failure: "
                f"{detection['failure_code']}"
            )

            print(
                "Category: "
                f"{detection['failure_category']}"
            )

        # =================================================
        # 2. UNDERSTAND
        # =================================================

        if verbose:

            print()

            print(
                "[2] UNDERSTAND"
            )

            print(
                "-" * 70
            )

        understanding = self.understand(
            recovery_event=recovery_event,

            customer=customer,

            payment=payment,
        )

        trace[
            "stages"
        ][
            "understand"
        ] = understanding

        if verbose:

            print(
                "Customer profile: "
                f"{understanding['customer_profile']}"
            )

            print(
                "Payment method: "
                f"{understanding['payment_method']}"
            )

            print(
                "Payment type: "
                f"{understanding['payment_type']}"
            )

            print(
                "Recurring: "
                f"{understanding['is_recurring']}"
            )

        # =================================================
        # 3. PREDICT
        # =================================================

        if verbose:

            print()

            print(
                "[3] PREDICT"
            )

            print(
                "-" * 70
            )

            print(
                "Evaluating recovery actions..."
            )

        # =================================================
        # 4. DECIDE
        # =================================================

        decision = self.decide(
            recovery_event=recovery_event,

            customer=customer,

            payment=payment,
        )

        # -------------------------------------------------
        # Persist the complete prediction vector.
        #
        # RevenueRecoveryPolicy.evaluate_actions() evaluates
        # all five actions and decide() returns those exact
        # evaluations in "action_evaluations". We reuse them
        # here rather than invoking the ML model a second time.
        # -------------------------------------------------

        action_evaluations = (
            decision.get(
                "action_evaluations",
                [],
            )
        )

        action_predictions = {}

        for evaluation in action_evaluations:

            action_name = evaluation.get(
                "action"
            )

            if not action_name:
                continue

            action_predictions[action_name] = {
                "predicted_probability": float(
                    evaluation.get(
                        "predicted_probability",
                        0.0,
                    )
                    or 0.0
                ),
                "expected_recovery": float(
                    evaluation.get(
                        "expected_recovery",
                        0.0,
                    )
                    or 0.0
                ),
                "decision_score": float(
                    evaluation.get(
                        "decision_score",
                        0.0,
                    )
                    or 0.0
                ),
                "eligible": bool(
                    evaluation.get(
                        "eligible",
                        False,
                    )
                ),
                "reason": evaluation.get(
                    "reason"
                ),
            }

        prediction = {
            "stage": "predict",

            "status": "success",

            "actions": action_predictions,

            "predicted_action_count": len(
                action_predictions
            ),

            "timestamp": self._timestamp(),
        }

        trace[
            "stages"
        ][
            "predict"
        ] = prediction

        trace[
            "stages"
        ][
            "decide"
        ] = decision

        if verbose:

            for action_name, prediction_data in (
                action_predictions.items()
            ):

                probability = (
                    prediction_data[
                        "predicted_probability"
                    ]
                )

                if prediction_data["eligible"]:

                    print(
                        f"{action_name:<24}"
                        f"Probability: "
                        f"{probability:.2%}"
                    )

                else:

                    print(
                        f"{action_name:<24}"
                        "INELIGIBLE"
                    )

        selected_action = (
            decision[
                "recommended_action"
            ]
        )

        if verbose:

            print()

            print(
                "[4] DECIDE"
            )

            print(
                "-" * 70
            )

            print(
                "Recommended action: "
                f"{selected_action}"
            )

            predicted_probability = (
                decision.get(
                    "predicted_probability"
                )
            )

            expected_recovery = (
                decision.get(
                    "expected_recovery"
                )
            )

            if predicted_probability is not None:

                print(
                    "Predicted recovery: "
                    f"{float(predicted_probability):.2%}"
                )

            if expected_recovery is not None:

                print(
                    "Expected recovery: "
                    f"₹{float(expected_recovery):,.2f}"
                )

            reason = decision.get(
                "reason"
            )

            if reason:

                print(
                    "Reason: "
                    f"{reason}"
                )

        # =================================================
        # 5. ACT
        # =================================================

        if verbose:

            print()

            print(
                "[5] ACT"
            )

            print(
                "-" * 70
            )

        execution = self.act(
            action=selected_action,

            recovery_event=recovery_event,

            payment=payment,

            customer=customer,
        )

        trace[
            "stages"
        ][
            "act"
        ] = execution

        if verbose:

            print(
                "Action ID: "
                f"{execution.get('action_id')}"
            )

            print(
                "Action: "
                f"{execution.get('action')}"
            )

            print(
                "Status: "
                f"{execution.get('status')}"
            )

        # =================================================
        # 6. VERIFY
        # =================================================

        if verbose:

            print()

            print(
                "[6] VERIFY"
            )

            print(
                "-" * 70
            )

        feedback = self.verify(
            action=selected_action,

            recovery_event=recovery_event,

            payment=payment,

            customer=customer,

            execution=execution,
        )

        trace[
            "stages"
        ][
            "verify"
        ] = feedback

        if verbose:

            print(
                "Outcome: "
                f"{feedback.get('outcome')}"
            )

            print(
                "Recovered amount: "
                f"₹{float(feedback.get('recovered_amount', 0)):,.2f}"
            )

            if selected_action == "manual_review":

                print(
                    "Human intervention required: "
                    "Yes"
                )

        # =================================================
        # 7. LEARN
        # =================================================

        if verbose:

            print()

            print(
                "[7] LEARN"
            )

            print(
                "-" * 70
            )

        learning = self.learn()

        trace[
            "stages"
        ][
            "learn"
        ] = learning

        if verbose:

            print(
                "Feedback observations: "
                f"{learning.get('observations', 0)}"
            )

            print(
                "Learning status: "
                f"{learning.get('status')}"
            )

        # =================================================
        # FINALIZE TRACE
        # =================================================

        trace[
            "completed_at"
        ] = self._timestamp()

        trace[
            "selected_action"
        ] = selected_action

        # Compact prediction fields for dashboards and analytics.
        trace[
            "action_predictions"
        ] = action_predictions

        trace[
            "predicted_recovery_probability"
        ] = float(
            decision.get(
                "predicted_probability",
                0.0,
            )
            or 0.0
        )

        trace[
            "expected_recovery"
        ] = float(
            decision.get(
                "expected_recovery",
                0.0,
            )
            or 0.0
        )

        trace[
            "final_outcome"
        ] = feedback.get(
            "outcome"
        )

        trace[
            "recovered_amount"
        ] = float(
            feedback.get(
                "recovered_amount",
                0,
            )
            or 0
        )

        # -------------------------------------------------
        # Manual review flag
        # -------------------------------------------------

        trace[
            "requires_human_intervention"
        ] = (
            selected_action
            == "manual_review"
        )

        # =================================================
        # STORE HISTORY
        # =================================================

        self.execution_history.append(
            trace
        )

        return trace


# =========================================================
# DEMO CUSTOMER
# =========================================================

def create_demo_customer():

    return {
        "customer_id": (
            "CUST_DEMO_001"
        ),

        "customer_profile": (
            "high_value"
        ),

        "account_age_days": 1200,

        "preferred_payment_method": (
            "upi"
        ),

        "preferred_payment_hour": 20,

        "avg_transaction_value": 18000,

        "payment_success_rate": 0.92,

        "historical_recovery_rate": 0.72,

        "notification_response_rate": 0.85,

        "consent_status": True,
    }


# =========================================================
# DEMO PAYMENT
# =========================================================

def create_demo_payment():

    return {
        "payment_id": (
            "PAY_DEMO_AGENT_001"
        ),

        "customer_id": (
            "CUST_DEMO_001"
        ),

        "amount": 25000.0,

        "currency": "INR",

        "payment_method": "upi",

        "payment_type": (
            "subscription"
        ),

        "created_at": (
            "2026-08-20T19:00:00"
        ),

        "status": "failed",

        "failure_code": (
            "UPI_DECLINED"
        ),

        "failure_category": (
            "payment_method"
        ),

        "attempt_number": 1,

        "is_recurring": True,
    }


# =========================================================
# DEMO RECOVERY EVENT
# =========================================================

def create_demo_recovery_event():

    detected_at = (
        "2026-08-20T19:00:00"
    )

    recovery_deadline = (
        "2026-08-23T19:00:00"
    )

    return {
        "recovery_event_id": (
            "REV_DEMO_AGENT_001"
        ),

        "payment_id": (
            "PAY_DEMO_AGENT_001"
        ),

        "customer_id": (
            "CUST_DEMO_001"
        ),

        "amount_at_risk": 25000.0,

        "failure_code": (
            "UPI_DECLINED"
        ),

        "failure_category": (
            "payment_method"
        ),

        "payment_method": "upi",

        "is_recurring": True,

        "detected_at": detected_at,

        "recovery_window_hours": 72,

        "recovery_deadline": (
            recovery_deadline
        ),

        "recovery_score": 0.75,

        "priority": "high",

        "initial_action": (
            "create_payment_link"
        ),

        "attempt_number": 1,

        "status": "pending",
    }


# =========================================================
# SAVE EXECUTION TRACE
# =========================================================

def save_execution_trace(
    result: dict,
) -> Path:
    """
    Append one complete agent execution trace as JSONL.

    The dashboard consumes:
        data/agent_execution_traces.jsonl

    One execution is stored as one JSON object per line.
    """

    data_directory = (
        PROJECT_ROOT
        / "data"
    )

    data_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    trace_path = (
        data_directory
        / "agent_execution_traces.jsonl"
    )

    with open(
        trace_path,
        "a",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            default=str,
        )

        file.write("\n")

    return trace_path


# =========================================================
# MAIN DEMO
# =========================================================

if __name__ == "__main__":

    print()

    print(
        "=" * 70
    )

    print(
        "REVENUE RECOVERY AGENT"
    )

    print(
        "=" * 70
    )

    try:

        # -------------------------------------------------
        # Initialize
        # -------------------------------------------------

        agent = RevenueRecoveryAgent(
            seed=42
        )

        # -------------------------------------------------
        # Create demo data
        # -------------------------------------------------

        customer = (
            create_demo_customer()
        )

        payment = (
            create_demo_payment()
        )

        recovery_event = (
            create_demo_recovery_event()
        )

        # -------------------------------------------------
        # Run complete lifecycle
        # -------------------------------------------------

        result = agent.run(
            recovery_event=(
                recovery_event
            ),

            customer=customer,

            payment=payment,

            verbose=True,
        )

        # -------------------------------------------------
        # Final output
        # -------------------------------------------------

        print()

        print(
            "=" * 70
        )

        print(
            "AGENT RUN COMPLETE"
        )

        print(
            "=" * 70
        )

        print(
            f"Run ID: "
            f"{result['agent_run_id']}"
        )

        print(
            f"Selected action: "
            f"{result['selected_action']}"
        )

        print(
            f"Final outcome: "
            f"{result['final_outcome']}"
        )

        print(
            f"Recovered amount: "
            f"₹{result['recovered_amount']:,.2f}"
        )

        print()

        print(
            "Agent lifecycle:"
        )

        print(
            "DETECT → UNDERSTAND → PREDICT → "
            "DECIDE → ACT → VERIFY → LEARN"
        )

        if result.get(
            "requires_human_intervention"
        ):

            print()

            print(
                "Human intervention required: YES"
            )

        # -------------------------------------------------
        # Save execution trace
        # -------------------------------------------------

        trace_path = (
            save_execution_trace(
                result
            )
        )

        print()

        print(
            "Execution trace appended to:"
        )

        print(
            trace_path
        )

        print()

        print(
            "Revenue Recovery Agent "
            "test complete."
        )

    except Exception as exc:

        print()

        print(
            "=" * 70
        )

        print(
            "AGENT EXECUTION FAILED"
        )

        print(
            "=" * 70
        )

        print(
            f"{type(exc).__name__}: "
            f"{exc}"
        )

        raise