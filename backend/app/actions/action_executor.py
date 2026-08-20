from pathlib import Path
from datetime import datetime, timedelta, timezone
import json
import uuid


# =========================================================
# Configuration
# =========================================================

SUPPORTED_ACTIONS = {
    "retry_now",
    "retry_later",
    "create_payment_link",
    "send_payment_link",
    "send_reminder",
}


RETRY_ACTIONS = {
    "retry_now",
    "retry_later",
}


CUSTOMER_ACTIONS = {
    "create_payment_link",
    "send_payment_link",
    "send_reminder",
}


MAX_RETRY_ATTEMPTS = 2


# =========================================================
# Action Executor
# =========================================================

class ActionExecutor:
    """
    Simulated payment recovery action executor.

    This layer represents the boundary between the AI
    decision system and external payment infrastructure.

    No real payment is processed.

    Every action receives:

        action_id
        recovery_event_id
        payment_id
        customer_id
        action
        status
        timestamp
        metadata

    The executor is intentionally idempotent so the same
    recovery action cannot accidentally be executed twice.
    """

    def __init__(
        self,
        audit_log_path: str | Path | None = None,
    ):
        # -------------------------------------------------
        # In-memory execution state.
        # -------------------------------------------------

        self.executions = {}

        self.payment_links = {}

        self.scheduled_retries = {}

        # -------------------------------------------------
        # Audit log.
        # -------------------------------------------------

        if audit_log_path is None:

            project_root = (
                Path(__file__)
                .resolve()
                .parents[3]
            )

            audit_log_path = (
                project_root
                / "data"
                / "action_audit_log.jsonl"
            )

        self.audit_log_path = Path(
            audit_log_path
        )

        self.audit_log_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    # =====================================================
    # Utilities
    # =====================================================

    def _timestamp(self) -> str:
        """
        Return UTC timestamp.
        """

        return datetime.now(timezone.utc).isoformat()

    def _generate_action_id(self) -> str:
        """
        Generate unique action ID.
        """

        return (
            "ACT_"
            + uuid.uuid4().hex[:12].upper()
        )

    def _write_audit_log(
        self,
        record: dict,
    ):
        """
        Append execution record to JSONL audit log.
        """

        with open(
            self.audit_log_path,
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
    # Idempotency
    # =====================================================

    def _find_existing_execution(
        self,
        recovery_event_id: str,
        action: str,
    ):
        """
        Find an existing execution for the same recovery
        event and action.

        This prevents duplicate actions.
        """

        key = (
            recovery_event_id,
            action,
        )

        return self.executions.get(
            key
        )

    # =====================================================
    # Validation
    # =====================================================

    def _validate_action(
        self,
        action: str,
    ):
        """
        Validate supported action.
        """

        if action not in SUPPORTED_ACTIONS:

            raise ValueError(
                f"Unsupported recovery action: "
                f"{action}"
            )

    # =====================================================
    # Base Execution Record
    # =====================================================

    def _create_execution_record(
        self,
        action: str,
        recovery_event: dict,
        payment: dict,
        customer: dict,
    ) -> dict:
        """
        Create common execution metadata.
        """

        return {
            "action_id": (
                self._generate_action_id()
            ),

            "recovery_event_id": str(
                recovery_event[
                    "recovery_event_id"
                ]
            ),

            "payment_id": str(
                payment[
                    "payment_id"
                ]
            ),

            "customer_id": str(
                customer[
                    "customer_id"
                ]
            ),

            "action": action,

            "status": "created",

            "created_at": (
                self._timestamp()
            ),

            "executed_at": None,

            "metadata": {},
        }

    # =====================================================
    # Retry Now
    # =====================================================

    def retry_now(
        self,
        recovery_event: dict,
        payment: dict,
        customer: dict,
    ) -> dict:
        """
        Simulate an immediate payment retry.
        """

        action = "retry_now"

        self._validate_action(
            action
        )

        # -------------------------------------------------
        # Idempotency.
        # -------------------------------------------------

        existing = (
            self._find_existing_execution(
                recovery_event[
                    "recovery_event_id"
                ],
                action,
            )
        )

        if existing:

            return {
                **existing,
                "idempotent_replay": True,
            }

        # -------------------------------------------------
        # Retry validation.
        # -------------------------------------------------

        attempt_number = int(
            payment.get(
                "attempt_number",
                1,
            )
        )

        if attempt_number >= (
            MAX_RETRY_ATTEMPTS
        ):

            raise RuntimeError(
                "Maximum retry attempts reached."
            )

        # -------------------------------------------------
        # Create execution.
        # -------------------------------------------------

        record = (
            self._create_execution_record(
                action=action,
                recovery_event=recovery_event,
                payment=payment,
                customer=customer,
            )
        )

        record[
            "status"
        ] = "executed"

        record[
            "executed_at"
        ] = self._timestamp()

        record[
            "metadata"
        ] = {
            "retry_attempt": (
                attempt_number + 1
            ),

            "execution_mode": (
                "simulated"
            ),
        }

        # -------------------------------------------------
        # Store.
        # -------------------------------------------------

        key = (
            recovery_event[
                "recovery_event_id"
            ],
            action,
        )

        self.executions[
            key
        ] = record

        self._write_audit_log(
            record
        )

        return record

    # =====================================================
    # Retry Later
    # =====================================================

    def retry_later(
        self,
        recovery_event: dict,
        payment: dict,
        customer: dict,
    ) -> dict:
        """
        Schedule a simulated retry.

        No real scheduler is triggered.
        """

        action = "retry_later"

        self._validate_action(
            action
        )

        # -------------------------------------------------
        # Idempotency.
        # -------------------------------------------------

        existing = (
            self._find_existing_execution(
                recovery_event[
                    "recovery_event_id"
                ],
                action,
            )
        )

        if existing:

            return {
                **existing,
                "idempotent_replay": True,
            }

        # -------------------------------------------------
        # Validate attempts.
        # -------------------------------------------------

        attempt_number = int(
            payment.get(
                "attempt_number",
                1,
            )
        )

        if attempt_number >= (
            MAX_RETRY_ATTEMPTS
        ):

            raise RuntimeError(
                "Maximum retry attempts reached."
            )

        # -------------------------------------------------
        # Calculate scheduled time.
        # -------------------------------------------------

        retry_hours = min(
            24,
            int(
                recovery_event.get(
                    "recovery_window_hours",
                    24,
                )
            ),
        )

        scheduled_for = (
            datetime.now(timezone.utc)
            + timedelta(
                hours=retry_hours
            )
        )

        # -------------------------------------------------
        # Create execution.
        # -------------------------------------------------

        record = (
            self._create_execution_record(
                action=action,
                recovery_event=recovery_event,
                payment=payment,
                customer=customer,
            )
        )

        record[
            "status"
        ] = "scheduled"

        record[
            "executed_at"
        ] = self._timestamp()

        record[
            "metadata"
        ] = {
            "scheduled_for": (
                scheduled_for.isoformat()
            ),

            "retry_attempt": (
                attempt_number + 1
            ),

            "execution_mode": (
                "simulated"
            ),
        }

        # -------------------------------------------------
        # Store.
        # -------------------------------------------------

        key = (
            recovery_event[
                "recovery_event_id"
            ],
            action,
        )

        self.executions[
            key
        ] = record

        self.scheduled_retries[
            recovery_event[
                "recovery_event_id"
            ]
        ] = record

        self._write_audit_log(
            record
        )

        return record

    # =====================================================
    # Create Payment Link
    # =====================================================

    def create_payment_link(
        self,
        recovery_event: dict,
        payment: dict,
        customer: dict,
    ) -> dict:
        """
        Create a simulated payment link.
        """

        action = (
            "create_payment_link"
        )

        self._validate_action(
            action
        )

        # -------------------------------------------------
        # Idempotency.
        # -------------------------------------------------

        existing = (
            self._find_existing_execution(
                recovery_event[
                    "recovery_event_id"
                ],
                action,
            )
        )

        if existing:

            return {
                **existing,
                "idempotent_replay": True,
            }

        # -------------------------------------------------
        # Create link.
        # -------------------------------------------------

        link_id = (
            "plink_"
            + uuid.uuid4().hex[:12]
        )

        payment_link = (
            "https://pay.example/"
            + link_id
        )

        # -------------------------------------------------
        # Execution record.
        # -------------------------------------------------

        record = (
            self._create_execution_record(
                action=action,
                recovery_event=recovery_event,
                payment=payment,
                customer=customer,
            )
        )

        record[
            "status"
        ] = "executed"

        record[
            "executed_at"
        ] = self._timestamp()

        record[
            "metadata"
        ] = {
            "link_id": link_id,

            "payment_link": (
                payment_link
            ),

            "amount": float(
                payment[
                    "amount"
                ]
            ),

            "currency": payment.get(
                "currency",
                "INR",
            ),

            "execution_mode": (
                "simulated"
            ),
        }

        # -------------------------------------------------
        # Store.
        # -------------------------------------------------

        key = (
            recovery_event[
                "recovery_event_id"
            ],
            action,
        )

        self.executions[
            key
        ] = record

        self.payment_links[
            recovery_event[
                "recovery_event_id"
            ]
        ] = record

        self._write_audit_log(
            record
        )

        return record

    # =====================================================
    # Send Payment Link
    # =====================================================

    def send_payment_link(
        self,
        recovery_event: dict,
        payment: dict,
        customer: dict,
        payment_link: str | None = None,
    ) -> dict:
        """
        Simulate sending a payment link to the customer.
        """

        action = (
            "send_payment_link"
        )

        self._validate_action(
            action
        )

        # -------------------------------------------------
        # Idempotency.
        # -------------------------------------------------

        existing = (
            self._find_existing_execution(
                recovery_event[
                    "recovery_event_id"
                ],
                action,
            )
        )

        if existing:

            return {
                **existing,
                "idempotent_replay": True,
            }

        # -------------------------------------------------
        # If no link supplied, create a simulated one.
        # -------------------------------------------------

        if payment_link is None:

            payment_link = (
                "https://pay.example/"
                + uuid.uuid4().hex[:12]
            )

        # -------------------------------------------------
        # Create record.
        # -------------------------------------------------

        record = (
            self._create_execution_record(
                action=action,
                recovery_event=recovery_event,
                payment=payment,
                customer=customer,
            )
        )

        record[
            "status"
        ] = "executed"

        record[
            "executed_at"
        ] = self._timestamp()

        record[
            "metadata"
        ] = {
            "payment_link": (
                payment_link
            ),

            "delivery_channel": (
                "simulated_notification"
            ),

            "execution_mode": (
                "simulated"
            ),
        }

        # -------------------------------------------------
        # Store.
        # -------------------------------------------------

        key = (
            recovery_event[
                "recovery_event_id"
            ],
            action,
        )

        self.executions[
            key
        ] = record

        self._write_audit_log(
            record
        )

        return record

    # =====================================================
    # Send Reminder
    # =====================================================

    def send_reminder(
        self,
        recovery_event: dict,
        payment: dict,
        customer: dict,
    ) -> dict:
        """
        Simulate sending a recovery reminder.
        """

        action = "send_reminder"

        self._validate_action(
            action
        )

        # -------------------------------------------------
        # Idempotency.
        # -------------------------------------------------

        existing = (
            self._find_existing_execution(
                recovery_event[
                    "recovery_event_id"
                ],
                action,
            )
        )

        if existing:

            return {
                **existing,
                "idempotent_replay": True,
            }

        # -------------------------------------------------
        # Create record.
        # -------------------------------------------------

        record = (
            self._create_execution_record(
                action=action,
                recovery_event=recovery_event,
                payment=payment,
                customer=customer,
            )
        )

        record[
            "status"
        ] = "executed"

        record[
            "executed_at"
        ] = self._timestamp()

        record[
            "metadata"
        ] = {
            "delivery_channel": (
                "simulated_notification"
            ),

            "execution_mode": (
                "simulated"
            ),
        }

        # -------------------------------------------------
        # Store.
        # -------------------------------------------------

        key = (
            recovery_event[
                "recovery_event_id"
            ],
            action,
        )

        self.executions[
            key
        ] = record

        self._write_audit_log(
            record
        )

        return record

    # =====================================================
    # Generic Execute
    # =====================================================

    def execute(
        self,
        action: str,
        recovery_event: dict,
        payment: dict,
        customer: dict,
    ) -> dict:
        """
        Execute a recovery action by name.
        """

        self._validate_action(
            action
        )

        if action == "retry_now":

            return self.retry_now(
                recovery_event=recovery_event,
                payment=payment,
                customer=customer,
            )

        if action == "retry_later":

            return self.retry_later(
                recovery_event=recovery_event,
                payment=payment,
                customer=customer,
            )

        if action == "create_payment_link":

            return self.create_payment_link(
                recovery_event=recovery_event,
                payment=payment,
                customer=customer,
            )

        if action == "send_payment_link":

            return self.send_payment_link(
                recovery_event=recovery_event,
                payment=payment,
                customer=customer,
            )

        if action == "send_reminder":

            return self.send_reminder(
                recovery_event=recovery_event,
                payment=payment,
                customer=customer,
            )

        raise ValueError(
            f"Unsupported action: "
            f"{action}"
        )

    # =====================================================
    # Execution History
    # =====================================================

    def get_execution(
        self,
        recovery_event_id: str,
        action: str,
    ):
        """
        Retrieve an existing execution.
        """

        return self.executions.get(
            (
                recovery_event_id,
                action,
            )
        )

    def get_all_executions(self):
        """
        Return all executions.
        """

        return list(
            self.executions.values()
        )


# =========================================================
# Demo
# =========================================================

if __name__ == "__main__":

    print(
        "Testing Action Executor..."
    )

    # -----------------------------------------------------
    # Example data.
    # -----------------------------------------------------

    customer = {
        "customer_id": "CUST_DEMO_001",
        "customer_profile": "high_value",
        "consent_status": True,
    }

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
    }

    recovery_event = {
        "recovery_event_id": "REV_DEMO_001",
        "payment_id": "PAY_DEMO_001",
        "customer_id": "CUST_DEMO_001",
        "recovery_window_hours": 48,
    }

    # -----------------------------------------------------
    # Create executor.
    # -----------------------------------------------------

    executor = ActionExecutor()

    # -----------------------------------------------------
    # Execute payment link creation.
    # -----------------------------------------------------

    result = executor.execute(
        action="create_payment_link",
        recovery_event=recovery_event,
        payment=payment,
        customer=customer,
    )

    print()
    print(
        "=" * 70
    )

    print(
        "ACTION EXECUTION RESULT"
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
    # Test idempotency.
    # -----------------------------------------------------

    print()
    print(
        "Testing idempotency..."
    )

    second_result = executor.execute(
        action="create_payment_link",
        recovery_event=recovery_event,
        payment=payment,
        customer=customer,
    )

    print(
        f"Same action ID: "
        f"{result['action_id'] == second_result['action_id']}"
    )

    print(
        f"Idempotent replay: "
        f"{second_result.get('idempotent_replay', False)}"
    )

    # -----------------------------------------------------
    # Display audit information.
    # -----------------------------------------------------

    print()
    print(
        f"Audit log:"
    )

    print(
        executor.audit_log_path
    )

    print()
    print(
        "Action executor test complete."
    )