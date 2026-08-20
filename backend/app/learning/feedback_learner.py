from pathlib import Path
from datetime import datetime, timezone
import json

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

OUTCOMES = [
    "recovered",
    "failed",
    "pending",
]


# =========================================================
# Feedback Learner
# =========================================================

class FeedbackLearner:
    """
    Learns from observed recovery outcomes.

    This component does NOT directly modify the production
    ML model.

    It converts observed outcomes into measurable feedback
    that can later be used for:

        - model retraining
        - policy improvement
        - action calibration
        - monitoring
        - agent analysis
    """

    def __init__(
        self,
        feedback_path: str | Path | None = None,
    ):
        # -------------------------------------------------
        # Project root
        # -------------------------------------------------

        self.project_root = (
            Path(__file__)
            .resolve()
            .parents[3]
        )

        # -------------------------------------------------
        # Feedback file
        # -------------------------------------------------

        if feedback_path is None:

            feedback_path = (
                self.project_root
                / "data"
                / "recovery_feedback.jsonl"
            )

        self.feedback_path = Path(
            feedback_path
        )

    # =====================================================
    # Load Feedback
    # =====================================================

    def load_feedback(self) -> pd.DataFrame:
        """
        Load observed recovery feedback.

        Returns an empty DataFrame if there is no feedback
        yet.
        """

        if not self.feedback_path.exists():

            return pd.DataFrame()

        records = []

        with open(
            self.feedback_path,
            "r",
            encoding="utf-8",
        ) as file:

            for line_number, line in enumerate(
                file,
                start=1,
            ):

                line = line.strip()

                if not line:
                    continue

                try:

                    record = json.loads(
                        line
                    )

                    records.append(
                        record
                    )

                except json.JSONDecodeError as exc:

                    print(
                        f"Warning: skipping invalid "
                        f"feedback line {line_number}: "
                        f"{exc}"
                    )

        if not records:

            return pd.DataFrame()

        df = pd.DataFrame(
            records
        )

        return df

    # =====================================================
    # Validate Feedback
    # =====================================================

    def validate_feedback(
        self,
        df: pd.DataFrame,
    ) -> dict:
        """
        Validate feedback records.
        """

        required_columns = [
            "feedback_id",
            "recovery_event_id",
            "payment_id",
            "customer_id",
            "action",
            "outcome",
            "recovered_amount",
            "currency",
            "observed_at",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        invalid_actions = []

        if "action" in df.columns:

            invalid_actions = sorted(
                set(
                    df["action"].dropna()
                )
                - set(ACTIONS)
            )

        invalid_outcomes = []

        if "outcome" in df.columns:

            invalid_outcomes = sorted(
                set(
                    df["outcome"].dropna()
                )
                - set(OUTCOMES)
            )

        duplicate_feedback_ids = 0

        if "feedback_id" in df.columns:

            duplicate_feedback_ids = int(
                df[
                    "feedback_id"
                ].duplicated().sum()
            )

        return {
            "valid": (
                len(missing_columns) == 0
                and len(invalid_actions) == 0
                and len(invalid_outcomes) == 0
                and duplicate_feedback_ids == 0
            ),

            "rows": int(
                len(df)
            ),

            "missing_columns": (
                missing_columns
            ),

            "invalid_actions": (
                invalid_actions
            ),

            "invalid_outcomes": (
                invalid_outcomes
            ),

            "duplicate_feedback_ids": (
                duplicate_feedback_ids
            ),
        }

    # =====================================================
    # Basic Statistics
    # =====================================================

    def calculate_basic_statistics(
        self,
        df: pd.DataFrame,
    ) -> dict:
        """
        Calculate overall recovery statistics.
        """

        if df.empty:

            return {
                "total_observations": 0,
                "total_recovered": 0,
                "total_failed": 0,
                "total_pending": 0,
                "total_recovered_amount": 0.0,
                "recovery_rate": 0.0,
            }

        total = len(df)

        recovered = int(
            (
                df["outcome"]
                == "recovered"
            ).sum()
        )

        failed = int(
            (
                df["outcome"]
                == "failed"
            ).sum()
        )

        pending = int(
            (
                df["outcome"]
                == "pending"
            ).sum()
        )

        recovered_amount = float(
            pd.to_numeric(
                df[
                    "recovered_amount"
                ],
                errors="coerce",
            )
            .fillna(0)
            .sum()
        )

        recovery_rate = (
            recovered / total
            if total > 0
            else 0.0
        )

        return {
            "total_observations": int(
                total
            ),

            "total_recovered": recovered,

            "total_failed": failed,

            "total_pending": pending,

            "total_recovered_amount": (
                recovered_amount
            ),

            "recovery_rate": float(
                recovery_rate
            ),
        }

    # =====================================================
    # Action Performance
    # =====================================================

    def calculate_action_performance(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Calculate recovery performance by action.
        """

        if df.empty:

            return pd.DataFrame()

        working = df.copy()

        working[
            "is_recovered"
        ] = (
            working[
                "outcome"
            ]
            == "recovered"
        )

        working[
            "recovered_amount"
        ] = pd.to_numeric(
            working[
                "recovered_amount"
            ],
            errors="coerce",
        ).fillna(0)

        performance = (
            working
            .groupby("action")
            .agg(
                observations=(
                    "feedback_id",
                    "count",
                ),

                recovered=(
                    "is_recovered",
                    "sum",
                ),

                recovered_amount=(
                    "recovered_amount",
                    "sum",
                ),
            )
        )

        performance[
            "recovery_rate"
        ] = (
            performance[
                "recovered"
            ]
            / performance[
                "observations"
            ]
        )

        performance[
            "average_recovered_amount"
        ] = (
            performance[
                "recovered_amount"
            ]
            / performance[
                "observations"
            ]
        )

        performance = (
            performance
            .sort_values(
                "recovery_rate",
                ascending=False,
            )
        )

        return performance

    # =====================================================
    # Outcome Distribution
    # =====================================================

    def calculate_outcome_distribution(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Calculate observed outcome distribution.
        """

        if df.empty:

            return pd.DataFrame()

        distribution = (
            df[
                "outcome"
            ]
            .value_counts()
            .to_frame(
                "count"
            )
        )

        distribution[
            "percentage"
        ] = (
            distribution[
                "count"
            ]
            / len(df)
            * 100
        )

        return distribution

    # =====================================================
    # Failure Category Analysis
    # =====================================================

    def calculate_failure_category_performance(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Calculate performance by failure category.

        The feedback file itself may not contain failure
        category. This method therefore only runs when the
        field exists.
        """

        if (
            df.empty
            or "failure_category"
            not in df.columns
        ):

            return pd.DataFrame()

        working = df.copy()

        working[
            "is_recovered"
        ] = (
            working[
                "outcome"
            ]
            == "recovered"
        )

        working[
            "recovered_amount"
        ] = pd.to_numeric(
            working[
                "recovered_amount"
            ],
            errors="coerce",
        ).fillna(0)

        analysis = (
            working
            .groupby(
                "failure_category"
            )
            .agg(
                observations=(
                    "feedback_id",
                    "count",
                ),

                recovered=(
                    "is_recovered",
                    "sum",
                ),

                recovered_amount=(
                    "recovered_amount",
                    "sum",
                ),
            )
        )

        analysis[
            "recovery_rate"
        ] = (
            analysis[
                "recovered"
            ]
            / analysis[
                "observations"
            ]
        )

        return analysis

    # =====================================================
    # Customer Profile Analysis
    # =====================================================

    def calculate_customer_profile_performance(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Calculate performance by customer profile.

        Runs only if customer_profile exists in feedback.
        """

        if (
            df.empty
            or "customer_profile"
            not in df.columns
        ):

            return pd.DataFrame()

        working = df.copy()

        working[
            "is_recovered"
        ] = (
            working[
                "outcome"
            ]
            == "recovered"
        )

        working[
            "recovered_amount"
        ] = pd.to_numeric(
            working[
                "recovered_amount"
            ],
            errors="coerce",
        ).fillna(0)

        analysis = (
            working
            .groupby(
                "customer_profile"
            )
            .agg(
                observations=(
                    "feedback_id",
                    "count",
                ),

                recovered=(
                    "is_recovered",
                    "sum",
                ),

                recovered_amount=(
                    "recovered_amount",
                    "sum",
                ),
            )
        )

        analysis[
            "recovery_rate"
        ] = (
            analysis[
                "recovered"
            ]
            / analysis[
                "observations"
            ]
        )

        return analysis

    # =====================================================
    # Action × Outcome Matrix
    # =====================================================

    def calculate_action_outcome_matrix(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create action × outcome matrix.
        """

        if df.empty:

            return pd.DataFrame()

        matrix = pd.crosstab(
            df["action"],
            df["outcome"],
        )

        for outcome in OUTCOMES:

            if outcome not in matrix.columns:

                matrix[
                    outcome
                ] = 0

        matrix = matrix[
            OUTCOMES
        ]

        matrix[
            "total"
        ] = matrix.sum(
            axis=1
        )

        matrix[
            "recovery_rate"
        ] = (
            matrix[
                "recovered"
            ]
            / matrix[
                "total"
            ]
        )

        return matrix

    # =====================================================
    # Best Observed Action
    # =====================================================

    def identify_best_observed_action(
        self,
        action_performance: pd.DataFrame,
    ) -> dict | None:
        """
        Identify the action with the highest observed
        recovery rate.
        """

        if action_performance.empty:

            return None

        best_action = (
            action_performance[
                "recovery_rate"
            ]
            .idxmax()
        )

        best_row = (
            action_performance.loc[
                best_action
            ]
        )

        return {
            "action": best_action,

            "recovery_rate": float(
                best_row[
                    "recovery_rate"
                ]
            ),

            "observations": int(
                best_row[
                    "observations"
                ]
            ),

            "recovered_amount": float(
                best_row[
                    "recovered_amount"
                ]
            ),
        }

    # =====================================================
    # Learning Signals
    # =====================================================

    def generate_learning_signals(
        self,
        df: pd.DataFrame,
    ) -> list[dict]:
        """
        Generate useful signals for future model/policy
        improvement.

        This does NOT change the production model.
        """

        if df.empty:

            return []

        signals = []

        action_performance = (
            self.calculate_action_performance(
                df
            )
        )

        if action_performance.empty:

            return signals

        # -------------------------------------------------
        # Best observed action.
        # -------------------------------------------------

        best_action = (
            self.identify_best_observed_action(
                action_performance
            )
        )

        if best_action:

            signals.append(
                {
                    "signal_type": (
                        "best_observed_action"
                    ),

                    "action": (
                        best_action[
                            "action"
                        ]
                    ),

                    "recovery_rate": (
                        best_action[
                            "recovery_rate"
                        ]
                    ),

                    "observations": (
                        best_action[
                            "observations"
                        ]
                    ),

                    "recommendation": (
                        "Consider this action "
                        "as a strong candidate "
                        "during future policy "
                        "calibration."
                    ),
                }
            )

        # -------------------------------------------------
        # Weak actions.
        # -------------------------------------------------

        for action, row in (
            action_performance.iterrows()
        ):

            observations = int(
                row[
                    "observations"
                ]
            )

            recovery_rate = float(
                row[
                    "recovery_rate"
                ]
            )

            # Require enough observations before
            # generating a warning.
            if (
                observations >= 20
                and recovery_rate < 0.30
            ):

                signals.append(
                    {
                        "signal_type": (
                            "weak_action"
                        ),

                        "action": action,

                        "recovery_rate": (
                            recovery_rate
                        ),

                        "observations": (
                            observations
                        ),

                        "recommendation": (
                            "Review whether "
                            "this action should "
                            "receive lower "
                            "policy priority."
                        ),
                    }
                )

        # -------------------------------------------------
        # Pending outcomes.
        # -------------------------------------------------

        pending_count = int(
            (
                df[
                    "outcome"
                ]
                == "pending"
            ).sum()
        )

        if pending_count > 0:

            signals.append(
                {
                    "signal_type": (
                        "pending_outcomes"
                    ),

                    "count": pending_count,

                    "recommendation": (
                        "Pending actions "
                        "require a later "
                        "verification cycle."
                    ),
                }
            )

        return signals

    # =====================================================
    # Generate Report
    # =====================================================

    def generate_report(
        self,
        df: pd.DataFrame,
    ) -> dict:
        """
        Generate the complete learning report.
        """

        validation = (
            self.validate_feedback(
                df
            )
        )

        statistics = (
            self.calculate_basic_statistics(
                df
            )
        )

        action_performance = (
            self.calculate_action_performance(
                df
            )
        )

        outcome_distribution = (
            self.calculate_outcome_distribution(
                df
            )
        )

        action_outcome_matrix = (
            self.calculate_action_outcome_matrix(
                df
            )
        )

        failure_category = (
            self.calculate_failure_category_performance(
                df
            )
        )

        customer_profile = (
            self.calculate_customer_profile_performance(
                df
            )
        )

        learning_signals = (
            self.generate_learning_signals(
                df
            )
        )

        best_action = (
            self.identify_best_observed_action(
                action_performance
            )
        )

        return {
            "generated_at": (
                datetime.now(
                    timezone.utc
                ).isoformat()
            ),

            "feedback_file": str(
                self.feedback_path
            ),

            "validation": validation,

            "statistics": statistics,

            "best_observed_action": (
                best_action
            ),

            "learning_signals": (
                learning_signals
            ),

            "action_performance": (
                action_performance
                .reset_index()
                .to_dict(
                    orient="records"
                )
                if not action_performance.empty
                else []
            ),

            "outcome_distribution": (
                outcome_distribution
                .reset_index()
                .to_dict(
                    orient="records"
                )
                if not outcome_distribution.empty
                else []
            ),

            "action_outcome_matrix": (
                action_outcome_matrix
                .reset_index()
                .to_dict(
                    orient="records"
                )
                if not action_outcome_matrix.empty
                else []
            ),

            "failure_category_performance": (
                failure_category
                .reset_index()
                .to_dict(
                    orient="records"
                )
                if not failure_category.empty
                else []
            ),

            "customer_profile_performance": (
                customer_profile
                .reset_index()
                .to_dict(
                    orient="records"
                )
                if not customer_profile.empty
                else []
            ),
        }

    # =====================================================
    # Save Report
    # =====================================================

    def save_report(
        self,
        report: dict,
        output_path: str | Path | None = None,
    ):
        """
        Save learning report to JSON.
        """

        if output_path is None:

            output_path = (
                self.project_root
                / "data"
                / "learning_report.json"
            )

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                default=str,
            )

        return output_path


# =========================================================
# Formatting Helpers
# =========================================================

def format_inr(
    value: float,
) -> str:
    """
    Format value as INR.
    """

    return (
        f"₹{value:,.2f}"
    )


# =========================================================
# Demo
# =========================================================

if __name__ == "__main__":

    print(
        "Loading recovery feedback..."
    )

    learner = FeedbackLearner()

    df = learner.load_feedback()

    if df.empty:

        print()
        print(
            "No recovery feedback found."
        )

        print(
            "Run the outcome simulator first."
        )

        raise SystemExit(0)

    print(
        f"Loaded "
        f"{len(df):,} feedback observations."
    )

    # -----------------------------------------------------
    # Validation
    # -----------------------------------------------------

    print()
    print(
        "Validating feedback..."
    )

    validation = (
        learner.validate_feedback(
            df
        )
    )

    print(
        f"Validation status: "
        f"{'PASS' if validation['valid'] else 'FAIL'}"
    )

    if not validation["valid"]:

        print(
            json.dumps(
                validation,
                indent=4,
            )
        )

        raise SystemExit(1)

    # -----------------------------------------------------
    # Overall statistics
    # -----------------------------------------------------

    statistics = (
        learner.calculate_basic_statistics(
            df
        )
    )

    print()
    print(
        "=" * 70
    )

    print(
        "RECOVERY LEARNING SUMMARY"
    )

    print(
        "=" * 70
    )

    print(
        f"Total observations: "
        f"{statistics['total_observations']:,}"
    )

    print(
        f"Recovered: "
        f"{statistics['total_recovered']:,}"
    )

    print(
        f"Failed: "
        f"{statistics['total_failed']:,}"
    )

    print(
        f"Pending: "
        f"{statistics['total_pending']:,}"
    )

    print(
        f"Observed recovery rate: "
        f"{statistics['recovery_rate']:.2%}"
    )

    print(
        f"Recovered revenue: "
        f"{format_inr(statistics['total_recovered_amount'])}"
    )

    # -----------------------------------------------------
    # Action performance
    # -----------------------------------------------------

    print()
    print(
        "ACTION PERFORMANCE"
    )

    print(
        "-" * 70
    )

    action_performance = (
        learner.calculate_action_performance(
            df
        )
    )

    if action_performance.empty:

        print(
            "No action data available."
        )

    else:

        display = (
            action_performance.copy()
        )

        display[
            "recovery_rate"
        ] = (
            display[
                "recovery_rate"
            ]
            * 100
        ).round(2)

        display[
            "average_recovered_amount"
        ] = display[
            "average_recovered_amount"
        ].round(2)

        print(
            display.to_string()
        )

    # -----------------------------------------------------
    # Outcome distribution
    # -----------------------------------------------------

    print()
    print(
        "OUTCOME DISTRIBUTION"
    )

    print(
        "-" * 70
    )

    distribution = (
        learner.calculate_outcome_distribution(
            df
        )
    )

    if not distribution.empty:

        print(
            distribution.round(2)
        )

    # -----------------------------------------------------
    # Action × Outcome
    # -----------------------------------------------------

    print()
    print(
        "ACTION × OUTCOME"
    )

    print(
        "-" * 70
    )

    matrix = (
        learner.calculate_action_outcome_matrix(
            df
        )
    )

    if not matrix.empty:

        print(
            matrix.round(4)
        )

    # -----------------------------------------------------
    # Best observed action
    # -----------------------------------------------------

    best_action = (
        learner.identify_best_observed_action(
            action_performance
        )
    )

    print()
    print(
        "BEST OBSERVED ACTION"
    )

    print(
        "-" * 70
    )

    if best_action:

        print(
            f"Action: "
            f"{best_action['action']}"
        )

        print(
            f"Recovery rate: "
            f"{best_action['recovery_rate']:.2%}"
        )

        print(
            f"Observations: "
            f"{best_action['observations']:,}"
        )

        print(
            f"Recovered revenue: "
            f"{format_inr(best_action['recovered_amount'])}"
        )

    # -----------------------------------------------------
    # Learning signals
    # -----------------------------------------------------

    print()
    print(
        "LEARNING SIGNALS"
    )

    print(
        "-" * 70
    )

    learning_signals = (
        learner.generate_learning_signals(
            df
        )
    )

    if not learning_signals:

        print(
            "No learning signals generated."
        )

    else:

        for signal in learning_signals:

            print(
                json.dumps(
                    signal,
                    indent=2,
                )
            )

    # -----------------------------------------------------
    # Generate complete report
    # -----------------------------------------------------

    report = (
        learner.generate_report(
            df
        )
    )

    report_path = (
        learner.save_report(
            report
        )
    )

    print()
    print(
        "Learning report saved to:"
    )

    print(
        report_path
    )

    print()
    print(
        "Feedback learning analysis complete."
    )