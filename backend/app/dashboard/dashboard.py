from pathlib import Path
import json

import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"

BATCH_RESULTS_FILE = DATA_DIR / "agent_batch_results.csv"
SEGMENT_RESULTS_FILE = DATA_DIR / "segment_evaluation_results.csv"
POLICY_METRICS_FILE = DATA_DIR / "policy_evaluation_metrics.json"
SEGMENT_METRICS_FILE = DATA_DIR / "segment_evaluation_metrics.json"
LEARNING_REPORT_FILE = DATA_DIR / "learning_report.json"
EXECUTION_TRACES_FILE = DATA_DIR / "agent_execution_traces.jsonl"


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Revenue Recovery AI",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLE
# ============================================================

st.markdown(
    """
    <style>
    /* =====================================================
       THEME-SAFE DASHBOARD STYLES
       Uses Streamlit's theme variables so light/dark mode
       remains readable.
       ===================================================== */

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    [data-testid="stSidebar"] {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
    }

    [data-testid="stSidebar"] * {
        color: var(--text-color);
    }

    .dashboard-title {
        font-size: 42px;
        font-weight: 750;
        color: var(--text-color);
        letter-spacing: -1.5px;
        margin-bottom: 5px;
    }

    .dashboard-subtitle {
        color: var(--text-color);
        opacity: 0.68;
        font-size: 16px;
        margin-bottom: 30px;
    }

    .section-title {
        font-size: 25px;
        font-weight: 700;
        color: var(--text-color);
        margin-top: 30px;
        margin-bottom: 15px;
    }

    .insight-box {
        padding: 18px;
        border: 1px solid var(--border-color);
        border-radius: 12px;
        background: var(--secondary-background-color);
        color: var(--text-color);
        margin-bottom: 12px;
    }

    .insight-title {
        font-size: 15px;
        font-weight: 700;
        color: var(--text-color);
        margin-bottom: 5px;
    }

    .insight-text {
        font-size: 13px;
        color: var(--text-color);
        opacity: 0.72;
        line-height: 1.55;
    }

    .insight-text b {
        color: var(--text-color);
        opacity: 1;
    }

    div[data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid var(--border-color);
        border-radius: 14px;
        padding: 20px;
        box-shadow: none;
        min-height: 135px;
    }

    div[data-testid="stMetricLabel"] {
        color: var(--text-color);
        opacity: 0.68;
        font-size: 14px;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: var(--text-color);
        font-size: 30px;
        font-weight: 750;
    }

    div[data-testid="stMetricDelta"] {
        color: var(--text-color);
    }

    /* Keep normal Streamlit text theme-aware. */
    .stMarkdown,
    .stText,
    label,
    p,
    h1, h2, h3, h4, h5, h6 {
        color: var(--text-color);
    }

    /* Dataframes remain readable in both themes. */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border-color);
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
# ============================================================

def format_inr(value):
    try:
        return f"₹{float(value):,.2f}"
    except (TypeError, ValueError):
        return "₹0.00"


def format_inr_short(value):
    try:
        value = float(value)

        if abs(value) >= 1_000_000_000:
            return f"₹{value / 1_000_000_000:.2f}B"
        if abs(value) >= 1_000_000:
            return f"₹{value / 1_000_000:.2f}M"
        if abs(value) >= 1_000:
            return f"₹{value / 1_000:.2f}K"

        return f"₹{value:,.0f}"
    except (TypeError, ValueError):
        return "₹0"


def format_percent(value):
    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        return "0.00%"


def numeric(series):
    return pd.to_numeric(series, errors="coerce").fillna(0)


def load_json_file(path):
    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {}


def money_columns(df, columns):
    result = df.copy()

    for column in columns:
        if column in result.columns:
            result[column] = numeric(result[column]).map(format_inr)

    return result


def recursive_find_first(obj, keys):
    """
    Search any nested dict/list for the first non-empty value
    belonging to one of the supplied keys.
    """
    if isinstance(obj, dict):
        for key in keys:
            value = obj.get(key)
            if value not in (None, "", [], {}):
                return value

        for value in obj.values():
            found = recursive_find_first(value, keys)
            if found not in (None, "", [], {}):
                return found

    elif isinstance(obj, list):
        for item in obj:
            found = recursive_find_first(item, keys)
            if found not in (None, "", [], {}):
                return found

    return None


def recursive_find_by_identifier(obj, identifier):
    """
    Search a nested trace for a specific recovery/payment/customer ID.
    """
    if identifier in (None, ""):
        return None

    if isinstance(obj, dict):
        for value in obj.values():
            if isinstance(value, (dict, list)):
                found = recursive_find_by_identifier(value, identifier)
                if found is not None:
                    return found

            elif str(value) == str(identifier):
                return obj

    elif isinstance(obj, list):
        for item in obj:
            found = recursive_find_by_identifier(item, identifier)
            if found is not None:
                return found

    return None


def percent_value(value):
    try:
        value = float(value)
        if value <= 1:
            value *= 100
        return value
    except (TypeError, ValueError):
        return None


def percent_columns(df, columns):
    result = df.copy()

    for column in columns:
        if column in result.columns:
            result[column] = numeric(result[column]).map(format_percent)

    return result


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_batch_results():
    if not BATCH_RESULTS_FILE.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(BATCH_RESULTS_FILE)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_segment_results():
    if not SEGMENT_RESULTS_FILE.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(SEGMENT_RESULTS_FILE)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_policy_metrics():
    return load_json_file(POLICY_METRICS_FILE)


@st.cache_data
def load_segment_metrics():
    return load_json_file(SEGMENT_METRICS_FILE)


@st.cache_data
def load_learning_report():
    return load_json_file(LEARNING_REPORT_FILE)


@st.cache_data
def load_execution_traces():
    if not EXECUTION_TRACES_FILE.exists():
        return []

    traces = []

    try:
        with open(EXECUTION_TRACES_FILE, "r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue

                try:
                    traces.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except Exception:
        return []

    return traces


batch_df = load_batch_results()
segment_df = load_segment_results()
policy_metrics = load_policy_metrics()
segment_metrics = load_segment_metrics()
learning_report = load_learning_report()
execution_traces = load_execution_traces()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("## Revenue Recovery AI")
st.sidebar.caption("AI-powered payment recovery intelligence")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Recovery Performance",
        "Failure Analysis",
        "Customer Intelligence",
        "Priority Analysis",
        "AI Decisions",
        "Agent Lifecycle",
    ],
)

st.sidebar.divider()

if not batch_df.empty:
    st.sidebar.success(f"{len(batch_df):,} recovery events loaded")
else:
    st.sidebar.error("Batch results not found")

st.sidebar.caption("Reload the latest batch and evaluation results from disk.")

if st.sidebar.button("↻ Refresh Latest Data", use_container_width=True):
    st.cache_data.clear()
    st.rerun()


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="dashboard-title">Revenue Recovery AI</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="dashboard-subtitle">'
    "Intelligent recovery decisions, execution outcomes, and revenue performance."
    "</div>",
    unsafe_allow_html=True,
)


# ============================================================
# VALIDATE / NORMALIZE
# ============================================================

if batch_df.empty:
    st.error("No batch results found.")
    st.info("Run: python backend/app/agent/batch_runner.py")
    st.stop()

for column, default in {
    "amount_at_risk": 0.0,
    "recovered_amount": 0.0,
    "outcome": "unknown",
    "ai_action": "unknown",
}.items():
    if column not in batch_df.columns:
        batch_df[column] = default

batch_df["amount_at_risk"] = numeric(batch_df["amount_at_risk"])
batch_df["recovered_amount"] = numeric(batch_df["recovered_amount"])
batch_df["outcome"] = batch_df["outcome"].astype(str).str.strip().str.lower()
batch_df["ai_action"] = batch_df["ai_action"].astype(str).str.strip()


# ============================================================
# GLOBAL METRICS
# ============================================================

total_events = len(batch_df)

revenue_at_risk = batch_df["amount_at_risk"].sum()
recovered_revenue = batch_df["recovered_amount"].sum()

recovered_events = int((batch_df["outcome"] == "recovered").sum())
failed_events = int((batch_df["outcome"] == "failed").sum())
pending_events = int((batch_df["outcome"] == "pending").sum())

recovery_rate = (
    recovered_events / total_events * 100
    if total_events
    else 0
)

revenue_capture = (
    recovered_revenue / revenue_at_risk * 100
    if revenue_at_risk
    else 0
)


# ============================================================
# COMMON ACTION SUMMARY
# ============================================================

action_summary = (
    batch_df.groupby("ai_action")
    .agg(
        events=("ai_action", "size"),
        recovered_events=(
            "outcome",
            lambda x: (x == "recovered").sum(),
        ),
        revenue_at_risk=("amount_at_risk", "sum"),
        recovered_revenue=("recovered_amount", "sum"),
    )
    .reset_index()
)

if not action_summary.empty:
    action_summary["recovery_rate"] = (
        action_summary["recovered_events"]
        / action_summary["events"]
        * 100
    )

    action_summary["revenue_capture"] = (
        action_summary["recovered_revenue"]
        / action_summary["revenue_at_risk"]
        * 100
    ).fillna(0)


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown(
        '<div class="section-title">Overview</div>',
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # PRIMARY BUSINESS KPIs
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4, gap="medium")

    with c1:
        st.metric(
            "Revenue At Risk",
            format_inr_short(revenue_at_risk),
        )
        st.caption(format_inr(revenue_at_risk))

    with c2:
        st.metric(
            "Recovered Revenue",
            format_inr_short(recovered_revenue),
        )
        st.caption(format_inr(recovered_revenue))

    with c3:
        st.metric(
            "Recovery Rate",
            format_percent(recovery_rate),
        )
        st.caption(f"{recovered_events:,} recovered events")

    with c4:
        st.metric(
            "Revenue Capture",
            format_percent(revenue_capture),
        )
        st.caption("Recovered revenue / revenue at risk")

    # --------------------------------------------------------
    # EXECUTIVE PERFORMANCE
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Executive Performance</div>',
        unsafe_allow_html=True,
    )

    e1, e2, e3, e4 = st.columns(4, gap="medium")

    with e1:
        st.metric("Recovery Opportunities", f"{total_events:,}")

    with e2:
        st.metric("Recovered Events", f"{recovered_events:,}")

    with e3:
        st.metric("Failed Events", f"{failed_events:,}")

    with e4:
        st.metric("Pending Events", f"{pending_events:,}")

    # --------------------------------------------------------
    # OUTCOME CHARTS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Recovery Outcomes</div>',
        unsafe_allow_html=True,
    )

    outcome_counts = (
        batch_df["outcome"]
        .value_counts()
        .rename_axis("outcome")
        .reset_index(name="events")
    )

    chart1, chart2 = st.columns(2, gap="large")

    with chart1:
        st.subheader("Outcome Distribution")
        st.bar_chart(outcome_counts.set_index("outcome"))

    with chart2:
        st.subheader("Recovered Revenue")

        revenue_by_outcome = (
            batch_df.groupby("outcome")["recovered_amount"]
            .sum()
            .sort_values(ascending=False)
        )

        st.bar_chart(revenue_by_outcome)

    # --------------------------------------------------------
    # AI BUSINESS INSIGHTS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">AI Business Insights</div>',
        unsafe_allow_html=True,
    )

    if not action_summary.empty:

        best_action = action_summary.loc[
            action_summary["recovery_rate"].idxmax()
        ]

        highest_revenue_action = action_summary.loc[
            action_summary["recovered_revenue"].idxmax()
        ]

        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-title">
                    Best Recovery Action
                </div>
                <div class="insight-text">
                    <b>{best_action["ai_action"]}</b>
                    has the highest observed recovery rate at
                    <b>{best_action["recovery_rate"]:.2f}%</b>
                    across
                    <b>{int(best_action["events"]):,}</b>
                    events.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-title">
                    Highest Revenue Contribution
                </div>
                <div class="insight-text">
                    <b>{highest_revenue_action["ai_action"]}</b>
                    generated
                    <b>{format_inr(highest_revenue_action["recovered_revenue"])}</b>
                    in observed recovered revenue.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="insight-box">
            <div class="insight-title">
                Overall Business Impact
            </div>
            <div class="insight-text">
                The recovery agent processed
                <b>{total_events:,}</b>
                opportunities and recovered
                <b>{format_inr(recovered_revenue)}</b>
                from
                <b>{format_inr(revenue_at_risk)}</b>
                of revenue at risk, achieving
                <b>{revenue_capture:.2f}%</b>
                revenue capture.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # LEARNING SIGNAL
    # --------------------------------------------------------

    best_learning_action = None

    if isinstance(learning_report, dict):
        signals = learning_report.get("learning_signals")

        if isinstance(signals, list):
            for signal in signals:
                if signal.get("signal_type") == "best_observed_action":
                    best_learning_action = signal
                    break

        if best_learning_action is None:
            signal = learning_report.get("learning_signal")
            if isinstance(signal, dict):
                best_learning_action = signal

    if best_learning_action:

        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-title">
                    Learning Signal
                </div>
                <div class="insight-text">
                    The latest observed feedback identifies
                    <b>{best_learning_action.get("action", "unknown")}</b>
                    as a strong candidate for future policy calibration,
                    based on
                    <b>{best_learning_action.get("observations", 0)}</b>
                    observations.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# RECOVERY PERFORMANCE
# ============================================================

elif page == "Recovery Performance":

    st.markdown(
        '<div class="section-title">Recovery Performance</div>',
        unsafe_allow_html=True,
    )

    if action_summary.empty:
        st.warning("No action data available.")
        st.stop()

    chart1, chart2 = st.columns(2, gap="large")

    with chart1:
        st.subheader("Recovery Rate by Action")

        st.bar_chart(
            action_summary[
                ["ai_action", "recovery_rate"]
            ].set_index("ai_action")
        )

    with chart2:
        st.subheader("Recovered Revenue by Action")

        st.bar_chart(
            action_summary[
                ["ai_action", "recovered_revenue"]
            ].set_index("ai_action")
        )

    st.subheader("Action Performance")

    display = action_summary.copy()

    display = money_columns(
        display,
        ["revenue_at_risk", "recovered_revenue"],
    )

    display = percent_columns(
        display,
        ["recovery_rate", "revenue_capture"],
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# FAILURE ANALYSIS
# ============================================================

elif page == "Failure Analysis":

    st.markdown(
        '<div class="section-title">Failure Analysis</div>',
        unsafe_allow_html=True,
    )

    if segment_df.empty:
        st.warning(
            "segment_evaluation_results.csv was not found."
        )
        st.info(
            "Run the segment evaluation before using this section."
        )
        st.stop()

    if "failure_category" in segment_df.columns:

        category_df = (
            segment_df.groupby("failure_category")
            .agg(
                events=("recovery_event_id", "count"),
                revenue_at_risk=("amount_at_risk", "sum"),
                recovered_revenue=("recovered_amount", "sum"),
            )
            .reset_index()
        )

        category_df["revenue_capture"] = (
            category_df["recovered_revenue"]
            / category_df["revenue_at_risk"]
            * 100
        ).fillna(0)

        c1, c2 = st.columns(2, gap="large")

        with c1:
            st.subheader("Revenue by Failure Category")
            st.bar_chart(
                category_df.set_index("failure_category")[
                    "recovered_revenue"
                ]
            )

        with c2:
            st.subheader("Events by Failure Category")
            st.bar_chart(
                category_df.set_index("failure_category")[
                    "events"
                ]
            )

        display = money_columns(
            category_df,
            ["revenue_at_risk", "recovered_revenue"],
        )

        display = percent_columns(
            display,
            ["revenue_capture"],
        )

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
        )

    if "failure_code" in segment_df.columns:

        st.subheader("Failure Code Analysis")

        code_df = (
            segment_df.groupby("failure_code")
            .agg(
                events=("recovery_event_id", "count"),
                revenue_at_risk=("amount_at_risk", "sum"),
                recovered_revenue=("recovered_amount", "sum"),
            )
            .reset_index()
        )

        code_df["revenue_capture"] = (
            code_df["recovered_revenue"]
            / code_df["revenue_at_risk"]
            * 100
        ).fillna(0)

        code_df = code_df.sort_values(
            "revenue_at_risk",
            ascending=False,
        )

        display = money_columns(
            code_df,
            ["revenue_at_risk", "recovered_revenue"],
        )

        display = percent_columns(
            display,
            ["revenue_capture"],
        )

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# CUSTOMER INTELLIGENCE
# ============================================================

elif page == "Customer Intelligence":

    st.markdown(
        '<div class="section-title">Customer Intelligence</div>',
        unsafe_allow_html=True,
    )

    if segment_df.empty:
        st.warning(
            "Segment evaluation results were not found."
        )
        st.stop()

    if "customer_profile" in segment_df.columns:

        profile_df = (
            segment_df.groupby("customer_profile")
            .agg(
                events=("recovery_event_id", "count"),
                revenue_at_risk=("amount_at_risk", "sum"),
                recovered_revenue=("recovered_amount", "sum"),
                recovered_events=(
                    "outcome",
                    lambda x: (x == "recovered").sum(),
                ),
            )
            .reset_index()
        )

        profile_df["recovery_rate"] = (
            profile_df["recovered_events"]
            / profile_df["events"]
            * 100
        )

        profile_df["revenue_capture"] = (
            profile_df["recovered_revenue"]
            / profile_df["revenue_at_risk"]
            * 100
        ).fillna(0)

        profile_df = profile_df.sort_values(
            "recovery_rate",
            ascending=False,
        )

        st.subheader("Customer Profile Recovery Rate")

        st.bar_chart(
            profile_df.set_index("customer_profile")[
                "recovery_rate"
            ]
        )

        display = money_columns(
            profile_df,
            ["revenue_at_risk", "recovered_revenue"],
        )

        display = percent_columns(
            display,
            ["recovery_rate", "revenue_capture"],
        )

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
        )

    if "payment_method" in segment_df.columns:

        st.subheader("Payment Method Performance")

        method_df = (
            segment_df.groupby("payment_method")
            .agg(
                events=("recovery_event_id", "count"),
                revenue_at_risk=("amount_at_risk", "sum"),
                recovered_revenue=("recovered_amount", "sum"),
                recovered_events=(
                    "outcome",
                    lambda x: (x == "recovered").sum(),
                ),
            )
            .reset_index()
        )

        method_df["recovery_rate"] = (
            method_df["recovered_events"]
            / method_df["events"]
            * 100
        )

        method_df = method_df.sort_values(
            "recovery_rate",
            ascending=False,
        )

        st.bar_chart(
            method_df.set_index("payment_method")[
                "recovery_rate"
            ]
        )

        display = money_columns(
            method_df,
            ["revenue_at_risk", "recovered_revenue"],
        )

        display = percent_columns(
            display,
            ["recovery_rate"],
        )

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# PRIORITY ANALYSIS
# ============================================================

elif page == "Priority Analysis":

    st.markdown(
        '<div class="section-title">Priority Analysis</div>',
        unsafe_allow_html=True,
    )

    if segment_df.empty:
        st.warning(
            "Segment evaluation results were not found."
        )
        st.stop()

    if "priority" not in segment_df.columns:
        st.warning("Priority information is not available.")
        st.stop()

    priority_df = (
        segment_df.groupby("priority")
        .agg(
            events=("recovery_event_id", "count"),
            revenue_at_risk=("amount_at_risk", "sum"),
            recovered_revenue=("recovered_amount", "sum"),
            recovered_events=(
                "outcome",
                lambda x: (x == "recovered").sum(),
            ),
        )
        .reset_index()
    )

    priority_df["recovery_rate"] = (
        priority_df["recovered_events"]
        / priority_df["events"]
        * 100
    )

    priority_df["revenue_capture"] = (
        priority_df["recovered_revenue"]
        / priority_df["revenue_at_risk"]
        * 100
    ).fillna(0)

    priority_order = [
        "critical",
        "high",
        "medium",
        "low",
    ]

    priority_df["priority"] = pd.Categorical(
        priority_df["priority"],
        categories=priority_order,
        ordered=True,
    )

    priority_df = priority_df.sort_values("priority")

    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.subheader("Events by Priority")
        st.bar_chart(
            priority_df.set_index("priority")["events"]
        )

    with c2:
        st.subheader("Recovery Rate by Priority")
        st.bar_chart(
            priority_df.set_index("priority")["recovery_rate"]
        )

    display = money_columns(
        priority_df,
        ["revenue_at_risk", "recovered_revenue"],
    )

    display = percent_columns(
        display,
        ["recovery_rate", "revenue_capture"],
    )

    display["priority"] = display["priority"].astype(str)

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# AI DECISIONS
# ============================================================

elif page == "AI Decisions":

    st.markdown(
        '<div class="section-title">AI Decision Intelligence</div>',
        unsafe_allow_html=True,
    )

    st.info(
        "This section shows the actions selected by the AI agent "
        "and their observed outcomes."
    )

    if action_summary.empty:
        st.warning("No AI action data available.")
        st.stop()

    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.subheader("AI Action Distribution")

        action_counts = (
            batch_df["ai_action"]
            .value_counts()
            .rename_axis("action")
            .reset_index(name="events")
        )

        st.bar_chart(
            action_counts.set_index("action")
        )

    with c2:
        st.subheader("AI Action Recovery Rate")

        action_recovery = (
            batch_df.groupby("ai_action")["outcome"]
            .apply(
                lambda x: (x == "recovered").mean() * 100
            )
            .sort_values(ascending=False)
        )

        st.bar_chart(action_recovery)

    st.subheader("AI Action Performance")

    ai_display = action_summary.copy()

    ai_display = money_columns(
        ai_display,
        ["revenue_at_risk", "recovered_revenue"],
    )

    ai_display = percent_columns(
        ai_display,
        ["recovery_rate", "revenue_capture"],
    )

    st.dataframe(
        ai_display,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # DETAILED DECISIONS
    # --------------------------------------------------------

    st.subheader("Detailed AI Decisions")

    possible_columns = [
        "recovery_event_id",
        "payment_id",
        "customer_id",
        "failure_code",
        "failure_category",
        "ai_action",
        "predicted_probability",
        "expected_recovery",
        "amount_at_risk",
        "outcome",
        "recovered_amount",
    ]

    available_columns = [
        column
        for column in possible_columns
        if column in batch_df.columns
    ]

    if available_columns:

        decisions_df = batch_df[available_columns].copy()

        if "predicted_probability" in decisions_df.columns:

            decisions_df["predicted_probability"] = numeric(
                decisions_df["predicted_probability"]
            )

            if (
                not decisions_df.empty
                and decisions_df["predicted_probability"].max() <= 1
            ):
                decisions_df["predicted_probability"] *= 100

            decisions_df["predicted_probability"] = (
                decisions_df["predicted_probability"]
                .map(format_percent)
            )

        decisions_df = money_columns(
            decisions_df,
            [
                "expected_recovery",
                "amount_at_risk",
                "recovered_amount",
            ],
        )

        st.dataframe(
            decisions_df.head(500),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Showing the first 500 decision records."
        )

    else:
        st.warning(
            "Detailed prediction fields are not available "
            "in agent_batch_results.csv."
        )


# ============================================================
# AGENT LIFECYCLE
# ============================================================

elif page == "Agent Lifecycle":

    st.markdown(
        '<div class="section-title">Agent Lifecycle</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="insight-box">
            <div class="insight-title">
                Detect → Understand → Predict → Decide → Act → Verify → Learn
            </div>
            <div class="insight-text">
                Inspect a real agent execution trace and see the evidence
                produced at every stage of the recovery decision.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not execution_traces:
        st.warning(
            "No agent execution traces were found."
        )
        st.info(
            "Run the batch runner first to generate "
            "data/agent_execution_traces.jsonl."
        )
        st.stop()

    # --------------------------------------------------------
    # NORMALIZE TRACE INDEX
    # --------------------------------------------------------

    trace_records = []

    # The agent trace format has evolved during development. Rather
    # than assuming one exact JSON structure, recursively inspect each
    # trace for the identifiers and lifecycle fields we need.
    for trace in execution_traces:

        if not isinstance(trace, dict):
            continue

        recovery_event_id = recursive_find_first(
            trace,
            [
                "recovery_event_id",
                "recoveryEventId",
                "event_id",
                "eventId",
            ],
        )

        payment_id = recursive_find_first(
            trace,
            [
                "payment_id",
                "paymentId",
            ],
        )

        customer_id = recursive_find_first(
            trace,
            [
                "customer_id",
                "customerId",
            ],
        )

        trace_records.append(
            {
                "trace": trace,
                "recovery_event_id": recovery_event_id,
                "payment_id": payment_id,
                "customer_id": customer_id,
            }
        )

    # Some versions of the batch trace contain a list of stage
    # records but do not repeat recovery_event_id at the top level.
    # If IDs still cannot be extracted, use the batch results as the
    # authoritative event index and attach the matching raw trace
    # whenever a payment/customer/event identifier can be found.
    indexed_records = [
        record
        for record in trace_records
        if record["recovery_event_id"]
        or record["payment_id"]
        or record["customer_id"]
    ]

    if not indexed_records and not batch_df.empty:

        for _, row in batch_df.iterrows():

            recovery_event_id = row.get("recovery_event_id")
            payment_id = row.get("payment_id")
            customer_id = row.get("customer_id")

            matched_trace = None

            # Try to find the event in the raw trace using all
            # identifiers available in the batch result.
            for trace in execution_traces:

                if recovery_event_id:
                    found = recursive_find_by_identifier(
                        trace,
                        recovery_event_id,
                    )
                    if found is not None:
                        matched_trace = trace
                        break

                if payment_id:
                    found = recursive_find_by_identifier(
                        trace,
                        payment_id,
                    )
                    if found is not None:
                        matched_trace = trace
                        break

                if customer_id:
                    found = recursive_find_by_identifier(
                        trace,
                        customer_id,
                    )
                    if found is not None:
                        matched_trace = trace
                        break

            indexed_records.append(
                {
                    "trace": matched_trace or {},
                    "recovery_event_id": recovery_event_id,
                    "payment_id": payment_id,
                    "customer_id": customer_id,
                    "batch_row": row.to_dict(),
                }
            )

    if not indexed_records:
        st.warning(
            "No usable recovery-event identifiers were found in the "
            "execution traces or batch results."
        )
        st.info(
            "The lifecycle page needs either recovery_event_id, "
            "payment_id, or customer_id in the generated trace/results."
        )
        st.stop()

    valid_records = indexed_records

    # --------------------------------------------------------
    # TRACE SELECTOR
    # --------------------------------------------------------

    trace_labels = []

    for record in valid_records:
        batch_row = record.get("batch_row") or {}

        event_id = (
            record.get("recovery_event_id")
            or batch_row.get("recovery_event_id")
            or "event unavailable"
        )

        payment_id = (
            record.get("payment_id")
            or batch_row.get("payment_id")
            or "payment unavailable"
        )

        action = (
            batch_row.get("ai_action")
            or recursive_find_first(
                record.get("trace") or {},
                [
                    "selected_action",
                    "ai_action",
                    "recommended_action",
                    "action",
                ],
            )
            or "action unavailable"
        )

        label = f"{event_id} | {payment_id} | {action}"
        trace_labels.append(label)

    selected_index = st.selectbox(
        "Inspect agent run",
        range(len(valid_records)),
        format_func=lambda index: trace_labels[index],
    )

    selected = valid_records[selected_index]
    trace = selected.get("trace") or {}
    batch_row = selected.get("batch_row") or {}

    # Merge batch-result fields into a local lookup without mutating
    # the original DataFrame.
    def selected_value(*keys):
        value = recursive_find_first(trace, list(keys))
        if value not in (None, "", [], {}):
            return value

        for key in keys:
            value = batch_row.get(key)
            if value not in (None, "", [], {}):
                return value

        return None

    decision = trace.get("decision")
    if not isinstance(decision, dict):
        decision = {}

    execution = trace.get("execution")
    if not isinstance(execution, dict):
        execution = {}

    verification = trace.get("verification")
    if not isinstance(verification, dict):
        verification = {}

    learning = trace.get("learning")
    if not isinstance(learning, dict):
        learning = {}

    # If this record came from a batch result, use the batch row as
    # the source for business outcome fields while the raw trace
    # supplies lifecycle execution details.
    if not selected.get("recovery_event_id"):
        selected["recovery_event_id"] = batch_row.get("recovery_event_id")

    if not selected.get("payment_id"):
        selected["payment_id"] = batch_row.get("payment_id")

    if not selected.get("customer_id"):
        selected["customer_id"] = batch_row.get("customer_id")

    st.divider()

    # --------------------------------------------------------
    # EVENT SUMMARY
    # --------------------------------------------------------

    st.subheader("Selected Recovery Event")

    selected_amount = selected_value(
        "amount_at_risk",
        "amount",
        "revenue_at_risk",
    ) or 0

    selected_failure = selected_value(
        "failure_code",
        "failureCode",
    ) or "N/A"

    selected_outcome = selected_value(
        "final_outcome",
        "outcome",
    ) or batch_row.get("outcome") or "N/A"

    selected_recovered_amount = selected_value(
        "recovered_amount",
        "recoveredAmount",
    )

    if selected_recovered_amount in (None, ""):
        selected_recovered_amount = batch_row.get(
            "recovered_amount",
            0,
        )

    s1, s2, s3, s4 = st.columns(4)

    with s1:
        st.metric(
            "Recovery Event",
            str(selected.get("recovery_event_id") or batch_row.get("recovery_event_id") or "N/A"),
        )

    with s2:
        st.metric(
            "Payment",
            str(selected.get("payment_id") or batch_row.get("payment_id") or "N/A"),
        )

    with s3:
        st.metric(
            "Amount At Risk",
            format_inr(selected_amount),
        )

    with s4:
        st.metric(
            "Failure",
            str(selected_failure),
        )

    # --------------------------------------------------------
    # LIFECYCLE VISUAL
    # --------------------------------------------------------

    st.subheader("Agent Lifecycle")

    stages = [
        ("1", "DETECT", "Identify the failed payment and recovery opportunity."),
        ("2", "UNDERSTAND", "Build the customer/payment context."),
        ("3", "PREDICT", "Estimate recovery probability for each action."),
        ("4", "DECIDE", "Select the action with the best policy value."),
        ("5", "ACT", "Execute the selected recovery action."),
        ("6", "VERIFY", "Observe the actual recovery outcome."),
        ("7", "LEARN", "Record feedback for future calibration."),
    ]

    stage_cols = st.columns(7)

    for column, (number, title, description) in zip(stage_cols, stages):
        with column:
            st.markdown(
                f"""
                <div class="insight-box" style="min-height:150px;">
                    <div class="insight-title">
                        {number}. {title}
                    </div>
                    <div class="insight-text">
                        {description}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --------------------------------------------------------
    # DETECT
    # --------------------------------------------------------

    st.subheader("1 · Detect")

    detect_data = {
        "Recovery event": selected.get("recovery_event_id") or batch_row.get("recovery_event_id") or "N/A",
        "Payment": selected.get("payment_id") or batch_row.get("payment_id") or "N/A",
        "Customer": selected.get("customer_id") or batch_row.get("customer_id") or "N/A",
        "Amount at risk": format_inr(selected_amount),
        "Failure code": str(selected_failure),
    }

    st.dataframe(
        pd.DataFrame(
            [detect_data]
        ),
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # UNDERSTAND
    # --------------------------------------------------------

    st.subheader("2 · Understand")

    customer_profile = (
        selected_value(
            "customer_profile",
            "profile",
        )
        or "N/A"
    )

    payment_method = (
        selected_value("payment_method")
        or "N/A"
    )

    payment_type = (
        selected_value("payment_type")
        or "N/A"
    )

    is_recurring = selected_value("is_recurring")

    if is_recurring is None:
        is_recurring = "N/A"

    u1, u2, u3, u4 = st.columns(4)

    with u1:
        st.metric("Customer Profile", str(customer_profile))

    with u2:
        st.metric("Payment Method", str(payment_method))

    with u3:
        st.metric("Payment Type", str(payment_type))

    with u4:
        st.metric("Recurring", str(is_recurring))

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    st.subheader("3 · Predict")

    predictions = selected_value(
        "action_predictions",
        "predictions",
    )

    if not isinstance(predictions, dict):
        predictions = {}

    if isinstance(predictions, dict) and predictions:

        prediction_rows = []

        for action_name, probability in predictions.items():

            if isinstance(probability, dict):
                probability_value = (
                    probability.get("probability")
                    or probability.get("predicted_probability")
                    or probability.get("score")
                )
            else:
                probability_value = probability

            try:
                probability_value = float(probability_value)

                if probability_value <= 1:
                    probability_value *= 100
            except (TypeError, ValueError):
                probability_value = None

            prediction_rows.append(
                {
                    "Action": action_name,
                    "Predicted recovery probability": (
                        format_percent(probability_value)
                        if probability_value is not None
                        else "N/A"
                    ),
                    "_probability": (
                        probability_value
                        if probability_value is not None
                        else 0
                    ),
                }
            )

        prediction_df = pd.DataFrame(prediction_rows)

        if not prediction_df.empty:
            st.bar_chart(
                prediction_df.set_index("Action")["_probability"]
            )

            st.dataframe(
                prediction_df[
                    [
                        "Action",
                        "Predicted recovery probability",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    else:
        st.info(
            "Action probability details were not stored in this trace. "
            "The selected action is still available below from the "
            "agent decision/execution trace."
        )

    # --------------------------------------------------------
    # DECIDE
    # --------------------------------------------------------

    st.subheader("4 · Decide")

    recommended_action = (
        selected_value(
            "selected_action",
            "ai_action",
            "recommended_action",
            "action",
        )
        or batch_row.get("ai_action")
        or "N/A"
    )

    predicted_probability = selected_value(
        "predicted_recovery_probability",
        "predicted_probability",
    )

    expected_recovery = selected_value(
        "expected_recovery",
        "expected_recovery_amount",
    )

    d1, d2, d3 = st.columns(3)

    with d1:
        st.metric(
            "Recommended Action",
            str(recommended_action),
        )

    with d2:
        try:
            probability_value = float(predicted_probability)
            if probability_value <= 1:
                probability_value *= 100
            probability_display = format_percent(probability_value)
        except (TypeError, ValueError):
            probability_display = "N/A"

        st.metric(
            "Predicted Recovery",
            probability_display,
        )

    with d3:
        st.metric(
            "Expected Recovery",
            format_inr(expected_recovery),
        )

    decision_reason = selected_value(
        "reason",
        "decision_reason",
    )

    if decision_reason:
        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-title">Policy Reason</div>
                <div class="insight-text">
                    {decision_reason}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------
    # ACT
    # --------------------------------------------------------

    st.subheader("5 · Act")

    action_id = selected_value("action_id") or "N/A"

    execution_status = (
        selected_value(
            "execution_status",
            "status",
        )
        or "N/A"
    )

    execution_metadata = execution.get("metadata")
    if not isinstance(execution_metadata, dict):
        execution_metadata = {}

    execution_mode = (
        selected_value("execution_mode")
        or execution_metadata.get("execution_mode")
        or "N/A"
    )

    act_data = {
        "Action": recommended_action,
        "Action ID": action_id,
        "Execution status": execution_status,
        "Execution mode": execution_mode,
    }

    st.dataframe(
        pd.DataFrame([act_data]),
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # VERIFY
    # --------------------------------------------------------

    st.subheader("6 · Verify")

    final_outcome = (
        selected_value(
            "final_outcome",
            "outcome",
        )
        or batch_row.get("outcome")
        or "N/A"
    )

    recovered_amount = selected_value(
        "recovered_amount",
        "recoveredAmount",
    )

    if recovered_amount in (None, ""):
        recovered_amount = batch_row.get(
            "recovered_amount",
            0,
        )

    v1, v2, v3 = st.columns(3)

    with v1:
        st.metric("Observed Outcome", str(final_outcome))

    with v2:
        st.metric(
            "Recovered Amount",
            format_inr(recovered_amount),
        )

    with v3:
        st.metric(
            "Payment",
            str(selected["payment_id"] or "N/A"),
        )

    # --------------------------------------------------------
    # LEARN
    # --------------------------------------------------------

    st.subheader("7 · Learn")

    feedback_id = (
        selected_value("feedback_id")
        or "N/A"
    )

    learning_status = (
        selected_value(
            "learning_status",
            "status",
        )
        or (
            "success"
            if final_outcome != "N/A"
            else "N/A"
        )
    )

    observations = selected_value(
        "feedback_observations",
        "learning_observations",
        "observations",
    )

    l1, l2, l3 = st.columns(3)

    with l1:
        st.metric("Feedback ID", str(feedback_id))

    with l2:
        st.metric("Learning Status", str(learning_status))

    with l3:
        st.metric(
            "Feedback Observations",
            str(observations if observations is not None else "N/A"),
        )

    st.markdown(
        """
        <div class="insight-box">
            <div class="insight-title">
                Closed-Loop Learning
            </div>
            <div class="insight-text">
                The observed outcome is recorded as feedback and becomes
                a learning signal for future policy calibration. The
                dashboard intentionally shows the observed result rather
                than exposing hidden-world probabilities.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # RAW TRACE FOR AUDITABILITY
    # --------------------------------------------------------

    with st.expander("View raw execution trace"):
        if trace:
            st.json(trace)
        else:
            st.info(
                "No raw execution trace was matched to this event. "
                "The displayed business outcome comes from the batch results."
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Revenue Recovery AI • "
    "Analytics generated from the agent batch evaluation"
)