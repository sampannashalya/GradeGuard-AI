import os
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------
# GradeGuard AI
# Operator Decision-Support Dashboard
# ---------------------------------------------------------

DATA_PATH = "data/grade_transitions.csv"
RECOMMENDATION_PATH = "results/recommendations.csv"
CORRELATION_PATH = "results/discovered_correlations.csv"
IMPORTANCE_PATH = "results/process_importance.csv"
METRICS_PATH = "results/model_metrics.csv"
FEEDBACK_PATH = "results/operator_feedback.csv"


st.set_page_config(
    page_title="GradeGuard AI",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_data():
    process = pd.read_csv(DATA_PATH)
    recommendations = pd.read_csv(RECOMMENDATION_PATH)
    correlations = pd.read_csv(CORRELATION_PATH)
    importance = pd.read_csv(IMPORTANCE_PATH)
    metrics = pd.read_csv(METRICS_PATH)

    return (
        process,
        recommendations,
        correlations,
        importance,
        metrics,
    )


def save_feedback(row, decision):
    os.makedirs("results", exist_ok=True)

    feedback = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().isoformat(),
                "transition_id": int(row["transition_id"]),
                "seconds": int(row["seconds"]),
                "grade_from": row["grade_from"],
                "grade_to": row["grade_to"],
                "predicted_bw_before": row["predicted_bw_before"],
                "predicted_bw_after": row["predicted_bw_after"],
                "recommendation": (
                    f"Stock={row['stock_flow_recommended']:.2f}; "
                    f"Filler={row['filler_flow_recommended']:.2f}; "
                    f"Steam={row['steam_pressure_recommended']:.2f}; "
                    f"Speed={row['machine_speed_recommended']:.2f}"
                ),
                "operator_decision": decision,
            }
        ]
    )

    if os.path.exists(FEEDBACK_PATH):
        feedback.to_csv(
            FEEDBACK_PATH,
            mode="a",
            header=False,
            index=False,
        )
    else:
        feedback.to_csv(
            FEEDBACK_PATH,
            index=False,
        )


def risk_label(risk):
    if risk == "SAFE":
        return "🟢 SAFE"

    if risk == "HIGH_OFF_SPEC":
        return "🔴 HIGH OFF-SPEC"

    return "🔴 LOW OFF-SPEC"


def format_variable(name):
    return name.replace("_", " ").title()


(
    process,
    recommendations,
    correlations,
    importance,
    metrics,
) = load_data()


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.title("GradeGuard AI")

st.caption(
    "Explainable Predictive Intelligence for Paper Grade Transitions"
)

st.info(
    "Prototype decision-support system using synthetic paper-machine "
    "transition data. Production deployment would connect to validated "
    "QCS/DCS historian and recipe data."
)


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

st.sidebar.header("Grade Transition")

case_number = st.sidebar.selectbox(
    "Select recommendation scenario",
    range(1, len(recommendations) + 1),
)

recommendation = recommendations.iloc[
    case_number - 1
]

transition_id = int(
    recommendation["transition_id"]
)

transition_second = int(
    recommendation["seconds"]
)

transition_data = process[
    process["transition_id"] == transition_id
].copy()

transition_data = transition_data.sort_values("seconds")

st.sidebar.markdown(
    f"""
**Transition:** {recommendation['grade_from']} → {recommendation['grade_to']}

**Transition ID:** {transition_id}

**Decision point:** {transition_second} sec

**Forecast horizon:** +60 sec
"""
)


# ---------------------------------------------------------
# LIVE INTELLIGENCE
# ---------------------------------------------------------

st.header("Live Grade-Change Intelligence")

target = float(
    recommendation["target_bw"]
)

current_bw = float(
    recommendation["current_bw"]
)

predicted_before = float(
    recommendation["predicted_bw_before"]
)

predicted_after = float(
    recommendation["predicted_bw_after"]
)

lower = target * 0.975
upper = target * 1.025

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Current Basis Weight",
    f"{current_bw:.2f} gsm",
)

col2.metric(
    "Target Basis Weight",
    f"{target:.2f} gsm",
)

col3.metric(
    "Forecast +60 sec",
    f"{predicted_before:.2f} gsm",
    delta=f"{predicted_before - target:+.2f} gsm",
)

col4.metric(
    "AI Risk",
    risk_label(
        recommendation["risk_before"]
    ),
)


# ---------------------------------------------------------
# TRAJECTORY GRAPH
# ---------------------------------------------------------

st.subheader("Basis Weight Transition Trajectory")

window_start = max(
    0,
    transition_second - 60,
)

window_end = min(
    int(transition_data["seconds"].max()),
    transition_second + 70,
)

plot_data = transition_data[
    (transition_data["seconds"] >= window_start)
    & (transition_data["seconds"] <= window_end)
]

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=plot_data["seconds"],
        y=plot_data["basis_weight"],
        mode="lines",
        name="Actual Basis Weight",
    )
)

fig.add_trace(
    go.Scatter(
        x=[window_start, window_end],
        y=[target, target],
        mode="lines",
        name="Target",
        line=dict(dash="dash"),
    )
)

fig.add_trace(
    go.Scatter(
        x=[window_start, window_end],
        y=[upper, upper],
        mode="lines",
        name="+2.5% Upper Limit",
        line=dict(dash="dot"),
    )
)

fig.add_trace(
    go.Scatter(
        x=[window_start, window_end],
        y=[lower, lower],
        mode="lines",
        name="-2.5% Lower Limit",
        line=dict(dash="dot"),
    )
)

fig.add_trace(
    go.Scatter(
        x=[
            transition_second,
            transition_second + 60,
        ],
        y=[
            current_bw,
            predicted_before,
        ],
        mode="lines+markers",
        name="AI Forecast",
        line=dict(dash="dash"),
    )
)

fig.add_trace(
    go.Scatter(
        x=[transition_second + 60],
        y=[predicted_after],
        mode="markers",
        marker=dict(size=14),
        name="Forecast After Recommendation",
    )
)

fig.add_vline(
    x=transition_second,
    line_dash="dash",
    annotation_text="Decision Point",
)

fig.update_layout(
    xaxis_title="Transition Time (seconds)",
    yaxis_title="Basis Weight (gsm)",
    height=470,
    hovermode="x unified",
)

st.plotly_chart(
    fig,
    use_container_width=True,
)


# ---------------------------------------------------------
# RECOMMENDATION
# ---------------------------------------------------------

st.header("AI Setpoint Recommendation")

left, right = st.columns([1.35, 1])

with left:

    recommendation_table = pd.DataFrame(
        {
            "Parameter": [
                "Stock Flow",
                "Filler Flow",
                "Steam Pressure",
                "Machine Speed",
            ],
            "Current": [
                recommendation["stock_flow_before"],
                recommendation["filler_flow_before"],
                recommendation["steam_pressure_before"],
                recommendation["machine_speed_before"],
            ],
            "Recommended": [
                recommendation["stock_flow_recommended"],
                recommendation["filler_flow_recommended"],
                recommendation["steam_pressure_recommended"],
                recommendation["machine_speed_recommended"],
            ],
        }
    )

    recommendation_table["Change %"] = (
        (
            recommendation_table["Recommended"]
            - recommendation_table["Current"]
        )
        / recommendation_table["Current"]
        * 100
    )

    recommendation_table["Current"] = (
        recommendation_table["Current"].round(2)
    )

    recommendation_table["Recommended"] = (
        recommendation_table["Recommended"].round(2)
    )

    recommendation_table["Change %"] = (
        recommendation_table["Change %"].round(2)
    )

    st.dataframe(
        recommendation_table,
        hide_index=True,
        use_container_width=True,
    )


with right:

    st.metric(
        "Forecast Before Action",
        f"{predicted_before:.2f} gsm",
    )

    st.metric(
        "Forecast After Action",
        f"{predicted_after:.2f} gsm",
        delta=(
            f"{abs(predicted_before - target) - abs(predicted_after - target):+.2f} "
            "gsm deviation reduction"
        ),
    )

    st.write(
        "**Risk before:**",
        risk_label(
            recommendation["risk_before"]
        ),
    )

    st.write(
        "**Risk after:**",
        risk_label(
            recommendation["risk_after"]
        ),
    )


st.caption(
    "Recommendation source: GradeGuard 60-second forecasting model "
    "+ prototype operating constraints. Advisory only; operator approval "
    "is required."
)


# ---------------------------------------------------------
# OPERATOR FEEDBACK
# ---------------------------------------------------------

st.subheader("Operator Decision")

accept_col, reject_col, info_col = st.columns(
    [1, 1, 3]
)

with accept_col:

    if st.button(
        "✓ Accept Recommendation",
        type="primary",
        use_container_width=True,
    ):

        save_feedback(
            recommendation,
            "ACCEPTED",
        )

        st.success(
            "Recommendation accepted and feedback recorded."
        )


with reject_col:

    if st.button(
        "✕ Reject Recommendation",
        use_container_width=True,
    ):

        save_feedback(
            recommendation,
            "REJECTED",
        )

        st.warning(
            "Recommendation rejected and feedback recorded."
        )


with info_col:

    st.write(
        "Operator feedback is stored for future "
        "recommendation-quality analysis."
    )


# ---------------------------------------------------------
# MODEL EXPLAINABILITY
# ---------------------------------------------------------

st.header("Explainable Process Intelligence")

importance_col, correlation_col = st.columns(2)


with importance_col:

    st.subheader(
        "Model Influence by Process Variable"
    )

    importance_plot = importance.sort_values(
        "contribution_percent",
        ascending=True,
    )

    fig_importance = go.Figure(
        go.Bar(
            x=importance_plot[
                "contribution_percent"
            ],
            y=importance_plot[
                "process_variable"
            ],
            orientation="h",
        )
    )

    fig_importance.update_layout(
        xaxis_title="Model Importance (%)",
        yaxis_title="",
        height=420,
    )

    st.plotly_chart(
        fig_importance,
        use_container_width=True,
    )

    st.caption(
        "Feature importance indicates model influence, "
        "not proof of physical causation."
    )


with correlation_col:

    st.subheader(
        "Discovered Lagged Relationships"
    )

    display_corr = correlations[
        [
            "process_variable",
            "lag_seconds",
            "correlation_with_future_bw",
            "strength",
        ]
    ].copy()

    display_corr.columns = [
        "Process Variable",
        "Best Lag (s)",
        "Correlation",
        "Strength",
    ]

    display_corr[
        "Process Variable"
    ] = display_corr[
        "Process Variable"
    ].apply(format_variable)

    display_corr[
        "Correlation"
    ] = display_corr[
        "Correlation"
    ].round(3)

    st.dataframe(
        display_corr,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Lagged correlation surfaces candidate delayed "
        "relationships for process-engineer review."
    )


# ---------------------------------------------------------
# MODEL PERFORMANCE
# ---------------------------------------------------------

st.header("Prototype Validation")

metric_lookup = dict(
    zip(
        metrics["metric"],
        metrics["value"],
    )
)

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "60s Forecast MAE",
    f"{metric_lookup.get('BW_MAE_gsm', 0):.3f} gsm",
)

m2.metric(
    "Early-Warning Accuracy",
    f"{metric_lookup.get('OffSpec_Accuracy', 0) * 100:.2f}%",
)

m3.metric(
    "Off-Spec Recall",
    f"{metric_lookup.get('OffSpec_Recall', 0) * 100:.2f}%",
)

m4.metric(
    "F1 Score",
    f"{metric_lookup.get('OffSpec_F1', 0) * 100:.2f}%",
)

st.caption(
    "Metrics shown above are validation results on the synthetic "
    "prototype dataset and must not be interpreted as performance "
    "on a Honeywell production paper machine."
)


# ---------------------------------------------------------
# RECOMMENDATION HISTORY
# ---------------------------------------------------------

with st.expander("Recommendation Analysis"):

    history = recommendations[
        [
            "transition_id",
            "grade_from",
            "grade_to",
            "predicted_bw_before",
            "predicted_bw_after",
            "risk_before",
            "risk_after",
            "deviation_before",
            "deviation_after",
        ]
    ].copy()

    st.dataframe(
        history.round(3),
        hide_index=True,
        use_container_width=True,
    )


# ---------------------------------------------------------
# FEEDBACK HISTORY
# ---------------------------------------------------------

with st.expander("Operator Feedback History"):

    if os.path.exists(FEEDBACK_PATH):

        feedback_history = pd.read_csv(
            FEEDBACK_PATH
        )

        st.dataframe(
            feedback_history,
            hide_index=True,
            use_container_width=True,
        )

    else:

        st.write(
            "No operator feedback has been recorded yet."
        )


st.divider()

st.caption(
    "GradeGuard AI | Human-in-the-loop predictive decision support "
    "for paper grade-change stabilization"
)