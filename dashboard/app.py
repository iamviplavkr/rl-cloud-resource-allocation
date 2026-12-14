
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RL Cloud Resource Allocation",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

SUMMARY_FILE = RESULTS_DIR / "evaluation_summary.csv"
DETAIL_FILE = RESULTS_DIR / "evaluation_results.csv"
MODEL_FILE = RESULTS_DIR / "q_table.pkl"


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        background-color: #1b2333;
        border: 1px solid #303b50;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #b8c5d6;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff;
    }

    .subtitle {
        color: #aab7c8;
        font-size: 16px;
    }

    h1, h2, h3 {
        color: #ffffff;
    }

    div[data-testid="stSidebar"] {
        background-color: #151c29;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    summary = pd.read_csv(SUMMARY_FILE)
    details = pd.read_csv(DETAIL_FILE)
    return summary, details


st.title("☁️ RL Cloud Resource Allocation")
st.markdown(
    '<p class="subtitle">Reinforcement Learning Based Virtual Machine '
    'Scheduling and Resource Optimization</p>',
    unsafe_allow_html=True
)

st.divider()

if not SUMMARY_FILE.exists() or not DETAIL_FILE.exists():
    st.error("Evaluation files are missing. Run the evaluation script first.")
    st.stop()

summary, details = load_data()

algorithms = summary["algorithm"].tolist()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Dashboard Controls")

selected_algorithms = st.sidebar.multiselect(
    "Select algorithms",
    options=algorithms,
    default=algorithms
)

if not selected_algorithms:
    st.warning("Select at least one algorithm from the sidebar.")
    st.stop()

filtered_summary = summary[
    summary["algorithm"].isin(selected_algorithms)
].copy()

filtered_details = details[
    details["algorithm"].isin(selected_algorithms)
].copy()

st.sidebar.divider()

st.sidebar.subheader("Project Configuration")
st.sidebar.write("**RL Algorithm:** Q-Learning")
st.sidebar.write("**Training Episodes:** 500")
st.sidebar.write("**Virtual Machines:** 3")
st.sidebar.write("**Evaluation Workloads:** 20")
st.sidebar.write("**Tasks per Workload:** 30")

st.sidebar.divider()

if MODEL_FILE.exists():
    st.sidebar.success("Trained Q-table found")
    st.sidebar.caption(
        f"Model size: {MODEL_FILE.stat().st_size / 1024:.1f} KB"
    )
else:
    st.sidebar.warning("Trained Q-table not found")


# --------------------------------------------------
# KPI SECTION
# --------------------------------------------------

st.subheader("📊 Overall Performance")

q_learning = summary[
    summary["algorithm"] == "Q-Learning"
]

if not q_learning.empty:
    q = q_learning.iloc[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Task Completion",
        f"{q['completion_rate']:.2f}%"
    )

    col2.metric(
        "Task Rejection",
        f"{q['rejection_rate']:.2f}%"
    )

    col3.metric(
        "CPU Utilization",
        f"{q['average_cpu_utilization']:.2f}%"
    )

    col4.metric(
        "Memory Utilization",
        f"{q['average_memory_utilization']:.2f}%"
    )

st.caption(
    "The KPI cards show the average performance of the trained "
    "Q-Learning agent across the evaluation workloads."
)

st.divider()


# --------------------------------------------------
# ALGORITHM COMPARISON
# --------------------------------------------------

st.subheader("⚖️ Algorithm Performance Comparison")

metric_options = {
    "Task Completion Rate": "completion_rate",
    "Task Rejection Rate": "rejection_rate",
    "SLA Violation Rate": "sla_violation_rate",
    "CPU Utilization": "average_cpu_utilization",
    "Memory Utilization": "average_memory_utilization",
    "Average Execution Time": "average_execution_time",
    "Total Reward": "total_reward"
}

selected_metric = st.selectbox(
    "Choose a metric to compare",
    list(metric_options.keys())
)

metric_column = metric_options[selected_metric]

chart_data = filtered_summary.set_index("algorithm")[
    [metric_column]
]

st.bar_chart(
    chart_data,
    height=350
)

if selected_metric in [
    "Task Completion Rate",
    "Task Rejection Rate",
    "SLA Violation Rate",
    "CPU Utilization",
    "Memory Utilization"
]:
    st.caption("Values are percentages.")
else:
    st.caption("Values are averaged across the evaluation workloads.")

st.divider()


# --------------------------------------------------
# RESOURCE UTILIZATION
# --------------------------------------------------

st.subheader("🖥️ Resource Utilization")

left, right = st.columns(2)

with left:
    st.markdown("#### CPU Utilization")

    cpu_data = filtered_summary.set_index("algorithm")[
        ["average_cpu_utilization"]
    ]

    st.bar_chart(cpu_data, height=300)

with right:
    st.markdown("#### Memory Utilization")

    memory_data = filtered_summary.set_index("algorithm")[
        ["average_memory_utilization"]
    ]

    st.bar_chart(memory_data, height=300)

st.divider()


# --------------------------------------------------
# SLA AND EXECUTION METRICS
# --------------------------------------------------

st.subheader("⏱️ SLA and Execution Analysis")

left, right = st.columns(2)

with left:
    st.markdown("#### SLA Violation Rate")

    sla_data = filtered_summary.set_index("algorithm")[
        ["sla_violation_rate"]
    ]

    st.bar_chart(sla_data, height=300)

with right:
    st.markdown("#### Average Execution Time")

    execution_data = filtered_summary.set_index("algorithm")[
        ["average_execution_time"]
    ]

    st.bar_chart(execution_data, height=300)

st.divider()


# --------------------------------------------------
# REWARD COMPARISON
# --------------------------------------------------

st.subheader("🏆 Total Reward Comparison")

reward_data = filtered_summary.set_index("algorithm")[
    ["total_reward"]
]

st.bar_chart(reward_data, height=300)

st.caption(
    "The reward is calculated by the simulator based on task "
    "allocation outcomes and resource utilization, including penalties."
)

st.divider()


# --------------------------------------------------
# DETAILED SUMMARY
# --------------------------------------------------

st.subheader("📋 Algorithm Summary")

display_columns = [
    "algorithm",
    "completion_rate",
    "rejection_rate",
    "sla_violation_rate",
    "average_execution_time",
    "average_cpu_utilization",
    "average_memory_utilization",
    "sla_violations",
    "total_reward"
]

st.dataframe(
    filtered_summary[display_columns].round(2),
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# INDIVIDUAL WORKLOAD RESULTS
# --------------------------------------------------

st.subheader("🔍 Individual Workload Evaluation")

available_seeds = sorted(filtered_details["seed"].unique())

selected_seed = st.selectbox(
    "Select workload seed",
    options=available_seeds
)

seed_data = filtered_details[
    filtered_details["seed"] == selected_seed
].copy()

st.dataframe(
    seed_data.round(2),
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div style="text-align:center; color:#8795a8;">
    <b>RL Cloud Resource Allocation</b><br>
    Q-Learning Based Intelligent Scheduling Simulation<br>
    Built using Python, Pandas and Streamlit
</div>
""", unsafe_allow_html=True)
