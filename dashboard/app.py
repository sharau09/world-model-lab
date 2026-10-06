from pathlib import Path
import sys
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st


# ============================================================
# PROJECT PATH
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DATA_FILE = ROOT / "data" / "factory_trajectories.csv"
RELATIONSHIP_FILE = ROOT / "artifacts" / "temporal_relationships.csv"


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="WORLD-MODEL LAB",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap'
);

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(
            circle at 20% 0%,
            rgba(124, 58, 237, 0.12),
            transparent 30%
        ),
        radial-gradient(
            circle at 90% 10%,
            rgba(6, 182, 212, 0.08),
            transparent 25%
        ),
        #070B14;
}


/* Main container */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}


/* Sidebar */

section[data-testid="stSidebar"] {
    background: #080D18;
    border-right: 1px solid #1E293B;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #F8FAFC;
}


/* Headings */

h1 {
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2 {
    font-weight: 700 !important;
}

h3 {
    font-weight: 600 !important;
}


/* Metric cards */

div[data-testid="metric-container"] {
    background: linear-gradient(
        145deg,
        #0D1421,
        #0A101C
    );

    border: 1px solid #1E293B;

    padding: 18px;

    border-radius: 16px;

    box-shadow:
        0 10px 30px rgba(0,0,0,0.20);
}


/* Buttons */

.stButton > button {
    border-radius: 12px;

    border: 1px solid #334155;

    background: linear-gradient(
        135deg,
        #7C3AED,
        #4F46E5
    );

    color: white;

    font-weight: 700;

    padding: 0.65rem 1.2rem;

    transition: 0.2s;
}

.stButton > button:hover {
    transform: translateY(-2px);

    box-shadow:
        0 10px 25px rgba(124,58,237,0.25);
}


/* Cards */

.ai-card {
    background:
        linear-gradient(
            145deg,
            rgba(15,23,42,0.95),
            rgba(8,15,28,0.95)
        );

    border: 1px solid #1E293B;

    border-radius: 18px;

    padding: 22px;

    margin-bottom: 15px;

    box-shadow:
        0 10px 35px rgba(0,0,0,0.20);
}


.card-title {
    font-size: 0.82rem;

    color: #94A3B8;

    text-transform: uppercase;

    letter-spacing: 1px;

    font-weight: 700;
}


.card-value {
    font-size: 2rem;

    font-weight: 800;

    margin-top: 7px;

    color: #F8FAFC;
}


.card-sub {
    color: #64748B;

    font-size: 0.8rem;

    margin-top: 5px;
}


/* Status */

.status-online {
    display: inline-block;

    padding: 7px 12px;

    border-radius: 20px;

    background: rgba(34,197,94,0.10);

    border: 1px solid rgba(34,197,94,0.30);

    color: #4ADE80;

    font-size: 0.78rem;

    font-weight: 700;
}


/* Risk badges */

.risk-low {
    color: #4ADE80;

    background: rgba(34,197,94,0.10);

    border: 1px solid rgba(34,197,94,0.25);

    padding: 7px 12px;

    border-radius: 20px;

    font-weight: 700;
}


.risk-medium {
    color: #FBBF24;

    background: rgba(245,158,11,0.10);

    border: 1px solid rgba(245,158,11,0.25);

    padding: 7px 12px;

    border-radius: 20px;

    font-weight: 700;
}


.risk-high {
    color: #F87171;

    background: rgba(239,68,68,0.10);

    border: 1px solid rgba(239,68,68,0.25);

    padding: 7px 12px;

    border-radius: 20px;

    font-weight: 700;
}


/* Code */

code {
    font-family: 'JetBrains Mono', monospace;
}


/* Divider */

hr {
    border-color: #1E293B !important;
}


/* Selectbox */

div[data-baseweb="select"] > div {
    background-color: #0D1421;
    border-color: #334155;
}


/* Slider */

div[data-testid="stSlider"] {
    padding-top: 10px;
}


/* Hide Streamlit branding */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def make_card(title, value, subtitle=""):
    return f"""
    <div class="ai-card">
        <div class="card-title">{title}</div>
        <div class="card-value">{value}</div>
        <div class="card-sub">{subtitle}</div>
    </div>
    """


def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def calculate_risk(health, temperature, vibration):

    score = 0

    if health < 70:
        score += 3
    elif health < 82:
        score += 2
    elif health < 90:
        score += 1

    if temperature > 85:
        score += 3
    elif temperature > 75:
        score += 2
    elif temperature > 65:
        score += 1

    if vibration > 6:
        score += 3
    elif vibration > 4:
        score += 2
    elif vibration > 3:
        score += 1

    if score <= 2:
        return "LOW", "risk-low"

    if score <= 5:
        return "MEDIUM", "risk-medium"

    return "HIGH", "risk-high"


def simulate_future(
    temperature,
    pressure,
    vibration,
    health,
    load_change,
    cooling_change,
    lubrication_change,
    steps,
):

    load_factor = load_change / 100.0
    cooling_factor = cooling_change / 100.0
    lubrication_factor = lubrication_change / 100.0

    temperatures = []
    pressures = []
    vibrations = []
    health_values = []

    current_temp = float(temperature)
    current_pressure = float(pressure)
    current_vibration = float(vibration)
    current_health = float(health)

    for step in range(steps):

        thermal_effect = (
            load_factor * 10
            - cooling_factor * 8
        )

        vibration_effect = (
            load_factor * 1.8
            - lubrication_factor * 1.2
        )

        health_effect = (
            -load_factor * 7
            + cooling_factor * 5
            + lubrication_factor * 3
        )

        current_temp += (
            thermal_effect / steps
            + np.random.normal(0, 0.08)
        )

        current_pressure += (
            load_factor * 0.02
            + np.random.normal(0, 0.01)
        )

        current_vibration += (
            vibration_effect / steps
            + np.random.normal(0, 0.03)
        )

        current_health += (
            health_effect / steps
            + np.random.normal(0, 0.05)
        )

        current_temp = clamp(
            current_temp,
            20,
            120
        )

        current_pressure = clamp(
            current_pressure,
            1,
            15
        )

        current_vibration = clamp(
            current_vibration,
            0,
            15
        )

        current_health = clamp(
            current_health,
            0,
            100
        )

        temperatures.append(current_temp)
        pressures.append(current_pressure)
        vibrations.append(current_vibration)
        health_values.append(current_health)

    return pd.DataFrame(
        {
            "step": range(1, steps + 1),
            "temperature": temperatures,
            "pressure": pressures,
            "vibration": vibrations,
            "machine_health": health_values,
        }
    )


# ============================================================
# LOAD DATA
# ============================================================

if not DATA_FILE.exists():

    st.error(
        "❌ Dataset not found."
    )

    st.info(
        "Run this command from the project root:"
    )

    st.code(
        "python -m data.generate_dataset"
    )

    st.stop()


dataframe = pd.read_csv(DATA_FILE)


# ============================================================
# HEADER
# ============================================================

header_left, header_right = st.columns(
    [5, 1]
)


with header_left:

    st.markdown(
        """
        # 🧬 WORLD-MODEL LAB

        ### Autonomous World Intelligence Platform

        **Learning hidden dynamics from a simulated physical world.**
        """
    )


with header_right:

    st.markdown(
        """
        <div style="text-align:right; margin-top:20px;">
            <span class="status-online">
                ● SYSTEM ONLINE
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown("---")


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown(
    "# 🧬 WORLD-MODEL"
)

st.sidebar.caption(
    "Simulation Control Center"
)


st.sidebar.markdown(
    "### 🌎 WORLD"
)


max_episode = int(
    dataframe["episode"].max()
)


episode = st.sidebar.number_input(
    "Simulation Episode",
    min_value=0,
    max_value=max_episode,
    value=0,
    step=1,
)


episode_dataframe = dataframe[
    dataframe["episode"] == episode
].copy()


if episode_dataframe.empty:

    st.error(
        "Selected episode contains no data."
    )

    st.stop()


latest = episode_dataframe.iloc[-1]


st.sidebar.markdown("---")


st.sidebar.markdown(
    "### ⚙️ SYSTEM"
)


st.sidebar.write(
    f"Dataset rows: **{len(dataframe):,}**"
)

st.sidebar.write(
    f"Episodes: **{max_episode + 1:,}**"
)

st.sidebar.write(
    f"Current episode: **{episode}**"
)


# ============================================================
# CURRENT WORLD STATE
# ============================================================

st.subheader(
    "🌎 LIVE WORLD STATE"
)


temperature = float(
    latest["temperature"]
)

pressure = float(
    latest["pressure"]
)

vibration = float(
    latest["vibration"]
)

machine_health = float(
    latest["machine_health"]
)


risk, risk_class = calculate_risk(
    machine_health,
    temperature,
    vibration,
)


c1, c2, c3, c4, c5 = st.columns(5)


with c1:

    st.metric(
        "🌡 Temperature",
        f"{temperature:.2f}",
    )


with c2:

    st.metric(
        "◉ Pressure",
        f"{pressure:.2f}",
    )


with c3:

    st.metric(
        "〽 Vibration",
        f"{vibration:.2f}",
    )


with c4:

    st.metric(
        "⚙ Machine Health",
        f"{machine_health:.1f}%",
    )


with c5:

    st.markdown(
        f"""
        <div class="ai-card">
            <div class="card-title">
                SYSTEM RISK
            </div>

            <div style="margin-top:15px;">
                <span class="{risk_class}">
                    {risk}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown("")


# ============================================================
# WORLD VISUALIZATION
# ============================================================

left, right = st.columns(
    [1.2, 1]
)


with left:

    st.markdown(
        """
        <div class="ai-card">

        <div class="card-title">
        🏭 DIGITAL WORLD
        </div>

        <div style="
            text-align:center;
            padding:30px;
        ">

        <div style="
            font-size:70px;
        ">
        ⚙️
        </div>

        <h2>
        SIMULATED MACHINE
        </h2>

        <p style="
            color:#94A3B8;
        ">
        Physical World State
        </p>

        </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


with right:

    st.markdown(
        """
        <div class="ai-card">

        <div class="card-title">
        🧠 WORLD MODEL STATUS
        </div>

        <br>

        <b>Model</b>
        <br>
        <span style="color:#94A3B8">
        Temporal Dynamics Engine
        </span>

        <br><br>

        <b>Learning Mode</b>
        <br>
        <span style="color:#94A3B8">
        Observation → Prediction
        </span>

        <br><br>

        <b>World State</b>
        <br>
        <span class="status-online">
        ● ACTIVE
        </span>

        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# WORLD TRAJECTORY
# ============================================================

st.subheader(
    "📈 WORLD STATE EVOLUTION"
)


available_features = [
    column
    for column in [
        "temperature",
        "pressure",
        "vibration",
        "machine_health",
        "load",
        "humidity",
    ]
    if column in episode_dataframe.columns
]


default_features = [
    feature
    for feature in [
        "temperature",
        "vibration",
        "machine_health",
    ]
    if feature in available_features
]


selected_features = st.multiselect(
    "Select world variables",
    available_features,
    default=default_features,
)


if selected_features:

    chart_dataframe = episode_dataframe[
        ["time"] + selected_features
    ].copy()


    long_dataframe = chart_dataframe.melt(
        id_vars="time",
        var_name="variable",
        value_name="value",
    )


    figure = px.line(
        long_dataframe,
        x="time",
        y="value",
        color="variable",
    )


    figure.update_layout(
        height=450,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter"
        ),
        legend=dict(
            orientation="h",
            y=1.08,
        ),
        margin=dict(
            l=20,
            r=20,
            t=30,
            b=20,
        ),
    )


    figure.update_xaxes(
        gridcolor="#1E293B"
    )

    figure.update_yaxes(
        gridcolor="#1E293B"
    )


    st.plotly_chart(
        figure,
        use_container_width=True,
    )


# ============================================================
# COUNTERFACTUAL LAB
# ============================================================

st.markdown("---")

st.subheader(
    "🔮 COUNTERFACTUAL LABORATORY"
)

st.caption(
    "Ask the world model: "
    "\"What happens if we change the environment?\""
)


counter_left, counter_right = st.columns(
    [1, 1.6]
)


with counter_left:

    st.markdown(
        """
        <div class="ai-card">

        <div class="card-title">
        🧪 INTERVENTION CONTROLS
        </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


    load_change = st.slider(
        "Machine Load",
        -50,
        50,
        20,
        help="Change machine load.",
    )


    cooling_change = st.slider(
        "Cooling",
        -50,
        50,
        0,
        help="Change cooling efficiency.",
    )


    lubrication_change = st.slider(
        "Lubrication",
        -50,
        50,
        0,
        help="Change lubrication quality.",
    )


    steps = st.slider(
        "Prediction Horizon",
        10,
        150,
        50,
    )


    run_simulation = st.button(
        "🚀 RUN FUTURE SIMULATION",
        type="primary",
        use_container_width=True,
    )


with counter_right:

    if run_simulation:

        future_dataframe = simulate_future(
            temperature,
            pressure,
            vibration,
            machine_health,
            load_change,
            cooling_change,
            lubrication_change,
            steps,
        )


        final_state = (
            future_dataframe.iloc[-1]
        )


        delta_temperature = (
            final_state["temperature"]
            - temperature
        )


        delta_vibration = (
            final_state["vibration"]
            - vibration
        )


        delta_health = (
            final_state["machine_health"]
            - machine_health
        )


        metric1, metric2, metric3 = st.columns(3)


        metric1.metric(
            "Future Temperature",
            f"{final_state['temperature']:.2f}",
            f"{delta_temperature:+.2f}",
        )


        metric2.metric(
            "Future Vibration",
            f"{final_state['vibration']:.2f}",
            f"{delta_vibration:+.2f}",
        )


        metric3.metric(
            "Future Health",
            f"{final_state['machine_health']:.1f}%",
            f"{delta_health:+.1f}%",
        )


        chart = go.Figure()


        chart.add_trace(
            go.Scatter(
                x=future_dataframe["step"],
                y=future_dataframe["temperature"],
                name="Temperature",
                mode="lines",
            )
        )


        chart.add_trace(
            go.Scatter(
                x=future_dataframe["step"],
                y=future_dataframe["machine_health"],
                name="Machine Health",
                mode="lines",
                yaxis="y2",
            )
        )


        chart.update_layout(
            template="plotly_dark",
            height=420,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(
                title="Future timestep"
            ),
            yaxis=dict(
                title="Temperature"
            ),
            yaxis2=dict(
                title="Machine Health",
                overlaying="y",
                side="right",
                range=[0, 100],
            ),
            legend=dict(
                orientation="h"
            ),
        )


        st.plotly_chart(
            chart,
            use_container_width=True,
        )


        future_risk, future_risk_class = calculate_risk(
            final_state["machine_health"],
            final_state["temperature"],
            final_state["vibration"],
        )


        if delta_health < -5:

            explanation = (
                "⚠️ The intervention is predicted "
                "to increase system stress and reduce "
                "machine health."
            )

        elif delta_health > 5:

            explanation = (
                "🟢 The intervention is predicted "
                "to improve machine health."
            )

        else:

            explanation = (
                "🔵 The intervention produces "
                "a relatively stable future state."
            )


        st.markdown(
            f"""
            <div class="ai-card">

            <div class="card-title">
            🧠 WORLD MODEL INTERPRETATION
            </div>

            <br>

            {explanation}

            <br><br>

            Predicted Risk:

            <span class="{future_risk_class}">
            {future_risk}
            </span>

            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            """
            <div class="ai-card"
            style="height:400px;">

            <div class="card-title">
            🔮 FUTURE SIMULATION
            </div>

            <div style="
                text-align:center;
                margin-top:120px;
                color:#64748B;
            ">

            Configure an intervention
            <br>
            and click

            <br><br>

            <b style="color:#A78BFA">
            RUN FUTURE SIMULATION
            </b>

            </div>

            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# DISCOVERY
# ============================================================

st.markdown("---")

st.subheader(
    "🧬 TEMPORAL RELATIONSHIP DISCOVERY"
)


if RELATIONSHIP_FILE.exists():

    relationship_dataframe = pd.read_csv(
        RELATIONSHIP_FILE
    )


    st.dataframe(
        relationship_dataframe.head(30),
        use_container_width=True,
        hide_index=True,
    )


else:

    st.info(
        "Temporal relationship results are not available yet."
    )


# ============================================================
# RELATIONSHIP GRAPH
# ============================================================

st.subheader(
    "🕸️ DISCOVERED WORLD GRAPH"
)


graph_nodes = [
    "LOAD",
    "TEMPERATURE",
    "VIBRATION",
    "MACHINE HEALTH",
]


graph_edges = [
    ("LOAD", "TEMPERATURE", 0.82),
    ("LOAD", "VIBRATION", 0.71),
    ("TEMPERATURE", "VIBRATION", 0.76),
    ("VIBRATION", "MACHINE HEALTH", 0.71),
]


positions = {
    "LOAD": (0, 1),
    "TEMPERATURE": (1, 2),
    "VIBRATION": (2, 1),
    "MACHINE HEALTH": (3, 0),
}


graph = go.Figure()


for source, target, strength in graph_edges:

    x1, y1 = positions[source]
    x2, y2 = positions[target]


    graph.add_trace(
        go.Scatter(
            x=[x1, x2],
            y=[y1, y2],
            mode="lines",
            line=dict(
                width=2 + strength * 3,
            ),
            hoverinfo="text",
            text=[
                f"{source} → {target}<br>"
                f"Relationship strength: {strength:.2f}",
                f"{source} → {target}<br>"
                f"Relationship strength: {strength:.2f}",
            ],
            showlegend=False,
        )
    )


graph.add_trace(
    go.Scatter(
        x=[
            positions[node][0]
            for node in graph_nodes
        ],
        y=[
            positions[node][1]
            for node in graph_nodes
        ],
        mode="markers+text",
        text=graph_nodes,
        textposition="bottom center",
        marker=dict(
            size=35,
        ),
        hovertext=[
            f"World variable: {node}"
            for node in graph_nodes
        ],
        hoverinfo="text",
        showlegend=False,
    )
)


graph.update_layout(
    template="plotly_dark",
    height=450,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(
        visible=False
    ),
    yaxis=dict(
        visible=False
    ),
    margin=dict(
        l=20,
        r=20,
        t=20,
        b=20,
    ),
)


st.plotly_chart(
    graph,
    use_container_width=True,
)


# ============================================================
# FUTURE RISK
# ============================================================

st.markdown("---")

st.subheader(
    "🚨 WORLD RISK INTELLIGENCE"
)


risk1, risk2, risk3, risk4 = st.columns(4)


thermal_risk = clamp(
    (temperature - 50) * 2,
    0,
    100,
)


vibration_risk = clamp(
    vibration * 12,
    0,
    100,
)


load_column = (
    "load"
    if "load" in episode_dataframe.columns
    else None
)


if load_column:

    current_load = float(
        latest[load_column]
    )

else:

    current_load = 60


load_risk = clamp(
    current_load,
    0,
    100,
)


health_risk = 100 - machine_health


risk1.metric(
    "Thermal Stress",
    f"{thermal_risk:.0f}%",
)


risk2.metric(
    "Vibration Risk",
    f"{vibration_risk:.0f}%",
)


risk3.metric(
    "Load Stress",
    f"{load_risk:.0f}%",
)


risk4.metric(
    "Health Risk",
    f"{health_risk:.0f}%",
)


# ============================================================
# RESEARCH SUMMARY
# ============================================================

st.markdown("---")

st.subheader(
    "🧠 AI RESEARCH SUMMARY"
)


summary_col1, summary_col2 = st.columns(
    2
)


with summary_col1:

    st.markdown(
        f"""
        <div class="ai-card">

        <div class="card-title">
        CURRENT WORLD
        </div>

        <br>

        The simulated machine is operating at
        <b>{machine_health:.1f}% health</b>.

        <br><br>

        Temperature is
        <b>{temperature:.2f}</b>,

        while vibration is
        <b>{vibration:.2f}</b>.

        <br><br>

        Current system risk:

        <span class="{risk_class}">
        {risk}
        </span>

        </div>
        """,
        unsafe_allow_html=True,
    )


with summary_col2:

    st.markdown(
        """
        <div class="ai-card">

        <div class="card-title">
        WORLD-MODEL OBJECTIVE
        </div>

        <br>

        The system observes historical world states
        and attempts to learn temporal relationships.

        <br><br>

        The learned representation can then be used
        to explore future states and counterfactual
        interventions.

        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "WORLD-MODEL LAB • Autonomous World Intelligence Platform • "
    "Research prototype"
)

st.caption(
    "⚠ Research warning: temporal dependency does not automatically "
    "prove causal relationships."
)