import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="Air Quality Alternatives Tool",
    page_icon="🌬️",
    layout="wide",
)

st.markdown(
    """
<style>
:root {
  --blue-900: #0b2545;
  --blue-700: #134074;
  --blue-500: #3b82c4;
  --blue-100: #e7f1ff;
  --orange-500: #f08a24;
}
.stApp {
  background: linear-gradient(180deg, #f6fbff 0%, #ecf5ff 100%);
}
h1, h2, h3, h4 {
  color: var(--blue-900);
}
div[data-baseweb="tab-list"] button {
  color: var(--blue-700);
}
div[data-baseweb="tab-list"] button[aria-selected="true"] {
  color: white !important;
  background-color: var(--blue-700) !important;
  border-radius: 8px;
}
div[data-testid="stMetric"] {
  border: 1px solid #cfe3ff;
  background: #f9fcff;
  border-radius: 10px;
  padding: 8px;
}
</style>
""",
    unsafe_allow_html=True,
)

st.title("Air Quality Decision Tool: Data Center Backup Power Scenario")
st.markdown(
    """
Compare two engineering alternatives for backup power emissions near a residential area
using a simplified Gaussian plume model with adjustable assumptions.
"""
)


def sigma_y_pasquill_d(x_m: np.ndarray) -> np.ndarray:
    """Approximate horizontal dispersion parameter for neutral stability."""
    x_safe = np.maximum(x_m, 1.0)
    return 0.08 * x_safe * (1 + 0.0001 * x_safe) ** (-0.5)


def sigma_z_pasquill_d(x_m: np.ndarray) -> np.ndarray:
    """Approximate vertical dispersion parameter for neutral stability."""
    x_safe = np.maximum(x_m, 1.0)
    return 0.06 * x_safe * (1 + 0.0015 * x_safe) ** (-0.5)


def gaussian_centerline_ground(
    q_g_s: float, u_m_s: float, h_m: float, x_m: np.ndarray
) -> np.ndarray:
    """
    Simplified ground-level centerline concentration for a point source.
    Output units: g/m^3 when q is g/s.
    """
    sy = sigma_y_pasquill_d(x_m)
    sz = sigma_z_pasquill_d(x_m)
    u_safe = max(u_m_s, 0.1)
    prefactor = q_g_s / (np.pi * u_safe * sy * sz)
    reflection_term = np.exp(-(h_m**2) / (2 * sz**2))
    return prefactor * reflection_term


def indoor_steady_state(c_out_ug_m3: np.ndarray, ach_h: float) -> np.ndarray:
    """
    Very simple single-zone indoor estimate.
    Assumes infiltration factor decreases with higher ventilation/air exchange.
    """
    ach_safe = max(ach_h, 0.1)
    infiltration_factor = 0.8 / (1 + 0.15 * ach_safe)
    return c_out_ug_m3 * infiltration_factor


def build_alternative_profiles(
    q_nox_base: float,
    q_dpm_base: float,
    u_m_s: float,
    h_base_m: float,
    dpf_eff: float,
    stack_raise_m: float,
    bess_share: float,
    x_m: np.ndarray,
) -> dict:
    # Alternative 1: DPF + stack raise
    q_nox_alt1 = q_nox_base * (1 - 0.15 * dpf_eff)
    q_dpm_alt1 = q_dpm_base * (1 - dpf_eff)
    h_alt1 = h_base_m + stack_raise_m

    # Alternative 2: replace diesel share with BESS
    q_nox_alt2 = q_nox_base * (1 - bess_share)
    q_dpm_alt2 = q_dpm_base * (1 - bess_share)
    h_alt2 = h_base_m

    alt1_nox = gaussian_centerline_ground(q_nox_alt1, u_m_s, h_alt1, x_m) * 1e6
    alt1_dpm = gaussian_centerline_ground(q_dpm_alt1, u_m_s, h_alt1, x_m) * 1e6
    alt2_nox = gaussian_centerline_ground(q_nox_alt2, u_m_s, h_alt2, x_m) * 1e6
    alt2_dpm = gaussian_centerline_ground(q_dpm_alt2, u_m_s, h_alt2, x_m) * 1e6

    return {
        "alt1_nox": alt1_nox,
        "alt1_dpm": alt1_dpm,
        "alt2_nox": alt2_nox,
        "alt2_dpm": alt2_dpm,
    }


with st.sidebar:
    st.header("Adjustable Inputs")
    st.caption("Set assumptions used across both alternatives.")

    q_nox_base = st.number_input(
        "Base NOx emission rate (g/s)", min_value=0.1, value=120.0, step=1.0
    )
    q_dpm_base = st.number_input(
        "Base DPM emission rate (g/s)", min_value=0.01, value=12.0, step=0.1
    )
    u_m_s = st.slider("Wind speed (m/s)", min_value=0.5, max_value=12.0, value=3.0)
    h_base_m = st.slider("Current stack height (m)", min_value=10, max_value=80, value=30)
    ventilation_ach = st.slider(
        "Residential ventilation / air exchange (ACH)", min_value=0.2, max_value=8.0, value=1.0
    )

    st.subheader("Alternative 1 assumptions")
    dpf_eff = st.slider(
        "DPF control efficiency for DPM (fraction)",
        min_value=0.0,
        max_value=0.99,
        value=0.9,
        step=0.01,
    )
    stack_raise_m = st.slider(
        "Stack height increase (m)", min_value=0.0, max_value=30.0, value=10.0, step=1.0
    )

    st.subheader("Alternative 2 assumptions")
    bess_share = st.slider(
        "Diesel capacity replaced by BESS (fraction)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
    )

# Shared modeling grid
x_m = np.linspace(50, 2000, 160)
profiles = build_alternative_profiles(
    q_nox_base=q_nox_base,
    q_dpm_base=q_dpm_base,
    u_m_s=u_m_s,
    h_base_m=h_base_m,
    dpf_eff=dpf_eff,
    stack_raise_m=stack_raise_m,
    bess_share=bess_share,
    x_m=x_m,
)

dist_target_m = 1000.0
idx_target = np.argmin(np.abs(x_m - dist_target_m))

alt1_indoor_dpm = indoor_steady_state(profiles["alt1_dpm"], ventilation_ach)
alt2_indoor_dpm = indoor_steady_state(profiles["alt2_dpm"], ventilation_ach)
alt1_indoor_nox = indoor_steady_state(profiles["alt1_nox"], ventilation_ach)
alt2_indoor_nox = indoor_steady_state(profiles["alt2_nox"], ventilation_ach)

tab1, tab2, tab3 = st.tabs(
    [
        "Alternative 1: DPF + Stack Raise",
        "Alternative 2: 50% BESS Replacement",
        "Comparison, MCDA, and Cost",
    ]
)


with tab1:
    st.subheader("Alternative 1 outcomes")
    st.markdown(
        """
This option combines source control (DPF for DPM) and improved dispersion (higher stack).
"""
    )

    df_alt1 = pd.DataFrame(
        {
            "Distance (m)": x_m,
            "NOx Outdoor (ug/m3)": profiles["alt1_nox"],
            "DPM Outdoor (ug/m3)": profiles["alt1_dpm"],
            "NOx Indoor (ug/m3)": alt1_indoor_nox,
            "DPM Indoor (ug/m3)": alt1_indoor_dpm,
        }
    )

    fig_alt1 = px.line(
        df_alt1.melt("Distance (m)", var_name="Metric", value_name="Concentration"),
        x="Distance (m)",
        y="Concentration",
        color="Metric",
        title="Alternative 1 Concentration Profiles",
        color_discrete_sequence=["#134074", "#f08a24", "#3b82c4", "#fb923c"],
    )
    st.plotly_chart(fig_alt1, use_container_width=True)

    st.dataframe(df_alt1.head(12), use_container_width=True)
    st.caption("Table preview shown for first distances; full data available in chart.")


with tab2:
    st.subheader("Alternative 2 outcomes")
    st.markdown(
        """
This option reduces local diesel emissions by replacing part of diesel backup
with battery storage for short outages.
"""
    )

    df_alt2 = pd.DataFrame(
        {
            "Distance (m)": x_m,
            "NOx Outdoor (ug/m3)": profiles["alt2_nox"],
            "DPM Outdoor (ug/m3)": profiles["alt2_dpm"],
            "NOx Indoor (ug/m3)": alt2_indoor_nox,
            "DPM Indoor (ug/m3)": alt2_indoor_dpm,
        }
    )

    fig_alt2 = px.line(
        df_alt2.melt("Distance (m)", var_name="Metric", value_name="Concentration"),
        x="Distance (m)",
        y="Concentration",
        color="Metric",
        title="Alternative 2 Concentration Profiles",
        color_discrete_sequence=["#134074", "#f08a24", "#3b82c4", "#fb923c"],
    )
    st.plotly_chart(fig_alt2, use_container_width=True)

    st.dataframe(df_alt2.head(12), use_container_width=True)
    st.caption("Table preview shown for first distances; full data available in chart.")


with tab3:
    st.subheader("Decision Comparison with Your MCDA and Cost Estimate")
    st.markdown(
        """
Interpretive outputs compare both alternatives at a representative neighborhood distance
of 1000 m downwind, then combine with your fixed MCDA scoring table.
"""
    )

    alt1_dpm_1000 = float(profiles["alt1_dpm"][idx_target])
    alt2_dpm_1000 = float(profiles["alt2_dpm"][idx_target])
    alt1_nox_1000 = float(profiles["alt1_nox"][idx_target])
    alt2_nox_1000 = float(profiles["alt2_nox"][idx_target])

    # User-provided MCDA matrix
    mcda_df = pd.DataFrame(
        {
            "Criteria": [
                "Technical Effectiveness",
                "Public Health and Safety",
                "Environmental Considerations",
                "Cost and Practicality",
                "Total",
            ],
            "Weight": [0.20, 0.40, 0.25, 0.15, 1.00],
            "Alternative 1 (Increase stack height)": [5, 4, 4, 3, None],
            "Alternative 1 Weighted": [1.00, 1.60, 1.00, 0.45, 4.05],
            "Alternative 2 (BESS)": [3, 5, 3, 2, None],
            "Alternative 2 Weighted": [0.60, 2.00, 0.75, 0.30, 3.65],
        }
    )
    alt1_mcda = 4.05
    alt2_mcda = 3.65

    summary_df = pd.DataFrame(
        {
            "Metric": [
                "NOx @1000m (ug/m3)",
                "DPM @1000m (ug/m3)",
                "MCDA total score (from your table)",
                "Estimated total cost (range)",
            ],
            "Alternative 1": [
                alt1_nox_1000,
                alt1_dpm_1000,
                alt1_mcda,
                "$315K - $680K",
            ],
            "Alternative 2": [
                alt2_nox_1000,
                alt2_dpm_1000,
                alt2_mcda,
                "$3.94M - $5.88M",
            ],
        }
    )
    st.dataframe(summary_df, use_container_width=True)

    winner = "Alternative 1" if alt1_mcda >= alt2_mcda else "Alternative 2"
    st.metric("MCDA Recommendation", winner)

    st.markdown("### MCDA Table (Provided)")
    st.dataframe(mcda_df, use_container_width=True)

    st.markdown("### Cost Estimate Table (Provided)")
    cost_df = pd.DataFrame(
        {
            "Category": [
                "Capital Equipment",
                "Installation and Construction",
                "Permitting and Compliance",
                "Annual O&M",
                "Estimated Total",
            ],
            "Alternative 1": [
                "$200K - $450K",
                "$100K - $200K",
                "$15K - $30K",
                "$20K - $40K",
                "$315K - $680K",
            ],
            "Alternative 2": [
                "$3.5M - $5M",
                "$400K - $800K",
                "$40K - $80K",
                "$40K - $90K",
                "$3.94M - $5.88M",
            ],
        }
    )
    st.dataframe(cost_df, use_container_width=True)

    # Side-by-side concentration comparison chart
    compare_df = pd.DataFrame(
        {
            "Distance (m)": x_m,
            "Alt1 DPM": profiles["alt1_dpm"],
            "Alt2 DPM": profiles["alt2_dpm"],
            "Alt1 NOx": profiles["alt1_nox"],
            "Alt2 NOx": profiles["alt2_nox"],
        }
    )
    fig_compare = px.line(
        compare_df.melt("Distance (m)", var_name="Series", value_name="ug/m3"),
        x="Distance (m)",
        y="ug/m3",
        color="Series",
        title="Outdoor concentration comparison by distance",
        color_discrete_sequence=["#f08a24", "#fb923c", "#134074", "#3b82c4"],
    )
    st.plotly_chart(fig_compare, use_container_width=True)

    # Sensitivity: vary wind speed +/- 50%
    wind_values = np.linspace(max(0.5, 0.5 * u_m_s), 1.5 * u_m_s, 20)
    sens_rows = []
    for ws in wind_values:
        p = build_alternative_profiles(
            q_nox_base=q_nox_base,
            q_dpm_base=q_dpm_base,
            u_m_s=float(ws),
            h_base_m=h_base_m,
            dpf_eff=dpf_eff,
            stack_raise_m=stack_raise_m,
            bess_share=bess_share,
            x_m=x_m,
        )
        sens_rows.append(
            {
                "Wind speed (m/s)": ws,
                "Alt1 DPM @1000m": p["alt1_dpm"][idx_target],
                "Alt2 DPM @1000m": p["alt2_dpm"][idx_target],
            }
        )
    sens_df = pd.DataFrame(sens_rows)
    fig_sens = px.line(
        sens_df.melt("Wind speed (m/s)", var_name="Alternative", value_name="DPM (ug/m3)"),
        x="Wind speed (m/s)",
        y="DPM (ug/m3)",
        color="Alternative",
        title="Sensitivity chart: Wind speed vs DPM at neighborhood",
        color_discrete_sequence=["#134074", "#f08a24"],
    )
    st.plotly_chart(fig_sens, use_container_width=True)

st.info(
    "Model note: This is a screening-level tool using simplified Gaussian plume assumptions "
    "(neutral stability, centerline ground concentration). Use detailed regulatory modeling "
    "for permitting/compliance decisions."
)
