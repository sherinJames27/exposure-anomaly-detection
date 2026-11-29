
import streamlit as st
import pandas as pd
from pathlib import Path

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Exposure Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results" / "model_evaluation"


# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    paths = {
        "overall": RESULTS_DIR / "overall_model_comparison.csv",
        "concentration": RESULTS_DIR / "concentration_comparison.csv",
        "concentration_range": RESULTS_DIR / "concentration_range_comparison.csv",
        "segment_summary": RESULTS_DIR / "segment_summary.csv",
        "segment_wise": RESULTS_DIR / "segment_wise_comparison.csv",

        "lof": BASE_DIR / "notebooks" / "results" / "lof" / "lof_test_predictions.csv",
        "if": BASE_DIR / "results" / "isolation_forest" / "isolation_forest_test_predictions.csv",
        "svm": BASE_DIR / "results" / "one_class_svm" / "one_class_svm_test_predictions.csv"
    }

    loaded = {}

    for name, path in paths.items():
        if path.exists():
            loaded[name] = pd.read_csv(path)
        else:
            loaded[name] = None

    return loaded


data = load_data()


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 5% 5%, rgba(93,65,190,0.15), transparent 30%),
        radial-gradient(circle at 95% 10%, rgba(0,150,255,0.10), transparent 30%),
        #080d1b;
    color: #edf1ff;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

[data-testid="stSidebar"] {
    background: #10172b;
    border-right: 1px solid #293456;
}

[data-testid="stSidebar"] * {
    color: #e8edff;
}
/* Active navigation indicator */
[data-testid="stSidebar"] button[kind="tertiary"]:has-text("●") {
    background-color: rgba(52, 152, 219, 0.12) !important;
    border-left: 3px solid #3498db !important;
}

h1, h2, h3 {
    color: #f1f3ff !important;
}

p, label {
    color: #c3cce4;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #18213a, #10182c);
    border: 1px solid #303e65;
    border-radius: 16px;
    padding: 18px;
    transition: 0.25s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    border-color: #8974ff;
    box-shadow: 0 8px 25px rgba(100,80,255,0.16);
}

[data-testid="stMetricLabel"] {
    color: #9eadd0 !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

.stButton > button {
    background: linear-gradient(90deg, #6848d8, #168bd5);
    color: white;
    border: none;
    border-radius: 10px;
}

[data-baseweb="select"] > div {
    background-color: #151e35;
    border-color: #39466d;
}

[data-testid="stDataFrame"] {
    border: 1px solid #303e65;
    border-radius: 12px;
}

hr {
    border-color: #293456;
}

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.main .block-container {
    animation: fadeIn 0.6s ease;
}

.footer {
    text-align: center;
    color: #7181a7;
    font-size: 12px;
    padding-top: 30px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# REUSABLE FUNCTIONS
# ==================================================

def page_header(title, subtitle):

    st.title(title)
    st.caption(subtitle)


def metric_row(values):

    columns = st.columns(len(values))

    for column, (label, value) in zip(columns, values):
        with column:
            st.metric(label, value)



# ==================================================
# SIDEBAR
# ==================================================
st.markdown("""
<style>

/* Normal navigation buttons */
[data-testid="stSidebar"] button[kind="tertiary"] {
    background-color: transparent !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    color: inherit !important;
    box-shadow: none !important;
    border-radius: 8px !important;
}

/* Hover effect */
[data-testid="stSidebar"] button[kind="tertiary"]:hover {
    background-color: rgba(52, 152, 219, 0.08) !important;
    border: 1px solid #3498db !important;
    color: #3498db !important;
}

/* Remove focus shadow */
[data-testid="stSidebar"] button[kind="tertiary"]:focus {
    box-shadow: none !important;
}

</style>
""", unsafe_allow_html=True)

if "page" not in st.session_state:
    st.session_state.page = "Home"

with st.sidebar:

    st.title("⚡ EXPOSURE AI")
    st.caption("ANOMALY MONITORING SYSTEM")

    st.divider()

    st.markdown("### NAVIGATION")

    pages = [
        "Home",
        "Dataset Overview",
        "Anomaly Detection",
        "Model Comparison"
    ]

    for p in pages:

        label = f"●  {p}" if st.session_state.page == p else p

        if st.button(
            label,
            key=f"nav_{p}",
            use_container_width=True,
            type="tertiary"
        ):
            st.session_state.page = p
            st.rerun()

    page = st.session_state.page

    st.divider()

    st.success("Dashboard Active")
    st.caption("H₂S SENSOR ANALYTICS")
    st.caption("SIH26118")

# ==================================================
# HOME
# ==================================================

if page == "Home":

    st.title("⚡ Exposure Intelligence")

    st.subheader("Intelligent Sensor Analytics")

    st.write(
        "Monitor sensor patterns, explore anomaly predictions "
        "and compare intelligent detection models."
    )

    st.divider()

    metric_row([
        ("Dataset Records", "654,440"),
        ("H₂S Records", "126,142"),
        ("Detection Models", "3"),
        ("Test Observations", "47,555")
    ])

    st.divider()

    st.subheader("Detection Models")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🟣 LOF")
        st.write("Local Outlier Factor")
        st.caption("Density-based detection")

    with col2:
        st.markdown("### 🔵 Isolation Forest")
        st.write("Isolation Forest")
        st.caption("Tree-based detection")

    with col3:
        st.markdown("### 🟢 One-Class SVM")
        st.write("One-Class SVM")
        st.caption("Boundary-based detection")

    st.divider()

    st.subheader("Explore Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("📡 Dataset Overview\n\nExplore sensor data and features.")

    with col2:
        st.info("🔍 Anomaly Detection\n\nInspect model predictions.")

    with col3:
        st.info("📊 Model Comparison\n\nCompare detection results.")

    st.warning(
        "The dataset contains laboratory sensor readings. "
        "Model-detected anomalies are statistical predictions, "
        "not verified workplace incidents."
    )


# ==================================================
# DATASET OVERVIEW
# ==================================================

elif page == "Dataset Overview":

    page_header(
        "📡 Dataset Overview",
        "Explore the sensor dataset and processed observations."
    )

    metric_row([
        ("Total Records", "654,440"),
        ("H₂S Records", "126,142"),
        ("Sensor Channels", "4"),
        ("Input Features", "6")
    ])

    st.divider()

    st.subheader("Sensor Channels")

    sensor_df = pd.DataFrame({
        "Sensor": [
            "Sensor 1",
            "Sensor 2",
            "Sensor 3",
            "Sensor 4"
        ],
        "Measurement": [
            "Gas sensor reading",
            "Gas sensor reading",
            "Gas sensor reading",
            "Gas sensor reading"
        ]
    })

    st.dataframe(
        sensor_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Environmental Features")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("💧 Humidity", "Humidity (%)")

    with col2:
        st.metric("🌡️ Temperature", "Temperature (°C)")

    st.divider()

    st.subheader("Training and Testing Data")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Training Data")
        st.metric("Observations", "78,587")
        st.metric("Segments", "35")

    with col2:
        st.markdown("#### Testing Data")
        st.metric("Observations", "47,555")
        st.metric("Segments", "21")

    st.divider()

    st.subheader("Model Input Features")

    features = pd.DataFrame({
        "Feature": [
            "Sensor1[ppm]",
            "Sensor2[ppm]",
            "Sensor3[ppm]",
            "Sensor4[ppm]",
            "Humidity[%]",
            "Temperature[C]"
        ]
    })

    st.dataframe(
        features,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Time, concentration, labels and segment identifiers "
        "are maintained separately from model input features."
    )

    st.info(
        "This dataset contains laboratory electronic sensor readings, "
        "not actual worker wristband measurements."
    )


# ==================================================
# ANOMALY DETECTION
# ==================================================

elif page == "Anomaly Detection":

    page_header(
        "🔍 Anomaly Detection",
        "Explore predictions generated by the detection models."
    )

    model_choice = st.selectbox(
        "Select Detection Model",
        [
            "Local Outlier Factor",
            "Isolation Forest",
            "One-Class SVM"
        ]
    )

    if model_choice == "Local Outlier Factor":

        selected_df = data["lof"]
        prediction_col = "LOF_100_Prediction"
        status_col = "LOF_100_Status"
        score_col = "LOF_100_Score"

    elif model_choice == "Isolation Forest":

        selected_df = data["if"]
        prediction_col = "Anomaly_Prediction"
        status_col = "Anomaly_Status"
        score_col = "Anomaly_Score"

    else:

        selected_df = data["svm"]
        prediction_col = "Anomaly_Prediction"
        status_col = "Anomaly_Status"
        score_col = "Anomaly_Score"

    if selected_df is None:

        st.error("Prediction file could not be found.")

    else:

        if "Segment_ID" in selected_df.columns:

            segment_options = ["All Segments"] + sorted(
                selected_df["Segment_ID"].dropna().unique().tolist()
            )

            selected_segment = st.selectbox(
                "Select Segment",
                segment_options
            )

            if selected_segment != "All Segments":

                display_df = selected_df[
                    selected_df["Segment_ID"] == selected_segment
                ].copy()

            else:

                display_df = selected_df.copy()

        else:

            display_df = selected_df.copy()

        total = len(display_df)

        normal_count = int(
            (display_df[prediction_col] == 1).sum()
        )

        anomaly_count = int(
            (display_df[prediction_col] == -1).sum()
        )

        normal_percentage = (
            normal_count / total * 100 if total else 0
        )

        anomaly_percentage = (
            anomaly_count / total * 100 if total else 0
        )

        st.divider()

        metric_row([
            ("Total Observations", f"{total:,}"),
            ("Normal Readings", f"{normal_count:,}"),
            ("Anomalies", f"{anomaly_count:,}"),
            ("Anomaly Rate", f"{anomaly_percentage:.2f}%")
        ])

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Prediction Distribution")

            chart_df = pd.DataFrame({
                "Category": ["Normal", "Anomaly"],
                "Count": [normal_count, anomaly_count]
            }).set_index("Category")

            st.bar_chart(chart_df)

        with col2:

            st.subheader("Detection Summary")

            st.metric(
                "Normal Observations",
                f"{normal_percentage:.2f}%"
            )

            st.metric(
                "Anomalous Observations",
                f"{anomaly_percentage:.2f}%"
            )

        st.divider()

        st.subheader("Prediction Records")

        display_columns = [
            col for col in [
                "Time[sec]",
                "True_concentration[ppm]",
                "Segment_ID",
                prediction_col,
                status_col,
                score_col
            ]
            if col in display_df.columns
        ]

        if display_columns:

            st.dataframe(
                display_df[display_columns].head(500),
                use_container_width=True,
                hide_index=True
            )

            st.caption("Displaying up to 500 prediction records.")

        st.info(
            "Anomaly predictions indicate statistically unusual sensor "
            "patterns. They are not verified exposure incidents."
        )


# ==================================================
# MODEL COMPARISON
# ==================================================

elif page == "Model Comparison":

    page_header(
        "📊 Model Comparison",
        "Compare the behaviour of all three anomaly detection models."
    )

    overall_df = data["overall"]
    concentration_df = data["concentration"]
    concentration_range_df = data["concentration_range"]
    segment_summary_df = data["segment_summary"]
    segment_wise_df = data["segment_wise"]

    if overall_df is None:

        st.error("Overall model comparison file could not be found.")

    else:

        st.subheader("Overall Model Comparison")

        st.dataframe(
            overall_df,
            use_container_width=True,
            hide_index=True
        )

        if (
            "Model" in overall_df.columns
            and "Anomaly (%)" in overall_df.columns
        ):

            st.subheader("Anomaly Rate Comparison")

            chart_df = overall_df[
                ["Model", "Anomaly (%)"]
            ].set_index("Model")

            st.bar_chart(chart_df)

        st.divider()

        if concentration_df is not None:

            st.subheader("Concentration-wise Comparison")

            st.dataframe(
                concentration_df,
                use_container_width=True,
                hide_index=True
            )

        if concentration_range_df is not None:

            st.subheader("Concentration Range Analysis")

            range_chart = concentration_range_df.copy()

            # Arrange concentration ranges in numerical order
            range_order = [
                "0–5",
                "5–10",
                "10–15",
                "15–20",
                "20–25"
            ]

            if "Concentration Range" in range_chart.columns:

                range_chart["Concentration Range"] = pd.Categorical(
                    range_chart["Concentration Range"],
                    categories=range_order,
                    ordered=True
                )

                range_chart = range_chart.sort_values(
                    "Concentration Range"
                )

                range_chart = range_chart.set_index(
                    "Concentration Range"
                )

            # Grouped bar chart
            st.bar_chart(
                range_chart,
                stack=False
            )

            st.dataframe(
                concentration_range_df,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        if segment_summary_df is not None:

            st.subheader("Segment-level Summary")

            st.dataframe(
                segment_summary_df,
                use_container_width=True,
                hide_index=True
            )

            if (
                "Model" in segment_summary_df.columns
                and "Mean Segment Anomaly Rate (%)" in segment_summary_df.columns
            ):

                summary_chart = segment_summary_df[
                    ["Model", "Mean Segment Anomaly Rate (%)"]
                ].set_index("Model")

                st.subheader("Mean Segment Anomaly Rate")

                st.bar_chart(summary_chart)

        if segment_wise_df is not None:

            st.divider()

            st.subheader("Segment-wise Model Comparison")

            st.dataframe(
                segment_wise_df,
                use_container_width=True,
                hide_index=True
            )

            if "Segment_ID" in segment_wise_df.columns:

                segment_chart = segment_wise_df.set_index("Segment_ID")

                rate_columns = [
                    "LOF Anomaly Rate (%)",
                    "IF Anomaly Rate (%)",
                    "SVM Anomaly Rate (%)"
                ]

                available_columns = [
                    col for col in rate_columns
                    if col in segment_chart.columns
                ]

                if available_columns:

                    st.subheader("Anomaly Rates Across Segments")

                    st.line_chart(
                        segment_chart[available_columns]
                    )

                # ==========================================
        # KEY FINDINGS & LIMITATIONS
        # ==========================================

        st.divider()

        st.header("🔍 Key Findings & Limitations")

        # Key Findings
        with st.expander("📌 Key Findings", expanded=True):

            st.markdown("""
            - **LOF:** Identified the highest proportion of anomalies
              (64.47%) among the three models.

            - **Isolation Forest:** Identified 43.47% of the test
              records as anomalies.

            - **One-Class SVM:** Classified only 1.95% of records
              as anomalies.

            - The three models show considerably different anomaly
              detection behaviours on the same test dataset.

            - Model predictions can help identify unusual sensor
              patterns for further investigation.
            """)

        # Model Observations
        with st.expander("📊 Model Observations"):

            st.markdown("""
            - LOF is more sensitive to local differences in data density.
            - Isolation Forest identifies unusual observations through
              random partitioning.
            - One-Class SVM learns a boundary around the normal data.
            - Differences in anomaly rates reflect different model
              behaviours and assumptions.
            """)

        # Limitations
        with st.expander("⚠️ Limitations"):

            st.markdown("""
            - The dataset represents controlled laboratory measurements,
              not real workplace wristband readings.

            - Independently verified anomaly labels are unavailable.

            - Model-generated anomaly classifications cannot be treated
              as confirmed H₂S exposure incidents.

            - The results have not been validated against real workplace
              incident reports.

            - Further testing with real industrial exposure data is
              required before practical deployment.
            """)

        st.info(
            "These values represent model-generated classifications, "
            "not independently verified anomaly labels."
        )

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    '<div class="footer">'
    '⚡ EXPOSURE INTELLIGENCE | H₂S SENSOR ANALYTICS | SIH26118'
    '</div>',
    unsafe_allow_html=True
)
