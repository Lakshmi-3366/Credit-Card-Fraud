
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="FraudShield | AI Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

FEATURES = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)

# ==================================================
# PREMIUM PURPLE UI
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 80% 0%, #28144B 0%, transparent 35%),
        #100B20;
    color: #F5F0FF;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1C1235, #120C24);
    border-right: 1px solid #39245E;
}

[data-testid="stSidebar"] p {
    color: #C8B9E8;
}

h1, h2, h3 {
    color: #F8F5FF !important;
    letter-spacing: -0.6px;
}

p, label {
    color: #C8BFDA;
}

.hero {
    padding: 34px;
    border-radius: 22px;
    background: linear-gradient(
        120deg,
        #5126A6 0%,
        #7138D8 48%,
        #A46BEE 100%
    );
    box-shadow: 0 12px 40px rgba(91, 43, 180, 0.22);
    margin-bottom: 28px;
}

.hero h1 {
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #F0E7FF;
    font-size: 15px;
}

.kpi {
    background: linear-gradient(145deg, #24173F, #19112F);
    border: 1px solid #49316E;
    padding: 22px;
    border-radius: 18px;
    transition: 0.25s ease;
    min-height: 130px;
}

.kpi:hover {
    border-color: #A78BFA;
    transform: translateY(-3px);
}

.kpi-label {
    color: #B9A8D9;
    font-size: 13px;
    font-weight: 500;
}

.kpi-value {
    color: #FFFFFF;
    font-size: 29px;
    font-weight: 800;
    margin-top: 10px;
}

.kpi-sub {
    color: #A78BFA;
    font-size: 12px;
    margin-top: 5px;
}

.panel {
    background: #1C1430;
    border: 1px solid #392753;
    border-radius: 18px;
    padding: 22px;
}

.section-label {
    color: #A78BFA;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
}

.result-success {
    background: linear-gradient(135deg, #173D34, #1C2E36);
    border: 1px solid #329C78;
    border-radius: 18px;
    padding: 24px;
}

.result-danger {
    background: linear-gradient(135deg, #4A1F36, #2C1935);
    border: 1px solid #C65379;
    border-radius: 18px;
    padding: 24px;
}

.small-note {
    color: #998BB2;
    font-size: 12px;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(110deg, #7138D8, #A46BEE);
    color: white;
    border: none;
    border-radius: 11px;
    padding: 11px 18px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(110deg, #8952EB, #B68BFF);
    color: white;
    border: none;
    transform: translateY(-2px);
}

[data-testid="stForm"] {
    background: #1C1430;
    border: 1px solid #49316E;
    padding: 24px;
    border-radius: 18px;
}

[data-testid="stMetric"] {
    background: #24183B;
    border: 1px solid #49316E;
    padding: 17px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

[data-testid="stExpander"] {
    background: #1C1430;
    border: 1px solid #49316E;
    border-radius: 14px;
}

input, textarea {
    border-radius: 9px !important;
}

div[data-baseweb="select"] > div {
    background: #251A3D;
    border-color: #594078;
}

hr {
    border-color: #392753;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():

    model = joblib.load(
        BASE_DIR / "models" / "tuned_random_forest_model.pkl"
    )

    scaler = joblib.load(
        BASE_DIR / "models" / "scaler.pkl"
    )

    return model, scaler


try:
    model, scaler = load_model()

except Exception as error:
    st.error(f"Model loading error: {error}")
    st.stop()


# ==================================================
# REUSABLE FUNCTIONS
# ==================================================

def kpi_card(label, value, subtitle):

    st.markdown(f"""
    <div class="kpi">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def make_chart_layout(fig, height=350):

    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#D9CFF0", family="Inter"),
        margin=dict(l=15, r=15, t=35, b=15),
        legend=dict(
            bgcolor="rgba(0,0,0,0)"
        )
    )

    fig.update_xaxes(
        gridcolor="#38294E",
        zerolinecolor="#38294E"
    )

    fig.update_yaxes(
        gridcolor="#38294E",
        zerolinecolor="#38294E"
    )

    return fig


def prepare_features(data):

    numeric = data[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if numeric.isna().any().any():
        raise ValueError(
            "Feature columns contain missing or non-numeric values."
        )

    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(
            "Feature columns contain infinite values."
        )

    if (numeric["Amount"] < 0).any():
        raise ValueError("Amount cannot be negative.")

    numeric = numeric.astype(float)

    numeric[["Time", "Amount"]] = scaler.transform(
        numeric[["Time", "Amount"]]
    )

    return numeric


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("""
    <div style="padding:12px 4px 20px 4px">
        <div style="font-size:27px;font-weight:800;color:white">
            🛡️ FraudShield
        </div>
        <div style="font-size:12px;color:#B9A8D9">
            INTELLIGENT FRAUD MONITORING
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Single Prediction",
            "Batch Detection",
            "Model Analytics",
            "Prediction History"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("**MODEL STATUS**")
    st.success("Model loaded successfully")

    st.caption("Random Forest Classifier")
    st.caption("SMOTE Training Pipeline")

    st.divider()

    st.markdown("""
    <div class="small-note">
        FRAUDSHIELD<br>
        Machine Learning Project<br>
        Version 1.0
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# COMMON HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <div style="font-size:12px;font-weight:700;
                letter-spacing:2px;color:#E6D8FF">
        INTELLIGENT FINANCIAL SECURITY
    </div>

    <h1>Credit Card Fraud Detection</h1>

    <p>
        Advanced machine learning to identify suspicious
        credit card transactions and support safer payments.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# PAGE 1: OVERVIEW
# ==================================================

if page == "Overview":

    st.markdown('<div class="section-label">OVERVIEW</div>',
                unsafe_allow_html=True)

    st.header("Welcome to FraudShield")

    st.write(
        "Your central workspace for fraud prediction "
        "and model performance monitoring."
    )

    cols = st.columns(4)

    cards = [
        ("Model Accuracy", "99.93%", "Held-out test set"),
        ("Precision", "77.32%", "Fraud class"),
        ("Recall", "78.95%", "Fraud class"),
        ("ROC-AUC", "97.36%", "Model discrimination")
    ]

    for col, card in zip(cols, cards):
        with col:
            kpi_card(*card)

    st.write("")

    left, right = st.columns([1.4, 1])

    with left:

        st.markdown('<div class="panel">',
                    unsafe_allow_html=True)

        st.subheader("Model Performance")

        metrics = pd.DataFrame({
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC-AUC"
            ],
            "Score": [
                99.93,
                77.32,
                78.95,
                78.13,
                97.36
            ]
        })

        fig = px.bar(
            metrics,
            x="Metric",
            y="Score",
            color="Score",
            color_continuous_scale=["#5B2DA8", "#B18AFF"],
            text="Score"
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig.update_yaxes(range=[0, 110])

        fig = make_chart_layout(fig)

        st.plotly_chart(fig, use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with right:

        st.markdown('<div class="panel">',
                    unsafe_allow_html=True)

        st.subheader("Project Information")

        st.markdown("""
        **Algorithm**

        Random Forest Classifier

        **Class Balancing**

        Synthetic Minority Over-sampling Technique (SMOTE)

        **Dataset**

        Credit Card Transactions

        **Input Features**

        30 model features

        **Application**

        Streamlit
        """)

        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")

    st.subheader("Detection Workflow")

    steps = st.columns(4)

    workflow = [
        ("01", "Input", "Provide transaction details"),
        ("02", "Process", "Scale model features"),
        ("03", "Predict", "Run trained classifier"),
        ("04", "Analyze", "Review fraud score")
    ]

    for col, item in zip(steps, workflow):

        with col:

            st.markdown(f"""
            <div class="kpi">
                <div class="section-label">{item[0]}</div>
                <h3>{item[1]}</h3>
                <div class="small-note">{item[2]}</div>
            </div>
            """, unsafe_allow_html=True)


# ==================================================
# PAGE 2: SINGLE PREDICTION
# ==================================================

elif page == "Single Prediction":

    st.markdown('<div class="section-label">TRANSACTION INTELLIGENCE</div>',
                unsafe_allow_html=True)

    st.header("Analyze a Transaction")

    st.write(
        "Enter the transaction's original dataset features "
        "to generate a prediction."
    )

    with st.form("single_form"):

        st.subheader("Transaction Information")

        c1, c2 = st.columns(2)

        with c1:
            time_value = st.number_input(
                "Transaction Time",
                value=0.0,
                help="Elapsed seconds from the first transaction."
            )

        with c2:
            amount_value = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

        st.divider()

        st.subheader("Anonymized Features")

        st.caption(
            "Enter V1 to V28. These represent anonymized PCA features."
        )

        inputs = {}

        with st.expander("Transaction Feature Values", expanded=True):

            for start in range(1, 29, 4):

                cols = st.columns(4)

                for index, col in enumerate(cols):

                    number = start + index

                    if number <= 28:

                        with col:

                            inputs[f"V{number}"] = st.number_input(
                                f"V{number}",
                                value=0.0,
                                step=0.01,
                                key=f"single_{number}"
                            )

        submitted = st.form_submit_button(
            "✦ Analyze Transaction",
            use_container_width=True
        )

    if submitted:

        values = {
            "Time": time_value,
            **inputs,
            "Amount": amount_value
        }

        raw = pd.DataFrame(
            [[values[col] for col in FEATURES]],
            columns=FEATURES
        )

        scaled = raw.copy()

        scaled[["Time", "Amount"]] = scaler.transform(
            raw[["Time", "Amount"]]
        )

        prediction = int(model.predict(scaled)[0])

        score = float(model.predict_proba(scaled)[0][1])

        st.divider()

        st.subheader("Analysis Result")

        left, right = st.columns([1.2, 1])

        with left:

            if prediction == 1:

                st.markdown("""
                <div class="result-danger">
                    <h2 style="color:#FF91B5">⚠ Potential Fraud</h2>
                    <p>
                    The model classified this transaction
                    as potentially fraudulent.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown("""
                <div class="result-success">
                    <h2 style="color:#72E4B5">✓ Legitimate</h2>
                    <p>
                    The model classified this transaction
                    as legitimate.
                    </p>
                </div>
                """, unsafe_allow_html=True)

        with right:

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score * 100,
                number={
                    "suffix": "%",
                    "font": {"color": "#F4EDFF", "size": 34}
                },
                title={
                    "text": "Fraud-class score",
                    "font": {"color": "#D8C9F3"}
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickcolor": "#BBA9DA"
                    },
                    "bar": {"color": "#A78BFA"},
                    "bgcolor": "#24183B",
                    "bordercolor": "#49316E",
                    "steps": [
                        {"range": [0, 50], "color": "#30214B"},
                        {"range": [50, 100], "color": "#4B326A"}
                    ]
                }
            ))

            fig.update_layout(
                height=250,
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=25, r=25, t=50, b=15)
            )

            st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "The score is the model's estimated score for the fraud class, "
            "not a calibrated probability."
        )

        history_record = raw.copy()
        history_record["Prediction"] = (
            "Fraud" if prediction == 1 else "Legitimate"
        )
        history_record["Fraud_Score_Percent"] = round(
            score * 100, 2
        )

        if "history" not in st.session_state:
            st.session_state["history"] = []

        st.session_state["history"].append(history_record)


# ==================================================
# PAGE 3: BATCH DETECTION
# ==================================================

elif page == "Batch Detection":

    st.markdown('<div class="section-label">BULK TRANSACTION MONITORING</div>',
                unsafe_allow_html=True)

    st.header("Batch Fraud Detection")

    st.write(
        "Upload a transaction dataset to analyze multiple "
        "records in a single operation."
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    st.subheader("Upload Dataset")

    st.caption(
        "Required: Time, V1 to V28 and Amount. "
        "Class is optional and used only for evaluation."
    )

    uploaded_file = st.file_uploader(
        "Choose your CSV file",
        type=["csv"],
        key="batch_upload"
    )

    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(uploaded_file)

            missing = [
                col for col in FEATURES
                if col not in batch_df.columns
            ]

            if batch_df.empty:

                st.warning("The uploaded CSV contains no records.")

            elif missing:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing)
                )

            else:

                st.success(
                    f"CSV loaded successfully: {len(batch_df):,} rows"
                )

                st.dataframe(
                    batch_df.head(),
                    use_container_width=True
                )

                numeric = batch_df[FEATURES].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if numeric.isna().any().any():

                    st.error(
                        "Some required features contain "
                        "missing or non-numeric values."
                    )

                elif not np.isfinite(
                    numeric.to_numpy(dtype=float)
                ).all():

                    st.error("Infinite values found in the dataset.")

                elif (numeric["Amount"] < 0).any():

                    st.error("Negative transaction amounts found.")

                else:

                    if st.button(
                        "✦ Analyze All Transactions",
                        use_container_width=True
                    ):

                        with st.spinner("Analyzing transactions..."):

                            scaled = numeric.astype(float).copy()

                            scaled[["Time", "Amount"]] = (
                                scaler.transform(
                                    scaled[["Time", "Amount"]]
                                )
                            )

                            predictions = model.predict(scaled)

                            scores = model.predict_proba(
                                scaled
                            )[:, 1]

                            results = batch_df.copy()

                            results["Predicted_Class"] = predictions

                            results["Prediction"] = [
                                "Fraud" if p == 1
                                else "Legitimate"
                                for p in predictions
                            ]

                            results["Fraud_Score_Percent"] = (
                                scores * 100
                            ).round(2)

                            st.session_state["batch_results"] = results
                            st.session_state["batch_filename"] = (
                                uploaded_file.name
                            )

                    if (
                        st.session_state.get("batch_filename")
                        == uploaded_file.name
                        and "batch_results" in st.session_state
                    ):

                        results = st.session_state["batch_results"]

                        fraud_count = int(
                            (results["Predicted_Class"] == 1).sum()
                        )

                        legitimate_count = int(
                            (results["Predicted_Class"] == 0).sum()
                        )

                        st.divider()

                        st.subheader("Analysis Summary")

                        a, b, c = st.columns(3)

                        with a:
                            kpi_card(
                                "Total Transactions",
                                f"{len(results):,}",
                                "Records analyzed"
                            )

                        with b:
                            kpi_card(
                                "Potential Fraud",
                                f"{fraud_count:,}",
                                "Predicted fraud"
                            )

                        with c:
                            kpi_card(
                                "Legitimate",
                                f"{legitimate_count:,}",
                                "Predicted legitimate"
                            )

                        st.write("")

                        left, right = st.columns(2)

                        with left:

                            fig = px.pie(
                                names=["Fraud", "Legitimate"],
                                values=[
                                    fraud_count,
                                    legitimate_count
                                ],
                                hole=0.68,
                                color_discrete_sequence=[
                                    "#E879A6",
                                    "#9270E8"
                                ]
                            )

                            fig.update_traces(
                                textinfo="percent+label"
                            )

                            fig = make_chart_layout(fig, 330)

                            st.plotly_chart(
                                fig,
                                use_container_width=True
                            )

                        with right:

                            if fraud_count > 0:

                                fraud_data = results[
                                    results["Predicted_Class"] == 1
                                ]

                                fig = px.histogram(
                                    fraud_data,
                                    x="Fraud_Score_Percent",
                                    nbins=15,
                                    title="Fraud-Class Score Distribution",
                                    color_discrete_sequence=["#A78BFA"]
                                )

                                fig = make_chart_layout(fig, 330)

                                st.plotly_chart(
                                    fig,
                                    use_container_width=True
                                )

                            else:
                                st.info(
                                    "No potential fraud transactions "
                                    "were identified in this batch."
                                )

                        # Actual labels are used only for evaluation.

                        if "Class" in results.columns:

                            actual = pd.to_numeric(
                                results["Class"],
                                errors="coerce"
                            )

                            if (
                                actual.notna().all()
                                and actual.isin([0, 1]).all()
                            ):

                                actual = actual.astype(int)
                                predicted = results["Predicted_Class"]

                                st.divider()
                                st.subheader("Actual vs Predicted")

                                m1, m2, m3, m4 = st.columns(4)

                                m1.metric(
                                    "Accuracy",
                                    f"{accuracy_score(actual, predicted)*100:.2f}%"
                                )

                                m2.metric(
                                    "Precision",
                                    f"{precision_score(actual, predicted, zero_division=0)*100:.2f}%"
                                )

                                m3.metric(
                                    "Recall",
                                    f"{recall_score(actual, predicted, zero_division=0)*100:.2f}%"
                                )

                                m4.metric(
                                    "F1 Score",
                                    f"{f1_score(actual, predicted, zero_division=0)*100:.2f}%"
                                )

                                cm = confusion_matrix(
                                    actual,
                                    predicted,
                                    labels=[0, 1]
                                )

                                fig = px.imshow(
                                    cm,
                                    text_auto=True,
                                    x=["Predicted Legitimate", "Predicted Fraud"],
                                    y=["Actual Legitimate", "Actual Fraud"],
                                    color_continuous_scale="Purples",
                                    title="Confusion Matrix"
                                )

                                fig = make_chart_layout(fig, 350)

                                st.plotly_chart(
                                    fig,
                                    use_container_width=True
                                )

                        st.divider()

                        st.subheader("Transaction Results")

                        filter_type = st.selectbox(
                            "Filter by prediction",
                            [
                                "All Transactions",
                                "Fraud Only",
                                "Legitimate Only"
                            ]
                        )

                        if filter_type == "Fraud Only":

                            display = results[
                                results["Predicted_Class"] == 1
                            ]

                        elif filter_type == "Legitimate Only":

                            display = results[
                                results["Predicted_Class"] == 0
                            ]

                        else:

                            display = results

                        st.dataframe(
                            display,
                            use_container_width=True,
                            hide_index=True
                        )

                        csv_data = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "⬇ Download Prediction Report",
                            data=csv_data,
                            file_name="fraud_detection_report.csv",
                            mime="text/csv",
                            use_container_width=True
                        )

        except Exception as error:

            st.error(f"Batch processing error: {error}")


# ==================================================
# PAGE 4: MODEL ANALYTICS
# ==================================================

elif page == "Model Analytics":

    st.markdown('<div class="section-label">MODEL INTELLIGENCE</div>',
                unsafe_allow_html=True)

    st.header("Model Performance Analytics")

    st.write(
        "Performance of the tuned Random Forest model "
        "on the held-out test dataset."
    )

    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ],
        "Score": [
            99.93,
            77.32,
            78.95,
            78.13,
            97.36
        ]
    })

    cols = st.columns(4)

    values = [
        ("Accuracy", "99.93%"),
        ("Precision", "77.32%"),
        ("Recall", "78.95%"),
        ("F1 Score", "78.13%")
    ]

    for col, value in zip(cols, values):

        with col:
            kpi_card(value[0], value[1], "Test set result")

    st.write("")

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            metrics,
            x="Metric",
            y="Score",
            color="Score",
            color_continuous_scale=["#6A38B9", "#B99AFF"],
            title="Evaluation Metrics"
        )

        fig.update_yaxes(range=[0, 110])

        fig = make_chart_layout(fig)

        st.plotly_chart(fig, use_container_width=True)

    with right:

        cm = np.array([
            [56629, 22],
            [20, 75]
        ])

        fig = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted Legitimate", "Predicted Fraud"],
            y=["Actual Legitimate", "Actual Fraud"],
            color_continuous_scale="Purples",
            title="Confusion Matrix"
        )

        fig = make_chart_layout(fig)

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Detailed Metrics")

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Evaluation dataset: 56,746 transactions, including 95 fraud cases."
    )


# ==================================================
# PAGE 5: PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.markdown('<div class="section-label">ACTIVITY MONITORING</div>',
                unsafe_allow_html=True)

    st.header("Prediction History")

    st.write(
        "Review individual transaction predictions made "
        "during this application session."
    )

    history = st.session_state.get("history", [])

    if history:

        history_df = pd.concat(
            history,
            ignore_index=True
        )

        total = len(history_df)

        frauds = (
            history_df["Prediction"] == "Fraud"
        ).sum()

        a, b, c = st.columns(3)

        a.metric("Total Predictions", total)
        b.metric("Potential Fraud", int(frauds))
        c.metric("Legitimate", int(total - frauds))

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download History",
            csv_data,
            "prediction_history.csv",
            "text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state["history"] = []
            st.rerun()

    else:

        st.info(
            "No prediction history yet. "
            "Analyze a transaction to see it here."
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown("""
<div style="text-align:center;padding:10px">
    <div style="font-size:17px;font-weight:800;color:#C4A4FF">
        🛡️ FraudShield
    </div>
    <div class="small-note">
        Credit Card Fraud Detection using Machine Learning
        <br><br>
        Built with Python · Scikit-learn · Streamlit
    </div>
</div>
""", unsafe_allow_html=True)

