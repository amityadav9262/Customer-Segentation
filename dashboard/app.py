import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import streamlit as st
import plotly.express as px
import pandas as pd

from src.data_loader import load_customer_data
from src.modeling import (
    clean_and_prepare,
    compute_elbow,
    train_kmeans,
    save_trained_model,
    load_trained_model,
    assign_clusters,
    get_cluster_summary,
    get_recommendations,
    get_model_path,
)
from src.prediction import format_customer_input, predict_segment

LOG_DIR = ROOT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "app.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide",
)


def set_dark_theme() -> None:
    st.markdown(
        """
        <style>
        .main { background-color: #0e1117; color: #d6d9df; }
        .stButton>button { background-color: #375a7f; color: white; }
        .stSidebar { background-color: #111820; }
        .css-1lcbmhc { background-color: #101820; }
        .css-1d391kg { background-color: #101820; }
        .st-bf { background-color: #101820; }
        .st-c4 { color: #d6d9df; }
        .css-1v0mbdj { background-color: #111820; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_data() -> tuple:
    """Load dataset, preprocess it, and prepare the clustering model."""
    try:
        logger.info("Loading customer data")
        df = load_customer_data()
    except Exception as exc:
        logger.exception("Failed to load customer data")
        raise RuntimeError("Could not load the dataset. Please check data folder and logs.") from exc

    df_clean, X_scaled, scaler = clean_and_prepare(df)
    model_path = get_model_path()
    try:
        if model_path.exists():
            logger.info("Loading saved KMeans model from %s", model_path)
            model, scaler = load_trained_model(model_path)
        else:
            raise FileNotFoundError("Saved model not found")
    except Exception as exc:
        logger.warning("Model loading failed, training a new model: %s", exc)
        model = train_kmeans(X_scaled)
        save_trained_model(model, scaler, model_path)
        logger.info("Saved trained model to %s", model_path)

    df_segmented = assign_clusters(df_clean, X_scaled, model)
    elbow_values = compute_elbow(X_scaled, max_clusters=8)
    return df_clean, df_segmented, model, scaler, elbow_values


def display_header() -> None:
    st.title("Customer Segmentation Dashboard")
    st.write(
        "A modern dark-themed analytics dashboard for K-Means customer segmentation, cluster insights, and intuitive segment prediction."
    )


def render_overview(df_clean: pd.DataFrame, df_segmented: pd.DataFrame) -> None:
    total_customers = df_clean["CustomerID"].nunique()
    avg_income = df_clean["AnnualIncome"].mean()
    avg_spending = df_clean["SpendingScore"].mean()
    avg_loyalty = df_clean["LoyaltyScore"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{total_customers}")
    col2.metric("Avg. Annual Income", f"${avg_income:,.0f}")
    col3.metric("Avg. Spending Score", f"{avg_spending:.1f}")
    col4.metric("Avg. Loyalty Score", f"{avg_loyalty:.1f}")

    st.markdown("---")
    st.subheader("Customer Dataset Snapshot")
    st.dataframe(df_segmented.sample(min(len(df_segmented), 10)).reset_index(drop=True), hide_index=True)

    st.markdown("---")
    st.subheader("Segment Distribution")
    segment_counts = df_segmented["Segment"].value_counts().reset_index()
    segment_counts.columns = ["Segment", "Count"]
    fig = px.pie(segment_counts, names="Segment", values="Count", hole=0.45, color_discrete_sequence=px.colors.qualitative.Dark24)
    fig.update_layout(plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#d6d9df")
    st.plotly_chart(fig, use_container_width=True)


def render_customer_analytics(df_clean: pd.DataFrame) -> None:
    st.subheader("Customer Analytics")
    col1, col2 = st.columns(2)

    with col1:
        fig_age = px.histogram(df_clean, x="Age", nbins=12, title="Age Distribution", color_discrete_sequence=["#38b6ff"])
        fig_age.update_layout(plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#d6d9df")
        st.plotly_chart(fig_age, use_container_width=True)

        fig_region = px.histogram(df_clean, x="Region", title="Customer Region Count", color_discrete_sequence=px.colors.qualitative.Pastel)
        fig_region.update_layout(plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#d6d9df")
        st.plotly_chart(fig_region, use_container_width=True)

    with col2:
        fig_income = px.box(df_clean, y="AnnualIncome", color="Gender", title="Annual Income by Gender", color_discrete_sequence=px.colors.qualitative.Vivid)
        fig_income.update_layout(plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#d6d9df")
        st.plotly_chart(fig_income, use_container_width=True)

        fig_spending = px.scatter(
            df_clean,
            x="AnnualIncome",
            y="SpendingScore",
            color="Gender",
            size="LoyaltyScore",
            hover_data=["Age", "TenureMonths", "Region"],
            title="Income vs Spending Score",
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        fig_spending.update_layout(plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#d6d9df")
        st.plotly_chart(fig_spending, use_container_width=True)


def render_segmentation(df_segmented: pd.DataFrame, elbow_values: list) -> None:
    st.subheader("Segmentation Analysis")
    col1, col2 = st.columns([1, 1])

    with col1:
        elbow_df = pd.DataFrame({"Clusters": list(range(1, len(elbow_values) + 1)), "SSE": elbow_values})
        fig_elbow = px.line(elbow_df, x="Clusters", y="SSE", markers=True, title="Elbow Method", template="plotly_dark")
        fig_elbow.update_layout(plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#d6d9df")
        st.plotly_chart(fig_elbow, use_container_width=True)

    with col2:
        fig_cluster = px.scatter(
            df_segmented,
            x="AnnualIncome",
            y="SpendingScore",
            color="Segment",
            size="LoyaltyScore",
            hover_data=["Age", "TenureMonths", "Region"],
            title="Cluster Visualization",
            color_discrete_sequence=px.colors.qualitative.D3,
        )
        fig_cluster.update_layout(plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#d6d9df")
        st.plotly_chart(fig_cluster, use_container_width=True)

    st.markdown("---")
    st.subheader("Segment Summary")
    cluster_summary = get_cluster_summary(df_segmented)
    st.dataframe(cluster_summary, hide_index=True)


def render_predictor(model, scaler) -> None:
    st.subheader("Segment Predictor")
    st.write("Enter customer profile details to estimate the most likely segment.")

    with st.form(key="predict_form"):
        age = st.slider("Age", min_value=18, max_value=70, value=34)
        annual_income = st.number_input("Annual Income ($)", min_value=10000, max_value=200000, value=60000, step=1000)
        spending_score = st.slider("Spending Score", min_value=1, max_value=100, value=55)
        tenure_months = st.slider("Tenure (months)", min_value=1, max_value=120, value=24)
        avg_transaction_value = st.number_input("Avg. Transaction Value ($)", min_value=10.0, max_value=500.0, value=110.0, step=5.0, format="%.2f")
        loyalty_score = st.slider("Loyalty Score", min_value=1, max_value=100, value=60)
        submit_prediction = st.form_submit_button("Predict Customer Segment")

    if submit_prediction:
        try:
            input_df = format_customer_input(
                age,
                annual_income,
                spending_score,
                tenure_months,
                avg_transaction_value,
                loyalty_score,
            )
            predicted_segment = predict_segment(input_df, model, scaler)
            recommendations = get_recommendations().get(predicted_segment, "Maintain strong engagement and optimize offers.")

            st.success(f"Predicted segment: {predicted_segment}")
            st.markdown(f"**Recommended business action:** {recommendations}")
            st.write("### Customer Profile")
            st.json(input_df.to_dict(orient="records")[0])
        except ValueError as exc:
            logger.warning("Invalid prediction input: %s", exc)
            st.error(f"Invalid input: {exc}")
        except Exception as exc:
            logger.exception("Prediction failed")
            st.error("An unexpected error occurred during prediction. Please try again.")


def main() -> None:
    set_dark_theme()
    display_header()

    try:
        df_clean, df_segmented, model, scaler, elbow_values = load_data()
    except RuntimeError as exc:
        logger.exception("Application load failed")
        st.error(str(exc))
        st.stop()

    page = st.sidebar.selectbox(
        "Navigation",
        ["Overview", "Customer Analytics", "Segmentation", "Segment Predictor"],
    )

    if page == "Overview":
        render_overview(df_clean, df_segmented)
    elif page == "Customer Analytics":
        render_customer_analytics(df_clean)
    elif page == "Segmentation":
        render_segmentation(df_segmented, elbow_values)
    elif page == "Segment Predictor":
        render_predictor(model, scaler)


if __name__ == "__main__":
    main()

