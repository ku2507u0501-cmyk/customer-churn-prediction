import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="✈️",
    layout="wide",
)

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/6978/6978255.png", width=90)
st.sidebar.title("✈️ Churn Predictor")
st.sidebar.markdown("**B.Tech Gen AI – Final Project**")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate to", ["🏠 Home", "🔍 Predict Churn", "📊 Model Info"])

# ── Encoding maps (must match training) ───────────────────────────────────────
frequent_flyer_map   = {"No": 0, "No Record": 1, "Yes": 2}
income_map           = {"High Income": 0, "Low Income": 1, "Middle Income": 2}
social_media_map     = {"No": 0, "Yes": 1}
hotel_booked_map     = {"No": 0, "Yes": 1}

# ═════════════════════════════════════════════════════════════════════════════
# HOME PAGE
# ═════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("✈️ Customer Churn Prediction – Travel Industry")
    st.markdown("""
    Welcome to the **Customer Churn Prediction App**!  
    This app uses a **Random Forest Classifier** trained on travel customer data
    to predict whether a customer is likely to **churn (leave)** or **stay**.

    ---
    ### What is Customer Churn?
    Customer churn refers to when customers stop using a company's services.
    In the travel industry, this means customers who stop booking flights,
    hotels, or packages with a provider and switch to competitors.

    ### Why Predict Churn?
    - 💰 Retaining customers is **5× cheaper** than acquiring new ones
    - 🎯 Enables **targeted retention campaigns**
    - 📈 Improves **customer lifetime value**

    ---
    ### Dataset Features Used
    | Feature | Description |
    |---------|-------------|
    | Age | Customer's age |
    | FrequentFlyer | Frequent flyer status (Yes / No / No Record) |
    | AnnualIncomeClass | Income bracket (Low / Middle / High) |
    | ServicesOpted | Number of travel services opted (1–6) |
    | AccountSyncedToSocialMedia | Whether account is linked to social media |
    | BookedHotelOrNot | Whether customer has booked a hotel |
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("📋 Training Samples", "763")
    col2.metric("🎯 Model Accuracy", "89%")
    col3.metric("📐 AUC-ROC Score", "0.93")

# ═════════════════════════════════════════════════════════════════════════════
# PREDICT PAGE
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Predict Churn":
    st.title("🔍 Predict Customer Churn")
    st.markdown("Fill in the customer details below and click **Predict** to see the result.")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("📅 Customer Age", min_value=18, max_value=70, value=30)
        frequent_flyer = st.selectbox("✈️ Frequent Flyer", options=["No", "No Record", "Yes"])
        annual_income = st.selectbox("💰 Annual Income Class", options=["Low Income", "Middle Income", "High Income"])

    with col2:
        services_opted = st.slider("🛎️ Services Opted (1–6)", min_value=1, max_value=6, value=2)
        social_media = st.selectbox("📱 Account Synced to Social Media", options=["No", "Yes"])
        booked_hotel = st.selectbox("🏨 Booked Hotel", options=["No", "Yes"])

    st.markdown("---")
    predict_btn = st.button("🚀 Predict Churn", use_container_width=True)

    if predict_btn:
        # Build input array
        input_data = np.array([[
            age,
            frequent_flyer_map[frequent_flyer],
            income_map[annual_income],
            services_opted,
            social_media_map[social_media],
            hotel_booked_map[booked_hotel],
        ]])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.markdown("---")
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            if prediction == 1:
                st.error("⚠️ **Prediction: CHURNED**")
                st.markdown(f"**Churn Probability: `{probability*100:.1f}%`**")
                st.markdown("""
                > 🔴 This customer is **at high risk of churning**.  
                > Consider offering loyalty rewards or personalized discounts.
                """)
            else:
                st.success("✅ **Prediction: NOT CHURNED**")
                st.markdown(f"**Churn Probability: `{probability*100:.1f}%`**")
                st.markdown("""
                > 🟢 This customer is **likely to stay**.  
                > Continue providing excellent service to maintain loyalty.
                """)

        with res_col2:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            colors = ['#2ecc71', '#e74c3c']
            bars = ax.bar(['Not Churn', 'Churn'], [1 - probability, probability],
                          color=colors, edgecolor='black', linewidth=0.8)
            for bar, val in zip(bars, [1 - probability, probability]):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.01,
                        f'{val*100:.1f}%', ha='center', fontsize=12, fontweight='bold')
            ax.set_ylim(0, 1.2)
            ax.set_ylabel('Probability')
            ax.set_title('Prediction Probabilities', fontweight='bold')
            st.pyplot(fig)

# ═════════════════════════════════════════════════════════════════════════════
# MODEL INFO PAGE
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Info":
    st.title("📊 Model Information & Performance")
    st.markdown("---")

    st.subheader("🌲 Random Forest Classifier – Parameters")
    params = model.get_params()
    param_df = pd.DataFrame(list(params.items()), columns=["Parameter", "Value"])
    st.dataframe(param_df, use_container_width=True)

    st.markdown("---")
    st.subheader("📈 Feature Importance")
    feature_names = ['Age', 'FrequentFlyer', 'AnnualIncomeClass',
                     'ServicesOpted', 'AccountSyncedToSocialMedia', 'BookedHotelOrNot']
    importances = model.feature_importances_
    fi_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    fi_df = fi_df.sort_values('Importance', ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(fi_df)))
    bars = ax.barh(fi_df['Feature'], fi_df['Importance'], color=colors[::-1], edgecolor='black')
    for bar, val in zip(bars, fi_df['Importance']):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=11)
    ax.set_xlabel('Importance Score')
    ax.set_title('Feature Importance – Random Forest', fontweight='bold')
    ax.invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("📋 Model Performance Summary")
    perf_data = {
        "Metric": ["Accuracy", "AUC-ROC", "Precision (Churned)", "Recall (Churned)", "F1-Score (Churned)"],
        "Score": ["89.01%", "0.9300", "82%", "69%", "75%"]
    }
    st.table(pd.DataFrame(perf_data))

    st.markdown("---")
    st.subheader("ℹ️ About This Project")
    st.markdown("""
    **Project:** Customer Churn Prediction using Random Forest  
    **Course:** B.Tech – Gen AI (2nd Semester)  
    **Algorithm:** Random Forest Classifier (scikit-learn)  
    **Deployment:** Streamlit Cloud  
    """)
