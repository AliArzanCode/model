import streamlit as st
import pandas as pd
import joblib

# ==========================
# Page Config
# ==========================
st.set_page_config(
    page_title="Customer Evolution Prediction",
    page_icon="🛒",
    layout="wide"
)
def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ==========================
# Load Pipeline
# ==========================
pipeline = joblib.load("Pipeline.pkl")

# ==========================
# Title
# ==========================
st.markdown("""
<h1 class="main-title">
🛒 Customer Evolution Prediction
</h1>
""", unsafe_allow_html=True)
st.markdown("""<h5 class="title">
Predict the customer's next segment using Machine Learning.
</h5>
""", unsafe_allow_html=True)

st.divider()
with st.sidebar:

    st.markdown("## 💡 How to use")

    st.write("""
Complete the customer profile, then click **Predict Future Segment**.
""")

    st.info("""
This prediction estimates the customer's **next likely segment** based on
their purchase history and behaviour. It should support business decisions,
not replace human judgment.
""")
# ==========================
# Input Section
# ==========================
with st.expander("📝 Customer Information", expanded=True):
    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=80,
            value=25
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other"]
        )

        category = st.selectbox(
            "Preferred Category",
            [
            
    "Men's Wear",      
    "Women's Wear",    
    "Accessories",      
    "Winter Wear",      
    "Ethnic Wear",      
    "Kids Wear",           
    "Activewear" 
            ]
        )

        current_segment = st.selectbox(
            "Current Segment",
            [
                "New",
                "Budget",
                "Frequent",
                "Premium"
            ]
    
        )
        previous_orders = st.number_input(
        "Previous Orders",
        min_value=0,
        value=8
    )

    with col2:

        order_frequency = st.number_input(
            "Orders Per Year",
            min_value=0,
            value=10
        )

        avg_order_value = st.number_input(
            "Average Order Value",
            min_value=0,
            value=2000
        )

        annual_spending = st.number_input(
            "Annual Spending",
            min_value=0,
            value=30000
        )

        tenure = st.number_input(
            "Tenure (Days)",
            min_value=1,
            value=365
        )


        previous_spending = st.number_input(
        "Previous Spending",
        min_value=0,
        value=25000
    )

        growth_rate = st.number_input(
        "Growth Rate (%)",
        value=10.0
    )

    st.divider()

    # ==========================
    # Prediction Button
    # ==========================

# ==========================
# Prediction Button
# ==========================

if st.button("🚀 Predict", use_container_width=True):

    # Create Input DataFrame
    input_df = pd.DataFrame({
        "Age": [age],
        "Gender": [gender],
        "Preferred_Category": [category],
        "Order_Frequency": [order_frequency],
        "Average_Order_Value": [avg_order_value],
        "Annual_Spending": [annual_spending],
        "Tenure_Days": [tenure],
        "Current_Segment": [current_segment],
        "Growth_Rate_Percent": [growth_rate],
        "Previous_Orders": [previous_orders],
        "Previous_Spending": [previous_spending]
    })

    # Prediction
    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0]
    confidence = probability.max() * 100

    st.success("Prediction Completed!")

    st.divider()

    # ==========================
    # Metrics
    # ==========================

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Current Segment", current_segment)

    with c2:
        st.metric("Predicted Segment", prediction)

    with c3:
        st.metric("Confidence", f"{confidence:.2f}%")

    st.divider()

    # ==========================
    # AI Explanation
    # ==========================

    st.subheader("📊 Why this Prediction?")

    avg_spending = 19697.8
    avg_orders = 2
    avg_order_value_dataset = 1205.9

    if annual_spending > avg_spending:
        st.success(
            f"💰 Annual spending is ₹{annual_spending:,.0f}, which is ₹{annual_spending-avg_spending:,.0f} above the average."
        )

    if order_frequency > avg_orders:
        st.success(
            f"🛒 Customer places {order_frequency} orders/year, which is {order_frequency-avg_orders:.0f} above average."
        )

    if avg_order_value > avg_order_value_dataset:
        st.success(
            f"💎 Average Order Value ₹{avg_order_value:,.0f} is higher than the dataset average."
        )

    st.divider()

    # ==========================
    # Recommendation
    # ==========================

    st.subheader("💡 Recommended Action")

    if prediction == "Premium":

        st.info("""
🎁 Offer Gold Membership

💎 Recommend Premium Products

⭐ Give VIP Support
""")

    elif prediction == "Frequent":

        st.info("""
🎁 Give Loyalty Points

🛍 Recommend Similar Products

🏷 Offer Festival Coupons
""")

    elif prediction == "Budget":

        st.info("""
💸 Show Discount Products

💳 Cashback Offers

📦 Bundle Deals
""")

    else:

        st.info("""
🎉 Welcome Coupon

🛒 First Purchase Discount

📧 Encourage More Orders
""")

    st.divider()

    # ==========================
    # Probability Chart
    # ==========================

    st.subheader("📈 Prediction Probability")

    classes = pipeline.named_steps["model"].classes_

    prob_df = pd.DataFrame({
        "Segment": classes,
        "Probability": probability
    })

    st.bar_chart(prob_df.set_index("Segment"))