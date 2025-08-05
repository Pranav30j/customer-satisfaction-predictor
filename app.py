import streamlit as st
import pandas as pd
import pickle
import numpy as np
from datetime import datetime, timedelta

# Load the saved model and features
@st.cache_resource
def load_model():
    with open('best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('feature_names.pkl', 'rb') as f:
        features = pickle.load(f)
    return model, features

# Page configuration
st.set_page_config(
    page_title="Customer Satisfaction Predictor",
    page_icon="😊",
    layout="wide"
)

# Title and description
st.title("🎯 Customer Satisfaction Prediction System")
st.markdown("**Predict customer satisfaction based on support ticket data**")

# Load model
try:
    model, feature_names = load_model()
    st.success("✅ Model loaded successfully!")
except:
    st.error("❌ Error loading model. Please ensure model files are in the correct directory.")
    st.stop()

# Create two columns for input
col1, col2 = st.columns(2)

with col1:
    st.header("📋 Customer Information")
    
    # Customer Age
    customer_age = st.slider("Customer Age", min_value=18, max_value=80, value=35)
    
    # Customer Gender
    gender_options = {"Female": 0, "Male": 1, "Other": 2}
    customer_gender = st.selectbox("Customer Gender", list(gender_options.keys()))
    customer_gender_encoded = gender_options[customer_gender]
    
    st.header("🎫 Ticket Information")
    
    # Ticket Type
    ticket_type_options = {
        "Billing inquiry": 0, 
        "Cancellation request": 1, 
        "Product inquiry": 2, 
        "Refund request": 3, 
        "Technical issue": 4
    }
    ticket_type = st.selectbox("Ticket Type", list(ticket_type_options.keys()))
    ticket_type_encoded = ticket_type_options[ticket_type]
    
    # Ticket Priority
    priority_options = {"Critical": 0, "High": 1, "Low": 2, "Medium": 3}
    ticket_priority = st.selectbox("Ticket Priority", list(priority_options.keys()))
    ticket_priority_encoded = priority_options[ticket_priority]
    
    # Ticket Channel
    channel_options = {"Chat": 0, "Email": 1, "Phone": 2, "Social media": 3}
    ticket_channel = st.selectbox("Contact Channel", list(channel_options.keys()))
    ticket_channel_encoded = channel_options[ticket_channel]

with col2:
    st.header("⏱️ Timing Information")
    
    # Purchase to ticket days
    purchase_days = st.slider("Days since purchase", min_value=1, max_value=1500, value=500)
    
    # Resolution hours
    resolution_hours = st.slider("Resolution time (hours)", min_value=-24, max_value=48, value=2)
    
    st.header("📝 Content Analysis")
    
    # Description length
    description_length = st.slider("Description length (characters)", min_value=50, max_value=500, value=300)
    
    # Subject length
    subject_length = st.slider("Subject length (characters)", min_value=5, max_value=50, value=15)
    
    st.header("🔍 Additional Features")
    
    # Expensive product
    is_expensive = st.checkbox("Expensive Product (Dell XPS, Office, AutoCAD)")
    is_expensive_product = 1 if is_expensive else 0
    
    # Priority numeric
    priority_numeric_map = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}
    priority_numeric = priority_numeric_map[ticket_priority]
    
    # Phone/Chat channel
    is_phone_chat = 1 if ticket_channel in ["Phone", "Chat"] else 0
    
    # Text features
    has_problem_words = st.checkbox("Contains problem keywords")
    has_urgent_words = st.checkbox("Contains urgent keywords")

# Prediction section
st.header("🎯 Prediction Results")

if st.button("Predict Customer Satisfaction", type="primary"):
    # Prepare input data
    input_data = pd.DataFrame({
        'Customer Age': [customer_age],
        'Customer Gender_encoded': [customer_gender_encoded],
        'Ticket Type_encoded': [ticket_type_encoded],
        'Ticket Priority_encoded': [ticket_priority_encoded],
        'Ticket Channel_encoded': [ticket_channel_encoded],
        'purchase_to_ticket_days': [purchase_days],
        'resolution_hours': [resolution_hours],
        'description_length': [description_length],
        'subject_length': [subject_length],
        'is_expensive_product': [is_expensive_product],
        'priority_numeric': [priority_numeric],
        'is_phone_chat': [is_phone_chat],
        'has_problem_words': [int(has_problem_words)],
        'has_urgent_words': [int(has_urgent_words)]
    })
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    prediction_proba = model.predict_proba(input_data)[0]
    
    # Display results
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Predicted Satisfaction", f"{prediction:.0f}/5")
        
        # Color code the prediction
        if prediction >= 4:
            st.success("😊 High Satisfaction")
        elif prediction >= 3:
            st.warning("😐 Moderate Satisfaction")
        else:
            st.error("😞 Low Satisfaction")
    
    with col2:
        st.subheader("Confidence Scores")
        for i, prob in enumerate(prediction_proba, 1):
            st.write(f"Rating {i}: {prob:.2%}")
    
    with col3:
        st.subheader("Recommendation")
        if prediction < 3:
            st.write("🔴 **Action Required:**")
            st.write("- Follow up immediately")
            st.write("- Escalate to senior support")
            st.write("- Offer compensation")
        elif prediction < 4:
            st.write("🟡 **Monitor Closely:**")
            st.write("- Check resolution quality")
            st.write("- Follow up in 24 hours")
        else:
            st.write("🟢 **Good Service:**")
            st.write("- Standard follow-up")
            st.write("- Request feedback")

# Model information sidebar
with st.sidebar:
    st.header("📊 Model Information")
    st.write("**Model Type:** Random Forest")
    st.write("**Accuracy:** 21.12%")
    st.write("**Features Used:** 14")
    
    st.header("📈 Feature Importance")
    importance_data = {
        "Expensive Product": 0.099,
        "Priority Level": 0.086,
        "Resolution Hours": 0.086,
        "Days Since Purchase": 0.084,
        "Contact Channel": 0.082
    }
    
    for feature, importance in importance_data.items():
        st.write(f"**{feature}:** {importance:.1%}")
    
    st.header("ℹ️ About")
    st.write("This model predicts customer satisfaction based on support ticket characteristics.")
    st.write("The prediction helps prioritize customer service efforts.")

# Footer
st.markdown("---")
st.markdown("*Built with Streamlit • Customer Satisfaction ML Project*")