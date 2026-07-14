import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- 1. Load Saved Components ---
try:
    xgb_model = joblib.load('models/xgb_model.joblib')
    scaler = joblib.load('models/scaler.joblib')
    iso_forest = joblib.load('models/iso_forest.joblib')
    df_reference = joblib.load('models/df_reference.joblib')
    features_info = joblib.load('models/features_info.joblib')
    
    FEATURES_TO_KEEP = features_info['features_to_keep']
    NUMERIC_COLS = features_info['numeric_cols']
    FEATURES_FOR_ISO = features_info['features_for_iso']
    
    # Calculate the quantile reference for the 'suspicious_distance_jump' feature
    DIST_JUMP_THRESHOLD = df_reference['distance_from_last_transaction'].quantile(0.95)

except FileNotFoundError:
    st.error("Model files not found. Please run 'python model_train.py' first to train and save the components.")
    st.stop()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# --- 2. Feature Preparation Function (adapted from notebook) ---

def prepare_features(user_data):
    """
    Converts raw user input into the final feature vector required by the XGBoost model.
    Includes feature engineering, Isolation Forest anomaly scoring, and scaling.
    """
    # Create DataFrame from user input
    temp = pd.DataFrame([user_data])

    # 1. Feature Engineering
    temp["high_purchase_flag"] = (temp["ratio_to_median_purchase_price"] > 2.5).astype(int)
    temp["suspicious_distance_jump"] = (temp["distance_from_last_transaction"] > DIST_JUMP_THRESHOLD).astype(int)
    temp["distance_ratio_interaction"] = temp["distance_from_home"] * temp["ratio_to_median_purchase_price"]
    temp["chip_online_interaction"] = temp["used_chip"] * temp["online_order"]

    # 2. Anomaly Score (requires unscaled data)
    # The Isolation Forest must be applied to the features it was trained on
    iso_input = temp[FEATURES_FOR_ISO].copy()
    
    # Scale the numeric features for the Isolation Forest
    iso_input_scaled = iso_input.copy()
    iso_input_scaled[NUMERIC_COLS] = scaler.transform(iso_input[NUMERIC_COLS])
    
    # Calculate and add anomaly score
    temp["anomaly_score"] = -iso_forest.decision_function(iso_input_scaled)

    # 3. Final Feature Selection
    # Keep only the features the XGBoost model expects
    final_features = temp[FEATURES_TO_KEEP]

    return final_features

# --- 3. Streamlit App Layout ---

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    layout="centered",
    initial_sidebar_state="auto"
)

st.title("Real-time Credit Card Fraud Detector")
st.markdown("Enter the transaction details to get a fraud prediction")

# --- User Input Form ---
with st.form("transaction_form"):
    st.header("Transaction Details")

    col1, col2 = st.columns(2)
    
    with col1:
        distance_from_home = st.number_input(
            "Distance from Home (km)",
            min_value=0.0, value=5.0, step=1.0, format="%.2f",
            help="Distance between the cardholder's home address and the transaction location."
        )
        ratio_to_median_purchase_price = st.number_input(
            "Ratio to Median Purchase Price",
            min_value=0.0, value=1.5, step=0.1, format="%.2f",
            help="Transaction amount divided by the cardholder's median purchase price."
        )
        used_chip = st.selectbox(
            "Used Chip?",
            options=[0, 1], index=0, format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col2:
        distance_from_last_transaction = st.number_input(
            "Distance from Last Transaction (km)",
            min_value=0.0, value=0.5, step=0.1, format="%.2f",
            help="Distance between the current and the last transaction location."
        )
        used_pin_number = st.selectbox(
            "Used PIN Number?",
            options=[0, 1], index=0, format_func=lambda x: "Yes" if x == 1 else "No"
        )
        online_order = st.selectbox(
            "Online Order?",
            options=[0, 1], index=0, format_func=lambda x: "Yes" if x == 1 else "No"
        )

    st.markdown("---")
    submitted = st.form_submit_button("Predict Fraud Status")


# --- Prediction Logic ---
if submitted:
    
    user_data = {
        "distance_from_home": distance_from_home,
        "distance_from_last_transaction": distance_from_last_transaction,
        "ratio_to_median_purchase_price": ratio_to_median_purchase_price,
        "used_chip": used_chip,
        "used_pin_number": used_pin_number,
        "online_order": online_order,
        # The following features were excluded from the model but are needed 
        # as dummy variables for the prepare_features logic to pass correctly 
        # (they are filtered out later in the final model features)
        'used_debit_card': 0, 
        'used_credit_card': 1,
        'repeat_retailer': 1 
    }
    
    # 1. Prepare Features
    try:
        sample = prepare_features(user_data)
        
        # 2. Run Prediction
        prediction = xgb_model.predict(sample)[0]
        prob = xgb_model.predict_proba(sample)[0][1] # Probability of being the positive class (Fraud=1)
        
        st.subheader("Prediction Result")
        
        if prediction == 1:
            st.error(f"**FRAUD DETECTED**", icon="🚨")
            st.markdown(f"The model predicts this transaction is **FRAUDULENT** with a probability of **{prob:.2%}**.")
        else:
            st.success(f"**Legitimate Transaction**", icon="👍")
            st.markdown(f"The model predicts this transaction is **LEGITIMATE** with a fraud probability of **{prob:.2%}**.")
            
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")