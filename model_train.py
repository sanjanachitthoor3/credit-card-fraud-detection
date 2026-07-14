import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier
import joblib #for saving/loading models

# --- CONFIGURATION ---
DATA_PATH = "card_transdata.csv"
MODEL_FILE = 'xgb_model.joblib'
SCALER_FILE = 'scaler.joblib'
ISO_FILE = 'iso_forest.joblib'
DF_REF_FILE = 'df_reference.joblib'
FEATURES_FILE = 'features_info.joblib'

def train_and_save_models():
    """Trains the models and saves the necessary components to disk."""
    print("Starting model training and saving...")

    # Load data
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(f"ERROR: Could not find data file at {DATA_PATH}. Please ensure it is in the same directory.")
        return

    # Check and handle NaN values 
    if df.isnull().sum().any():
        df = df.dropna().reset_index(drop=True)

    # Feature Engineering - Adding 4 extra Features
    df['high_purchase_flag'] = (df['ratio_to_median_purchase_price'] > 2.5).astype(int)
    threshold = df['distance_from_last_transaction'].quantile(0.95)
    df['suspicious_distance_jump'] = (df['distance_from_last_transaction'] > threshold).astype(int)
    df['distance_ratio_interaction'] = df['distance_from_home'] * df['ratio_to_median_purchase_price']
    df['chip_online_interaction'] = df['used_chip'] * df['online_order']
    
    # Store the original quantile reference for the 'suspicious_distance_jump' feature
    # and save the full DF reference for feature preparation later
    joblib.dump(df, DF_REF_FILE)


    # Split the dataset
    y = df['fraud']
    X = df.drop('fraud', axis=1)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    # Feature scaling (numeric columns)
    numeric_cols = [
        'distance_from_home',
        'distance_from_last_transaction',
        'ratio_to_median_purchase_price',
        'distance_ratio_interaction'
    ]

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    joblib.dump(scaler, SCALER_FILE) # Save the trained scaler


    # Isolation Forest
    EXCLUDE= ['used_debit_card', 'used_credit_card', 'repeat_retailer']
    features_to_keep = [col for col in X_train_scaled.columns if col not in EXCLUDE]
    
    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42, n_jobs=-1)
    # Fit on the features used for IF (scaled)
    features_for_iso = [col for col in features_to_keep if col != 'anomaly_score']
    iso.fit(X_train_scaled[features_for_iso])
    joblib.dump(iso, ISO_FILE) # Save the trained Isolation Forest

    # Add anomaly score to X_train for XGBoost training
    X_train['anomaly_score'] = -iso.decision_function(X_train_scaled[features_for_iso])

    # Filter features for XGBoost training
    Xg_train = X_train.copy()[features_to_keep]

    # XGBoost Model
    scale_pos_weight = y.value_counts()[0] / y.value_counts()[1] # Calculate scale_pos_weight
    
    xgb_model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42,
        scale_pos_weight=scale_pos_weight
    )

    xgb_model.fit(Xg_train, y_train)
    joblib.dump(xgb_model, MODEL_FILE) # Save the trained XGBoost model

    # Save feature names and info needed for the app
    features_info = {
        'features_to_keep': features_to_keep,
        'numeric_cols': numeric_cols,
        'features_for_iso': features_for_iso
    }
    joblib.dump(features_info, FEATURES_FILE)

    print("\nTraining complete. Models and components saved successfully!")

if __name__ == "__main__":
    train_and_save_models()