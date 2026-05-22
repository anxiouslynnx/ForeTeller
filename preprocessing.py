import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def clean_and_prepare_data(df, target_col):
    # Copy to avoid modifying original dataframe
    df = df.copy()

    # 1. Handle Missing Values based on data type
    for col in df.columns:
        # If the column is numeric (int or float)
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        # If the column is text/object
        else:
            # First, try to convert 'TotalCharges' style strings to numeric if possible
            # (Common in Churn datasets where numbers are saved as text)
            if col != target_col:
                converted = pd.to_numeric(df[col], errors='coerce')
                if converted.notna().sum() > (len(df) * 0.5): # If >50% are numbers
                    df[col] = converted.fillna(converted.median())
                    continue
            
            # Otherwise, treat as categorical and fill with the most common value (mode)
            df[col] = df[col].fillna(df[col].mode()[0])

    # 2. Convert Target to Numeric
    if df[target_col].dtype == 'object':
        le = LabelEncoder()
        df[target_col] = le.fit_transform(df[target_col])

    # 3. Separate Features and Target
    X = df.drop(columns=[target_col])
    
    # Drop ID-like columns (high cardinality, useless for ML)
    ids_to_drop = [c for c in X.columns if 'id' in c.lower()]
    X = X.drop(columns=ids_to_drop)
    
    # 4. One-Hot Encoding for remaining categorical features
    X = pd.get_dummies(X, drop_first=True)
    y = df[target_col]

    # 5. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 6. Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns