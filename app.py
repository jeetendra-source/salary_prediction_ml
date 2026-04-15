import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# -------------------------------
# TITLE
# -------------------------------
st.title("💼 Salary Prediction App")

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("salary.csv")
df = df.dropna()

st.write("### Dataset Preview")
st.write(df.head())

# -------------------------------
# DATA VISUALIZATION
# -------------------------------
st.write("### Data Visualization")

numeric_df = df.select_dtypes(include=["int64", "float64"])

if numeric_df.shape[1] >= 2:
    x_axis = st.selectbox("Select X-axis", numeric_df.columns)
    y_axis = st.selectbox("Select Y-axis", numeric_df.columns)

    st.scatter_chart(numeric_df[[x_axis, y_axis]])
else:
    st.warning("Not enough numeric columns for scatter plot.")

# -------------------------------
# FEATURE SELECTION
# -------------------------------
st.write("### Select Features")

target = st.selectbox("Select Target Column", df.columns)
features = st.multiselect("Select Feature Columns", df.columns.drop(target))

if len(features) > 0:

    X = df[features].select_dtypes(include=["int64", "float64"])
    y = df[target]

    if X.shape[1] == 0:
        st.error("Please select only numeric feature columns.")
        st.stop()

    # -------------------------------
    # TRAIN TEST SPLIT
    # -------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # -------------------------------
    # LINEAR REGRESSION
    # -------------------------------
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    lr_score = lr_model.score(X_test, y_test)
    st.write("### Linear Regression Score:", lr_score)

    # -------------------------------
    # ANN MODEL (FIXED)
    # -------------------------------

    # SCALE X
    x_scaler = StandardScaler()
    X_train_scaled = x_scaler.fit_transform(X_train)
    X_test_scaled = x_scaler.transform(X_test)

    # 🔥 SCALE y (IMPORTANT FIX)
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1))
    y_test_scaled = y_scaler.transform(y_test.values.reshape(-1, 1))

    # MODEL
    ann_model = Sequential([
        Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
        Dense(16, activation='relu'),
        Dense(1)
    ])

    ann_model.compile(optimizer='adam', loss='mse')

    ann_model.fit(
        X_train_scaled,
        y_train_scaled,
        epochs=100,
        verbose=0
    )

    # EVALUATION (CORRECT)
    ann_loss = ann_model.evaluate(X_test_scaled, y_test_scaled, verbose=0)
    st.write("### ANN Loss (Scaled):", ann_loss)

    # -------------------------------
    # PREDICTION INPUT
    # -------------------------------
    st.write("## Enter Values for Prediction")

    user_input = []

    for col in X.columns:
        val = st.number_input(f"Enter {col}", value=0.0)
        user_input.append(val)

    if st.button("Predict Salary"):

        user_input_array = np.array(user_input).reshape(1, -1)

        # Linear Regression prediction
        lr_pred = lr_model.predict(user_input_array)

        # ANN prediction (FIXED)
        ann_pred_scaled = ann_model.predict(x_scaler.transform(user_input_array))
        ann_pred = y_scaler.inverse_transform(ann_pred_scaled)

        st.write("### Predicted Salary (Linear Regression):", lr_pred[0])
        st.write("### Predicted Salary (ANN):", ann_pred[0][0])