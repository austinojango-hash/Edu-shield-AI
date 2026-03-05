# ======================================
# STUDENT DROPOUT PREDICTION SYSTEM
# ======================================

# ---------- IMPORT LIBRARIES ----------
import pandas as pd
import numpy as np
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ---------- LOAD DATA ----------
@st.cache_data
def load_data():
    df = pd.read_csv("student_data.csv")
    return df

df = load_data()

st.title("🎓 AI Student Dropout Prediction System")


# ---------- DATA CLEANING ----------
df = df.drop_duplicates()

# Handle missing numeric values
df.fillna(df.mean(numeric_only=True), inplace=True)


# ---------- ENCODE TARGET ----------
le = LabelEncoder()
df["Target"] = le.fit_transform(df["Target"])


# ---------- FEATURES ----------
X = df.drop("Target", axis=1)
y = df["Target"]


# ---------- TRAIN TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ---------- FEATURE SCALING ----------
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ---------- MODEL TRAINING ----------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# ---------- MODEL EVALUATION ----------
predictions = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, predictions)

st.subheader("📊 Model Accuracy")
st.write(f"Accuracy: {accuracy:.2f}")

st.subheader("Classification Report")
st.text(classification_report(y_test, predictions))


# ---------- CONFUSION MATRIX ----------
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, predictions)

fig, ax = plt.subplots()

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=le.classes_,
    yticklabels=le.classes_
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

st.pyplot(fig)


# ---------- SAVE MODEL ----------
joblib.dump(model, "dropout_model.pkl")
joblib.dump(scaler, "scaler.pkl")


# ---------- PREDICTION UI ----------
st.subheader("🔮 Predict Student Dropout Risk")

input_values = []

for col in X.columns:
    value = st.number_input(col, value=0.0)
    input_values.append(value)

if st.button("Predict Dropout Risk"):

    input_array = np.array(input_values).reshape(1, -1)

    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)

    result = le.inverse_transform(prediction)

    if result[0] == "Dropout":
        st.error("⚠ Student is at HIGH risk of dropping out")

    elif result[0] == "Enrolled":
        st.warning("⚠ Student status uncertain")

    else:
        st.success("✅ Student likely to Graduate")
