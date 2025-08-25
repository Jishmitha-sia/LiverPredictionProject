
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# 1. Load & Preprocess Dataset
@st.cache_data
def load_data():
    df = pd.read_csv("indian_liver_patient.csv")
    df['Gender'] = LabelEncoder().fit_transform(df['Gender'])
    df = df.dropna()
    X = df.drop('Dataset', axis=1)
    y = df['Dataset'].map({1: 1, 2: 0})
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, scaler

X, y, scaler = load_data()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Train Models
models = {
    "SVM": SVC(kernel="rbf", probability=True),
    "Naive Bayes": GaussianNB(),
    "Decision Tree (CART)": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

accuracies = {}
conf_matrices = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies[name] = acc
    conf_matrices[name] = confusion_matrix(y_test, y_pred)

# 3. Streamlit UI
st.title("🩺 Liver Disease Prediction App")
st.write("Predicts **Liver Disease** using ML models (SVM, Naive Bayes, CART, KNN).")

# Sidebar input form
st.sidebar.header("Enter Patient Details")
age = st.sidebar.number_input("Age", 1, 100, 45)
gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
total_bilirubin = st.sidebar.number_input("Total Bilirubin", 0.0, 100.0, 1.0)
direct_bilirubin = st.sidebar.number_input("Direct Bilirubin", 0.0, 50.0, 0.3)
alk_phos = st.sidebar.number_input("Alkaline Phosphotase", 0.0, 2000.0, 200.0)
sgpt = st.sidebar.number_input("Alamine Aminotransferase (SGPT)", 0.0, 2000.0, 30.0)
sgot = st.sidebar.number_input("Aspartate Aminotransferase (SGOT)", 0.0, 2000.0, 40.0)
total_proteins = st.sidebar.number_input("Total Proteins", 0.0, 10.0, 6.5)
albumin = st.sidebar.number_input("Albumin", 0.0, 10.0, 3.5)
ag_ratio = st.sidebar.number_input("Albumin and Globulin Ratio", 0.0, 3.0, 1.0)

# Prepare input
gender_val = 1 if gender == "Male" else 0
input_data = np.array([[age, gender_val, total_bilirubin, direct_bilirubin,
                        alk_phos, sgpt, sgot, total_proteins, albumin, ag_ratio]])
input_scaled = scaler.transform(input_data)

# Select model
model_choice = st.selectbox("Choose ML Model", list(models.keys()))
model = models[model_choice]

# Predict button
if st.button("🔍 Predict"):
    prediction = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f"⚠️ The patient is **likely to have Liver Disease** (Risk Probability: {prob:.2f})")
    else:
        st.success(f"✅ The patient is **Healthy** (Risk Probability: {prob:.2f})")


# 4. Model Comparison Graph
st.subheader("📊 Model Performance Comparison")

fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(x=list(accuracies.keys()), y=list(accuracies.values()), ax=ax)
ax.set_ylim(0, 1)
ax.set_ylabel("Accuracy")
ax.set_title("Accuracy of Different ML Models on ILPR Dataset")
st.pyplot(fig)


# 5. Confusion Matrix Heatmaps
st.subheader("📉 Confusion Matrix for Each Model")

for name, cm in conf_matrices.items():
    st.write(f"### {name}")
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Healthy", "Patient"], yticklabels=["Healthy", "Patient"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)