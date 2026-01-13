
# Liver Disease Prediction App

This Streamlit web app predicts the likelihood of liver disease using the Indian Liver Patient Record dataset and several machine learning models (SVM, Naive Bayes, Decision Tree, KNN).

## Features

- User-friendly web interface for inputting patient data
- Supports four ML models: SVM, Naive Bayes, Decision Tree (CART), and KNN
- Displays model performance comparison and confusion matrices
- Real-time prediction with probability score

## Dataset

- **Source:** indian_liver_patient.csv
- Features include: Age, Gender, Total Bilirubin, Direct Bilirubin, Alkaline Phosphotase, SGPT, SGOT, Total Proteins, Albumin, Albumin and Globulin Ratio

## How to Run

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Launch the app:
   ```
   streamlit run app.py
   ```
3. Open the provided local URL in your browser.

## Usage

- Enter patient details in the sidebar.
- Select a machine learning model.
- Click "Predict" to see the result and risk probability.
- View model accuracy and confusion matrices in the main panel.

## File Structure

- `app.py` – Main Streamlit application
- `indian_liver_patient.csv` – Dataset
- `requirements.txt` – Python dependencies

## License

This project is for educational purposes.
