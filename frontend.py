import streamlit as st
from heart_risk_model import HeartRiskPipeline
import pandas as pd
import os

st.set_page_config(page_title="Heart Risk Assessment Portal", layout="wide")

st.title("Heart Risk Assessment Portal")
st.write("Please enter the patient details below to assess cardiovascular disease risk.")

with st.form("patient_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Demographics & Vitals")
        sex = st.selectbox("Sex", options=["M", "F"])
        age = st.number_input("Age", min_value=1, max_value=120, value=50)
        weight = st.number_input("Weight (kg)", min_value=10.0, value=75.0, step=1.0)
        height_m = st.number_input("Height (m)", min_value=0.5, value=1.70, step=0.01)
        bmi = st.number_input("BMI", min_value=10.0, value=25.0, step=0.1)
        abdominal_circ = st.number_input("Abdominal Circumference (cm)", min_value=30.0, value=90.0, step=1.0)

    with col2:
        st.subheader("Clinical Metrics")
        systolic_bp = st.number_input("Systolic BP (mmHg)", min_value=50.0, value=120.0, step=1.0)
        diastolic_bp = st.number_input("Diastolic BP (mmHg)", min_value=30.0, value=80.0, step=1.0)
        total_chol = st.number_input("Total Cholesterol (mg/dL)", min_value=50.0, value=200.0, step=1.0)
        hdl = st.number_input("HDL (mg/dL)", min_value=10.0, value=50.0, step=1.0)
        est_ldl = st.number_input("Estimated LDL (mg/dL)", min_value=10.0, value=100.0, step=1.0)
        fbs = st.number_input("Fasting Blood Sugar (mg/dL)", min_value=50.0, value=100.0, step=1.0)

    with col3:
        st.subheader("Lifestyle & History")
        smoking = st.selectbox("Smoking Status", options=["Y", "N"])
        diabetes = st.selectbox("Diabetes Status", options=["Y", "N"])
        phys_activity = st.selectbox("Physical Activity Level", options=["Low", "Moderate", "High"])
        family_history = st.selectbox("Family History of CVD", options=["Y", "N"])
        waist_height_ratio = st.number_input("Waist-to-Height Ratio", min_value=0.1, value=0.5, step=0.01)
        cvd_risk_score = st.number_input("CVD Risk Score (if known)", min_value=0.0, value=15.0, step=0.1)

    submit_button = st.form_submit_button(label="Assess Risk")

if submit_button:
    datain = {
        'Sex': sex,
        'Age': age,
        'Weight (kg)': weight,
        'Height (m)': height_m,
        'BMI': bmi,
        'Abdominal Circumference (cm)': abdominal_circ,
        'Total Cholesterol (mg/dL)': total_chol,
        'HDL (mg/dL)': hdl,
        'Fasting Blood Sugar (mg/dL)': fbs,
        'Smoking Status': smoking,
        'Diabetes Status': diabetes,
        'Physical Activity Level': phys_activity,
        'Family History of CVD': family_history,
        'Waist-to-Height Ratio': waist_height_ratio,
        'Systolic BP': systolic_bp,
        'Diastolic BP': diastolic_bp,
        'Estimated LDL (mg/dL)': est_ldl,
        'CVD Risk Score': cvd_risk_score
    }
    
    st.session_state['patient_data'] = datain
    st.success("Patient data successfully captured!")

    try:
        pipeline = HeartRiskPipeline()
        prediction = pipeline.predict(datain)
        
        risk_level = prediction['CVD Risk Level Prediction']
        prob = prediction['Probability Score']
        rec = prediction['Recommendation']

        df = pd.DataFrame([datain])
        df['Predicted_Risk'] = risk_level
        df['Risk_Probability'] = prob

        csv_path = os.path.join(pipeline.script_dir, "Newdata.csv")
        df.to_csv(
            csv_path,
            mode="a",
            header=not os.path.exists(csv_path),
            index=False
        )
        
        st.write("### Assessment Results")
        
        if risk_level == "HIGH":
            st.error(f"**Risk Level:** {risk_level}")
        elif risk_level == "INTERMEDIARY":
            st.warning(f"**Risk Level:** {risk_level}")
        else:
            st.success(f"**Risk Level:** {risk_level}")
            
        st.write(f"**Probability Score:** {prob}")
        st.write(f"**Recommendation:** {rec}")

        with st.expander("View Input Data"):
            st.json(datain)

    except Exception as e:
        st.error(f"Error during prediction. Make sure the model is trained first! Details: {e}")
