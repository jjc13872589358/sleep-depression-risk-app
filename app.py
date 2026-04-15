import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

st.set_page_config(
    page_title="Risk Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

@st.cache_data
def load_training_data():
    data_path = "traindata.csv"
    if not os.path.exists(data_path):
        st.error(f"Dataset not found: {data_path}")
        return None
    return pd.read_csv(data_path)

@st.cache_resource
def load_model():
    model_path = "xgb_model.pkl"
    if not os.path.exists(model_path):
        st.error(f"Model file not found: {model_path}")
        return None
    with open(model_path, "rb") as f:
        return pickle.load(f)

df_train = load_training_data()
model = load_model()

st.title("🩺 Risk Predictor for Co-Deteriorating Sleep and Depression")
st.markdown("**A Machine Learning-Driven Tool for Predicting Joint Deterioration Trajectories in Older Adults.**")
st.divider()

if model is not None and df_train is not None:

    def get_bounds(col_name, is_float=False):
        min_val = df_train[col_name].min()
        max_val = df_train[col_name].max()
        median_val = df_train[col_name].median()
        if is_float:
            return float(min_val), float(max_val), float(median_val)
        return int(min_val), int(max_val), int(median_val)

    adl_min, adl_max, adl_med = get_bounds('ADL')
    iadl_min, iadl_max, iadl_med = get_bounds('IADL')
    nap_min, nap_max, nap_med = get_bounds('Nap')
    bmi_min, bmi_max, bmi_med = get_bounds('BMI', is_float=True)
    grip_min, grip_max, grip_med = get_bounds('Gripstrength', is_float=True)
    cog_min, cog_max, cog_med = get_bounds('Cognition')
    chronic_min, chronic_max, chronic_med = get_bounds('Chronic_num')
    life_min, life_max, life_med = get_bounds('Lifesatisfaction')
    srh_min, srh_max, srh_med = get_bounds('SRH')
    pain_min, pain_max, pain_med = get_bounds('Pain')

    st.subheader("📋 Step 1: Input Patient Baseline Characteristics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        gender_input = st.selectbox("Gender", options=["Male", "Female"])
        gender = 1 if gender_input == "Male" else 0
        srh = st.slider("Self-Rated Health (1=Best, 5=Worst)", srh_min, srh_max, srh_med)
        lifesatisfaction = st.slider("Life Satisfaction", life_min, life_max, life_med)

    with col2:
        adl = st.number_input("ADL Score", min_value=adl_min, max_value=adl_max, value=adl_med)
        iadl = st.number_input("IADL Score", min_value=iadl_min, max_value=iadl_max, value=iadl_med)
        nap = st.number_input("Nap Duration (min)", min_value=nap_min, max_value=nap_max, value=nap_med)

    with col3:
        bmi = st.number_input("BMI", min_value=bmi_min, max_value=bmi_max, value=bmi_med, step=0.1)
        gripstrength = st.number_input("Grip Strength (kg)", min_value=grip_min, max_value=grip_max, value=grip_med, step=0.5)
        pain = st.number_input("Number of Body Pain Sites", min_value=pain_min, max_value=pain_max, value=pain_med, step=1)

    with col4:
        cognition = st.number_input("Cognition Score", min_value=cog_min, max_value=cog_max, value=cog_med)
        chronic_num = st.number_input("Number of Chronic Diseases", min_value=chronic_min, max_value=chronic_max, value=chronic_med, step=1)
        st.write("")
        st.write("")
        calculate_btn = st.button("🚀 Evaluate Risk", use_container_width=True)

    st.divider()

    if calculate_btn:
        input_df = pd.DataFrame([[
            gender, srh, adl, iadl, lifesatisfaction, nap,
            bmi, gripstrength, pain, cognition, chronic_num
        ]], columns=[
            'Gender', 'SRH', 'ADL', 'IADL', 'Lifesatisfaction', 'Nap',
            'BMI', 'Gripstrength', 'Pain', 'Cognition', 'Chronic_num'
        ])

        try:
            prediction_prob = model.predict_proba(input_df)[0][1]
            risk_percent = prediction_prob * 100

            res_col1, res_col2 = st.columns([3, 1])

            with res_col1:
                st.subheader("📊 Assessment Result:")
                if risk_percent < 30:
                    st.success(f"🟢 **Low Risk**: The predicted probability is **{risk_percent:.2f}%**.")
                    st.markdown("**Recommendation**: Continue to maintain current healthy lifestyle and routines.")
                elif risk_percent < 60:
                    st.warning(f"🟡 **Moderate Risk**: The predicted probability is **{risk_percent:.2f}%**.")
                    st.markdown("**Recommendation**: Close monitoring of sleep quality and emotional state is advised.")
                else:
                    st.error(f"🔴 **High Risk**: The predicted probability is **{risk_percent:.2f}%**!")
                    st.markdown("**Strong Recommendation**: Immediate initiation of targeted clinical interventions is strongly advised.")

                st.progress(min(int(risk_percent), 100))

            with res_col2:
                st.metric(label="Risk Probability", value=f"{risk_percent:.1f}%")

        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
