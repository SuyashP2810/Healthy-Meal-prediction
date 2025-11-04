# app.py
import streamlit as st
import pandas as pd
import pickle as pkl

# Load model and label encoder
pipeline = pkl.load(open("CPP.pkl", "rb"))
label_encoder = pkl.load(open("label_encoder.pkl", "rb"))

st.title("🍽️ Healthy Meal Recommendation")

st.sidebar.header("Enter Meal Preferences")

calories = st.sidebar.number_input("Calories", min_value=50, max_value=1000, value=300)
protein = st.sidebar.number_input("Protein (g)", min_value=0, max_value=100, value=20)
carbs = st.sidebar.number_input("Carbs (g)", min_value=0, max_value=200, value=50)
fat = st.sidebar.number_input("Fat (g)", min_value=0, max_value=100, value=10)
fiber = st.sidebar.number_input("Fiber (g)", min_value=0, max_value=50, value=5)
sugar = st.sidebar.number_input("Sugar (g)", min_value=0, max_value=100, value=10)

meal_time = st.sidebar.selectbox("Meal Time", ["Breakfast", "Lunch", "Dinner"])
budget_range = st.sidebar.selectbox("Budget Range (₹)", ["100", "120", "130", "140", "150"])
diet_type = st.sidebar.selectbox("Diet Type", ["Vegetarian", "Non-Vegetarian", "Vegan"])

# Input DataFrame
input_df = pd.DataFrame([{
    "Calories": calories,
    "Protein(g)": protein,
    "Carbs(g)": carbs,
    "Fat(g)": fat,
    "Fiber(g)": fiber,
    "Sugar(g)": sugar,
    "Meal_Time": meal_time,
    "Budget_Range": str(budget_range),  # ensure string
    "Diet_Type": diet_type
}])

st.subheader("🔍 Debug Info:")
st.dataframe(input_df)
st.write(input_df.dtypes)

if st.button("Predict Meal"):
    try:
        prediction = pipeline.predict(input_df)
        meal_name = label_encoder.inverse_transform(prediction)[0]
        st.success(f"🍱 Recommended Meal: **{meal_name}**")
    except Exception as e:
        st.error(f"⚠️ Prediction failed: {e}")
