import streamlit as st
import pickle
import pandas as pd



# =====================
# Load model
# =====================


with open(
    "models/kmeans_model.pkl",
    "rb"
) as f:

    model = pickle.load(f)



with open(
    "models/scaler.pkl",
    "rb"
) as f:

    scaler = pickle.load(f)



# =====================
# Streamlit UI
# =====================


st.title(
    "Customer Segmentation using KMeans"
)


st.write(
    "Predict customer cluster"
)



# Inputs


gender = st.selectbox(
    "Gender",
    [
        "Male",
        "Female"
    ]
)


age = st.number_input(
    "Age",
    18,
    100
)


income = st.number_input(
    "Annual Income (k$)",
    1,
    200
)


score = st.number_input(
    "Spending Score",
    1,
    100
)



# Convert gender

if gender == "Male":

    gender_value = 1

else:

    gender_value = 0



# Feature engineering

ratio = income / score



data = pd.DataFrame(
    [[
        gender_value,
        age,
        income,
        score,
        ratio
    ]],
    columns=[
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)",
        "Income_Spending_Ratio"
    ]
)



# Predict


if st.button(
    "Predict Cluster"
):


    scaled = scaler.transform(
        data
    )


    prediction = model.predict(
        scaled
    )


    st.success(
        f"Customer belongs to Cluster {prediction[0]}"
    )



    if prediction[0] == 0:

        st.info(
            "Average Customers"
        )


    elif prediction[0] == 1:

        st.info(
            "High Income Customers"
        )


    elif prediction[0] == 2:

        st.info(
            "Low Spending Customers"
        )


    elif prediction[0] == 3:

        st.info(
            "Target Customers"
        )


    else:

        st.info(
            "Careful Customers"
        )