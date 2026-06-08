import pandas as pd
import pickle
import os

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans


# create models folder

os.makedirs(
    "models",
    exist_ok=True
)


# Load dataset

df = pd.read_csv(
    "dataset/Mall_Customers.csv"
)


print(df.head())


# ===============================
# Feature Engineering
# ===============================


# Remove unnecessary column

df.drop(
    "CustomerID",
    axis=1,
    inplace=True
)



# Encode Gender

encoder = LabelEncoder()

df["Gender"] = encoder.fit_transform(
    df["Gender"]
)


# Create new feature

df["Income_Spending_Ratio"] = (
    df["Annual Income (k$)"] /
    df["Spending Score (1-100)"]
)



# Handle infinite values

df.replace(
    [float("inf")],
    0,
    inplace=True
)


# ===============================
# Scaling
# ===============================


scaler = StandardScaler()


scaled_data = scaler.fit_transform(
    df
)


# ===============================
# KMeans Model
# ===============================


model = KMeans(
    n_clusters=5,
    random_state=42
)


model.fit(
    scaled_data
)


print(
    "Model trained successfully"
)


# Save model


with open(
    "models/kmeans_model.pkl",
    "wb"
) as f:

    pickle.dump(
        model,
        f
    )



with open(
    "models/scaler.pkl",
    "wb"
) as f:

    pickle.dump(
        scaler,
        f
    )



print(
    "Files saved successfully"
)