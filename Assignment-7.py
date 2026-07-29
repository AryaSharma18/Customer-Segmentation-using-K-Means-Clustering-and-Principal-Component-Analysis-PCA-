# ==========================================================
# AI-ML Assignment - 7
# Customer Segmentation using K-Means Clustering
# and Principal Component Analysis (PCA)
# ==========================================================

# ----------------------------------------------------------
# Import Libraries
# ----------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ----------------------------------------------------------
# Task 1 : Data Understanding
# ----------------------------------------------------------

print("="*60)
print("LOADING DATASET")
print("="*60)

# Load Dataset
df = pd.read_csv("Mall_Customers.csv")

# Display first five records

print("\n")
print("="*60)
print("FIRST FIVE RECORDS")
print("="*60)

print(df.head())

print("\n")

# ----------------------------------------------------------
# Identify Numerical Features
# ----------------------------------------------------------

numerical_features = df.select_dtypes(

    include=["int64","float64"]

).columns.tolist()

# ----------------------------------------------------------
# Identify Categorical Features
# ----------------------------------------------------------

categorical_features = df.select_dtypes(

    include=["object"]

).columns.tolist()

print("="*60)
print("NUMERICAL FEATURES")
print("="*60)

print(numerical_features)

print("\n")

print("="*60)
print("CATEGORICAL FEATURES")
print("="*60)

print(categorical_features)

print("\n")

# ----------------------------------------------------------
# Dataset Information
# ----------------------------------------------------------

print("="*60)
print("DATASET INFORMATION")
print("="*60)

print(df.info())

print("\n")

# ----------------------------------------------------------
# Summary Statistics
# ----------------------------------------------------------

print("="*60)
print("SUMMARY STATISTICS")
print("="*60)

print(df.describe())

print("\n")

# ==========================================================
# Task 2 : Data Preprocessing
# ==========================================================

print("="*60)
print("CHECKING MISSING VALUES")
print("="*60)

print(df.isnull().sum())

print("\n")

# ----------------------------------------------------------
# Remove CustomerID
# ----------------------------------------------------------

if "CustomerID" in df.columns:

    df.drop(

        "CustomerID",

        axis=1,

        inplace=True

    )

print("="*60)
print("CUSTOMER ID REMOVED")
print("="*60)

print(df.head())

print("\n")

# ----------------------------------------------------------
# Encode Gender
# ----------------------------------------------------------

encoder = LabelEncoder()

if "Gender" in df.columns:

    df["Gender"] = encoder.fit_transform(

        df["Gender"]

    )

print("="*60)
print("ENCODED DATA")
print("="*60)

print(df.head())

print("\n")

# ----------------------------------------------------------
# Standardization
# ----------------------------------------------------------

scaler = StandardScaler()

scaled_data = scaler.fit_transform(df)

print("="*60)
print("DATA STANDARDIZED")
print("="*60)

print("Shape of Standardized Data :", scaled_data.shape)

print("\n")

# ==========================================================
# Task 3 : Model Development
# Elbow Method
# ==========================================================

print("="*60)
print("ELBOW METHOD")
print("="*60)

wcss = []

for i in range(1,11):

    kmeans = KMeans(

        n_clusters=i,

        random_state=42,

        n_init=10

    )

    kmeans.fit(

        scaled_data

    )

    wcss.append(

        kmeans.inertia_

    )

print("WCSS Values")

for i,value in enumerate(wcss,start=1):

    print(

        "Clusters =",i,

        "WCSS =",round(value,2)

    )
# ----------------------------------------------------------
# Plot Elbow Curve
# ----------------------------------------------------------

plt.figure(figsize=(8,5))

plt.plot(

    range(1,11),

    wcss,

    marker="o",

    linestyle="-"

)

plt.title("Elbow Method")

plt.xlabel("Number of Clusters (K)")

plt.ylabel("WCSS")

plt.grid(True)

plt.tight_layout()

plt.savefig("elbow_curve.png")

plt.show()

# ----------------------------------------------------------
# Select Optimal Number of Clusters
# ----------------------------------------------------------

optimal_k = 5

print("\n")
print("="*60)
print("OPTIMAL NUMBER OF CLUSTERS")
print("="*60)

print("Selected K =", optimal_k)

# ----------------------------------------------------------
# Train K-Means Model
# ----------------------------------------------------------

kmeans = KMeans(

    n_clusters=optimal_k,

    random_state=42,

    n_init=10

)

clusters = kmeans.fit_predict(

    scaled_data

)

df["Cluster"] = clusters

print("\n")
print("="*60)
print("FIRST FIVE RECORDS WITH CLUSTER LABELS")
print("="*60)

print(df.head())

# ==========================================================
# Customer Cluster Visualization
# ==========================================================

plt.figure(figsize=(8,6))

plt.scatter(

    df["Annual Income (k$)"],

    df["Spending Score (1-100)"],

    c=df["Cluster"],

    cmap="viridis",

    s=70

)

plt.xlabel("Annual Income (k$)")

plt.ylabel("Spending Score (1-100)")

plt.title("Customer Segments using K-Means")

plt.tight_layout()

plt.savefig("customer_clusters.png")

plt.show()

# ==========================================================
# Principal Component Analysis
# ==========================================================

print("\n")
print("="*60)
print("APPLYING PCA")
print("="*60)

pca = PCA(

    n_components=2

)

principal_components = pca.fit_transform(

    scaled_data

)

pca_df = pd.DataFrame(

    principal_components,

    columns=["PC1","PC2"]

)

pca_df["Cluster"] = clusters

print("Explained Variance Ratio")

print(pca.explained_variance_ratio_)

# ==========================================================
# PCA Visualization
# ==========================================================

plt.figure(figsize=(8,6))

plt.scatter(

    pca_df["PC1"],

    pca_df["PC2"],

    c=pca_df["Cluster"],

    cmap="viridis",

    s=70

)

plt.xlabel("Principal Component 1")

plt.ylabel("Principal Component 2")

plt.title("PCA Visualization of Customer Segments")

plt.tight_layout()

plt.savefig("pca_clusters.png")

plt.show()

# ==========================================================
# Cluster Statistics
# ==========================================================

print("\n")
print("="*60)
print("CLUSTER SUMMARY")
print("="*60)

cluster_summary = df.groupby("Cluster").mean()

print(cluster_summary)

# ==========================================================
# Observations
# ==========================================================

print("\n")
print("="*60)
print("OBSERVATIONS")
print("="*60)

print("1. The Elbow Method indicates that five clusters provide a good balance between model simplicity and compact clusters.")

print("2. PCA reduced the high-dimensional customer data into two principal components while preserving most of the important information.")

print("3. Customer groups exhibit different spending behaviors and income levels, making them useful for targeted marketing strategies.")

print("4. Customers with similar purchasing patterns are grouped together, allowing businesses to design personalized offers.")

# ==========================================================
# Conclusion
# ==========================================================

print("\n")
print("="*60)
print("CONCLUSION")
print("="*60)

conclusion = """
This project applied K-Means Clustering to segment customers based on their demographic
and purchasing characteristics using the Mall Customer Segmentation dataset. The Elbow
Method suggested an appropriate number of clusters, and K-Means successfully grouped
customers with similar spending behavior and annual income. Principal Component Analysis
(PCA) reduced the dimensionality of the dataset to two components, making the clusters
easy to visualize while preserving most of the important information. Customer
segmentation can help businesses create targeted marketing campaigns, improve customer
retention, and increase sales through personalized recommendations. One limitation of
K-Means is that the number of clusters must be selected in advance and the algorithm is
sensitive to outliers. An important advantage of PCA is that it simplifies complex
datasets while retaining most of the useful information for visualization and analysis.
"""

print(conclusion)

print("\n")
print("="*60)
print("ASSIGNMENT COMPLETED SUCCESSFULLY")
print("="*60)
