# 🛍️ AI-ML Assignment 7

# Customer Segmentation using K-Means Clustering and Principal Component Analysis (PCA)

---

# 📌 Objective

The objective of this project is to perform **Customer Segmentation** using the **K-Means Clustering** algorithm and visualize the identified customer groups using **Principal Component Analysis (PCA)**.

Customer segmentation helps businesses understand customer purchasing behavior and allows them to design personalized marketing strategies for different customer groups.

---

# 📊 Dataset

### Mall Customer Segmentation Dataset

Kaggle Link:

https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

The dataset contains customer demographic and spending information collected by a shopping mall.

---

# 📁 Dataset Features

| Feature | Description |
|----------|-------------|
| CustomerID | Unique customer identifier |
| Gender | Male / Female |
| Age | Age of customer |
| Annual Income (k$) | Annual income in thousand dollars |
| Spending Score (1-100) | Spending score assigned by the mall |

---

# 🎯 Project Workflow

## Step 1 : Data Understanding

- Load dataset using Pandas
- Display first five records
- Identify numerical features
- Identify categorical features
- Display dataset information
- Display summary statistics

---

## Step 2 : Data Preprocessing

- Check missing values
- Remove CustomerID
- Encode Gender using LabelEncoder
- Standardize numerical features using StandardScaler

---

## Step 3 : Model Development

### Elbow Method

The Elbow Method is used to determine the optimal number of customer clusters.

Different values of K (1–10) are evaluated using WCSS (Within Cluster Sum of Squares).

The value where the curve bends is selected as the optimal number of clusters.

Selected Number of Clusters

```
K = 5
```

---

### K-Means Clustering

The K-Means algorithm groups customers into different clusters based on:

- Annual Income
- Spending Score
- Age
- Gender

Each customer is assigned a cluster label.

---

### Principal Component Analysis (PCA)

PCA reduces the dataset into two principal components.

Advantages:

- Easier visualization
- Reduced dimensionality
- Retains most important information

---

# 📈 Model Outputs

The program automatically generates:

| Output File | Description |
|-------------|-------------|
| elbow_curve.png | Elbow Method graph |
| customer_clusters.png | Customer segmentation using K-Means |
| pca_clusters.png | PCA visualization of clusters |

---

# 📊 Sample Cluster Summary

> Replace these values with the actual output after running your code.

| Cluster | Average Age | Average Income | Average Spending Score |
|---------:|------------:|---------------:|-----------------------:|
| 0 | XX | XX | XX |
| 1 | XX | XX | XX |
| 2 | XX | XX | XX |
| 3 | XX | XX | XX |
| 4 | XX | XX | XX |

---

# 📈 Sample PCA Explained Variance

> Replace these values with your actual program output.

| Principal Component | Explained Variance |
|----------------------|-------------------:|
| PC1 | XX.XX % |
| PC2 | XX.XX % |

---

# 📊 Sample WCSS Values

| K | WCSS |
|--:|-----:|
|1|XXXX|
|2|XXXX|
|3|XXXX|
|4|XXXX|
|5|XXXX|
|6|XXXX|
|7|XXXX|
|8|XXXX|
|9|XXXX|
|10|XXXX|

---

# 📌 Observations

1. The Elbow Curve indicates that **K = 5** is an appropriate number of customer clusters.

2. Customers belonging to the same cluster exhibit similar spending behavior and annual income.

3. PCA successfully reduced the multidimensional dataset into two principal components while preserving most of the important information.

4. Customer segmentation enables businesses to identify premium customers, budget-conscious customers, and high-spending customer groups.

---

# 💼 Business Applications

Customer segmentation can be used for:

- Personalized Marketing
- Customer Loyalty Programs
- Product Recommendation Systems
- Discount Campaigns
- Targeted Advertisements
- Customer Retention
- Sales Forecasting

---

# ⚙ Libraries Used

- pandas
- numpy
- matplotlib
- scikit-learn

Modules used from Scikit-Learn:

- StandardScaler
- LabelEncoder
- KMeans
- PCA

---

# 📂 Repository Structure

```
Assignment-7/
│
├── Assignment-7.py
├── README.md
├── requirements.txt
├── .gitignore
├── elbow_curve.png
├── customer_clusters.png
└── pca_clusters.png
```

---

# ✅ Conclusion

This project successfully implemented **K-Means Clustering** to segment customers into meaningful groups based on demographic and purchasing characteristics. The Elbow Method helped determine an appropriate number of clusters, allowing customers with similar behaviors to be grouped together effectively. Principal Component Analysis (PCA) reduced the dimensionality of the dataset and enabled clear visualization of the customer segments in two dimensions. The resulting clusters provide valuable business insights that can be used for targeted marketing, customer retention strategies, personalized product recommendations, and improved decision-making. Although K-Means is simple, efficient, and widely used, it requires the number of clusters to be specified in advance and is sensitive to outliers. PCA complements clustering by simplifying complex datasets while retaining most of the important information for visualization and analysis.


VIT Bhopal University
