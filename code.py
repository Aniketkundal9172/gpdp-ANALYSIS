# Predictive Analysis Project 
# Gram Panchayat Dataset


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ---------- 1. Load Dataset ----------

df = pd.read_csv("dataset.csv")

# ---------- 2. Select Features ----------
features = ["totalGP", "sabhaHeld", "gpdpUpload"]
target_reg = "gpdpApproved"

df = df[features + [target_reg]].dropna()

X = df[features]
y_reg = df[target_reg]

# ---------- 3. Binary Target for Classification ----------
median_value = y_reg.median()
df["gpdpApproved_binary"] = (y_reg >= median_value).astype(int)
y_clf = df["gpdpApproved_binary"]

# ---------- 4. Feature Scaling ----------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# REGRESSION MODELS


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_reg, test_size=0.2, random_state=42
)

# 1️ Linear Regression (OLS)
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)
y_pred = lin_reg.predict(X_test)

print("\n--- Linear Regression ---")
print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2  :", r2_score(y_test, y_pred))

# 2 Polynomial Regression
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X_scaled)

Xtr, Xte, ytr, yte = train_test_split(
    X_poly, y_reg, test_size=0.2, random_state=42
)

poly_reg = LinearRegression()
poly_reg.fit(Xtr, ytr)
y_poly_pred = poly_reg.predict(Xte)

print("\n--- Polynomial Regression ---")
print("R2 :", r2_score(yte, y_poly_pred))


# CLASSIFICATION MODELS


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_clf, test_size=0.2, random_state=42
)

# 3 Logistic Regression
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)
y_pred = log_reg.predict(X_test)

print("\n--- Logistic Regression ---")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 4️K-Nearest Neighbors
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

print("\n--- KNN Classifier ---")
print("Accuracy :", accuracy_score(y_test, y_pred))

# 5️ Decision Tree
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
y_pred = dt.predict(X_test)

print("\n--- Decision Tree ---")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


# UNSUPERVISED LEARNING


# 6 K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)
df["Cluster"] = clusters

print("\n--- K-Means Clustering ---")
print(df["Cluster"].value_counts())


# DIMENSIONALITY REDUCTION


pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("\n--- PCA ---")
print("Explained Variance Ratio:", pca.explained_variance_ratio_)


# MODEL PERFORMANCE


kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(log_reg, X_scaled, y_clf, cv=kf)

print("\n--- Cross Validation ---")
print("Mean CV Accuracy:", cv_scores.mean())

# GRAPHS

corr = df[["totalGP","sabhaHeld","gpdpUpload","gpdpApproved"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title("Confusion Matrix")
plt.show()

plt.scatter(X_pca[:,0], X_pca[:,1], c=df["Cluster"])
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title("K-Means Clustering (PCA Reduced)")
plt.show()


print("\n Program executed successfully")
