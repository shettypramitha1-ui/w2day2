import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, Normalizer

# 1. Dataset load
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
print("Original Data:")
print(X.head())
print(X.describe().loc[['mean','std','min','max']])

# 2. 4 Scalers
scalers = {
    "Standard": StandardScaler(),
    "MinMax": MinMaxScaler(),
    "Robust": RobustScaler(),
    "Normalizer": Normalizer()
}

# 3. Ek column pe compare - 'mean radius'
col = 'mean radius'
plt.figure(figsize=(12, 8))

for i, (name, scaler) in enumerate(scalers.items(), 1):
    X_scaled = scaler.fit_transform(X[[col]])
    plt.subplot(2, 2, i)
    plt.hist(X_scaled, bins=30, color='skyblue', edgecolor='black')
    plt.title(f"{name} Scaler - {col}")
    plt.xlabel("Scaled Value")

plt.tight_layout()
plt.savefig("scalers_comparison.png")
plt.show()

print("\nDone! Plot saved as scalers_comparison.png")