import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFE
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Data
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# 2. Scaling - RFE ke liye zaroori
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=data.feature_names)

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 4. RFE - Top 5 features
model = LogisticRegression(max_iter=1000)
rfe = RFE(model, n_features_to_select=5)
rfe.fit(X_train, y_train)

selected = X.columns[rfe.support_]
print("Top 5 Features selected by RFE:")
print(list(selected))
print("\nRanking of all features:")
print(pd.DataFrame({'Feature': X.columns, 'Rank': rfe.ranking_}).sort_values('Rank'))

# 5. Accuracy - Sirf Top 5 se
X_train_rfe = rfe.transform(X_train)
X_test_rfe = rfe.transform(X_test)
model.fit(X_train_rfe, y_train)
print("\nAccuracy with only Top 5 features:", accuracy_score(y_test, model.predict(X_test_rfe)))

# 6. Accuracy - Saare features se
model.fit(X_train, y_train)
print("Accuracy with ALL features:", accuracy_score(y_test, model.predict(X_test)))