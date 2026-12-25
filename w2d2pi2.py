import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif, chi2

# 1. Data
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# 2. f_classif - Top 10
selector_f = SelectKBest(score_func=f_classif, k=10)
X_f = selector_f.fit_transform(X, y)
f_scores = pd.DataFrame({
    'Feature': data.feature_names,
    'f_classif_Score': selector_f.scores_
}).sort_values(by='f_classif_Score', ascending=False)

print("Top 10 - f_classif:")
print(f_scores.head(10))

# 3. chi2 - Top 10 (chi2 ko positive values chahiye, ye dataset positive hai)
selector_chi = SelectKBest(score_func=chi2, k=10)
X_chi = selector_chi.fit_transform(X, y)
chi_scores = pd.DataFrame({
    'Feature': data.feature_names,
    'chi2_Score': selector_chi.scores_
}).sort_values(by='chi2_Score', ascending=False)

print("\nTop 10 - chi2:")
print(chi_scores.head(10))

# 4. Compare - Common features?
print("\nCommon in both Top 10:")
print(set(f_scores.head(10)['Feature']) & set(chi_scores.head(10)['Feature']))