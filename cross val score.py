import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, f1_score, recall_score
import matplotlib.pyplot as plt

df = pd.read_csv('covid.csv')
X = df[['cases_pvax', 'cases_unvax', 'cases_fvax']]
mean = df['cases_boost'].mean()
median = df['cases_boost'].median()
df['boost'] = pd.cut(df['cases_boost'], bins=[-float('inf'), median, mean, float('inf')], labels=['low', 'medium', 'high'])

y = df['boost']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Splitting the dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Cross-validation using cross_val_score
k_values = range(1, 10)
scores = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    score = cross_val_score(knn, X_train, y_train, cv=5)
    scores.append(np.mean(score))

# Print the scores
for k, score in zip(k_values, scores):
    print(f"K value: {k}, Mean Score: {score:.6f}")

best_k = k_values[np.argmax(scores)]
best_score = max(scores)

print(f"Best K value: {best_k}")
print(f"Highest Mean Score: {best_score:.6f}")

# Plot the metrics
accuracies = []
precisions = []
recalls = []
f1_scores = []

for k in k_values:
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(X_train, y_train)
    y_pred = knn_model.predict(X_test)

    accuracies.append(accuracy_score(y_test, y_pred))
    precisions.append(precision_score(y_test, y_pred, average='weighted'))
    recalls.append(recall_score(y_test, y_pred, average='weighted'))
    f1_scores.append(f1_score(y_test, y_pred, average='weighted'))

plt.figure(figsize=(12,8))
plt.plot(k_values, accuracies, label='Accuracy', marker='o')
plt.plot(k_values, precisions, label='Precision', marker='o')
plt.plot(k_values, recalls, label='Recall', marker='o')
plt.plot(k_values, f1_scores, label='F1-Score', marker='o')

plt.xlabel('k')
plt.ylabel('Score')
plt.title('Evaluation Metrics vs k in kNN')
plt.legend()
plt.grid(True)
plt.show()
