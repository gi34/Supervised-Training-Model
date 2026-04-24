import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

# Load data
df = pd.read_csv('covid.csv')

# Extract features and target
X = df[['cases_pvax', 'cases_unvax', 'cases_fvax']]
mean = df['cases_boost'].mean()
median = df['cases_boost'].median()

# Binning cases_boost
df['boost'] = pd.cut(df['cases_boost'], bins=[-float('inf'), median, mean, float('inf')],
                     labels=['low', 'medium', 'high'])
y = df['boost']

# Convert categorical labels to numeric
y = y.cat.codes

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Pairs of features to plot
pairs = [[0, 1], [0, 2], [1, 2]]
feature_names = ['Cases Partially Vaccinated', 'Cases Unvaccinated', 'Cases Fully Vaccinated']

# Train Naive Bayes classifier
classifier = GaussianNB()
classifier.fit(X_train, y_train)

# Plot decision boundaries for each pair of features
plt.figure(figsize=(15, 5))

for pairidx, pair in enumerate(pairs):
    # Select two features for visualization
    X_pair = X_train[:, pair]

    # Create a mesh grid for the two selected features
    x_min, x_max = X_pair[:, 0].min() - 1, X_pair[:, 0].max() + 1
    y_min, y_max = X_pair[:, 1].min() - 1, X_pair[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                         np.arange(y_min, y_max, 0.01))

    # Predict for the grid points
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    grid_points_full = np.zeros((grid_points.shape[0], X_train.shape[1]))
    grid_points_full[:, pair] = grid_points
    fixed_indices = list(set(range(X_train.shape[1])) - set(pair))
    for idx in fixed_indices:
        grid_points_full[:, idx] = X_train[:, idx].mean()

    predictions = classifier.predict(grid_points_full)
    predictions = predictions.reshape(xx.shape)

    # Ensure predictions are numeric and contain no NaN values
    predictions = np.array(predictions, dtype=float)

    plt.subplot(1, 3, pairidx + 1)
    plt.contourf(xx, yy, predictions, alpha=0.75, cmap=ListedColormap(('orange', 'green', 'red')))
    plt.xlabel(feature_names[pair[0]])
    plt.ylabel(feature_names[pair[1]])

    # Plot the training points
    for i, color in zip(range(len(np.unique(y_train))), 'rgb'):
        idx = np.where(y_train == i)
        plt.scatter(X_pair[idx, 0], X_pair[idx, 1], c=color, label=['low', 'medium', 'high'][i], edgecolor='black', s=15)

plt.suptitle("Decision surface of a Naive Bayes classifier using paired features")
plt.legend(loc='lower right', borderpad=0, handletextpad=0)
plt.tight_layout()
plt.show()
