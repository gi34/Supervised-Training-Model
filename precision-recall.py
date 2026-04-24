import pandas as pd
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_recall_curve,average_precision_score
from sklearn.multiclass import OneVsRestClassifier
import matplotlib.pyplot as plt
from itertools import cycle
from sklearn.naive_bayes import GaussianNB

# Load and prepare data
df = pd.read_csv('covid.csv')
X = df[['cases_pvax', 'cases_unvax', 'cases_fvax']]
mean = df['cases_boost'].mean()
median = df['cases_boost'].median()
df['boost'] = pd.cut(df['cases_boost'], bins=[-float('inf'), median, mean, float('inf')], labels=['low', 'medium', 'high'])

y = df['boost']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Binarize the output
y_bin = label_binarize(y, classes=['low', 'medium', 'high'])
n_classes = y_bin.shape[1]

# Splitting the dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_bin, test_size=0.2, random_state=42)

#________________________________________________________________________________________________________
# Train the kNN model with OneVsRest strategy
knn_model = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=4))
knn_model.fit(X_train, y_train)
y_score = knn_model.predict_proba(X_test)

# Compute ROC curve and ROC area for each class
# Compute Precision-Recall curve and average precision score for each class
precision = dict()
recall = dict()
average_precision = dict()
for i in range(n_classes):
    precision[i], recall[i], _ = precision_recall_curve(y_test[:, i], y_score[:, i])
    average_precision[i] = average_precision_score(y_test[:, i], y_score[:, i])

# Compute micro-average Precision-Recall curve and average precision score
precision["micro"], recall["micro"], _ = precision_recall_curve(y_test.ravel(), y_score.ravel())
average_precision["micro"] = average_precision_score(y_test, y_score, average="micro")

# Plot Precision-Recall curves
plt.figure()
colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
class_labels = ['low', 'medium', 'high']  # Define the class labels

for i, color in zip(range(n_classes), colors):
    plt.plot(recall[i], precision[i], color=color, lw=2,
             label='Precision-Recall curve of {0} (area = {1:0.2f})'
             ''.format(class_labels[i], average_precision[i]))  # Use class_labels[i] here

plt.plot(recall["micro"], precision["micro"], color='deeppink', linestyle=':', linewidth=4,
         label='micro-average Precision-Recall curve (area = {0:0.2f})'.format(average_precision["micro"]))

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall curve to Multi-class using kNN')
plt.legend(loc="lower left")
plt.show()

#_____________________________________________________________________________________________________
#tree
tree_model = OneVsRestClassifier(DecisionTreeClassifier(criterion='entropy', max_depth=10, min_samples_leaf=1, min_samples_split=10, random_state=42))
tree_model.fit(X_train, y_train)
y_score = tree_model.predict_proba(X_test)

# Compute Precision-Recall curve and average precision score for each class
precision = dict()
recall = dict()
average_precision = dict()
for i in range(n_classes):
    precision[i], recall[i], _ = precision_recall_curve(y_test[:, i], y_score[:, i])
    average_precision[i] = average_precision_score(y_test[:, i], y_score[:, i])

# Compute micro-average Precision-Recall curve and average precision score
precision["micro"], recall["micro"], _ = precision_recall_curve(y_test.ravel(), y_score.ravel())
average_precision["micro"] = average_precision_score(y_test, y_score, average="micro")

# Plot Precision-Recall curves
plt.figure()
colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
class_labels = ['low', 'medium', 'high']  # Define the class labels

for i, color in zip(range(n_classes), colors):
    plt.plot(recall[i], precision[i], color=color, lw=2,
             label='Precision-Recall curve of {0} (area = {1:0.2f})'
             ''.format(class_labels[i], average_precision[i]))  # Use class_labels[i] here

plt.plot(recall["micro"], precision["micro"], color='deeppink', linestyle=':', linewidth=4,
         label='micro-average Precision-Recall curve (area = {0:0.2f})'.format(average_precision["micro"]))

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall curve to Multi-class using Decision Tree')
plt.legend(loc="lower left")
plt.show()

#________________________________________________________________________________________________________
# naive bayes
bayes_model = OneVsRestClassifier(GaussianNB())
bayes_model.fit(X_train, y_train)
y_score = bayes_model.predict_proba(X_test)

# Compute Precision-Recall curve and average precision score for each class
precision = dict()
recall = dict()
average_precision = dict()
for i in range(n_classes):
    precision[i], recall[i], _ = precision_recall_curve(y_test[:, i], y_score[:, i])
    average_precision[i] = average_precision_score(y_test[:, i], y_score[:, i])

# Compute micro-average Precision-Recall curve and average precision score
precision["micro"], recall["micro"], _ = precision_recall_curve(y_test.ravel(), y_score.ravel())
average_precision["micro"] = average_precision_score(y_test, y_score, average="micro")

# Plot Precision-Recall curves
plt.figure()
colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
class_labels = ['low', 'medium', 'high']  # Define the class labels

for i, color in zip(range(n_classes), colors):
    plt.plot(recall[i], precision[i], color=color, lw=2,
             label='Precision-Recall curve of {0} (area = {1:0.2f})'
             ''.format(class_labels[i], average_precision[i]))  # Use class_labels[i] here

plt.plot(recall["micro"], precision["micro"], color='deeppink', linestyle=':', linewidth=4,
         label='micro-average Precision-Recall curve (area = {0:0.2f})'.format(average_precision["micro"]))

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall curve to Multi-class using Naive Bayes')
plt.legend(loc="lower left")
plt.show()
