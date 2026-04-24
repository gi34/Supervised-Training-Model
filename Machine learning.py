from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import StandardScaler
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import GaussianNB

df=pd.read_csv('covid.csv')
X = df[['cases_pvax', 'cases_unvax', 'cases_fvax']]
mean = df['cases_boost'].mean()
median = df['cases_boost'].median()

df['boost'] = pd.cut(df['cases_boost'],bins=[-float('inf'), median, mean, float('inf')],
           labels=['low', 'medium', 'high'])

y=df['boost']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

#tree
model=DecisionTreeClassifier(criterion='entropy',max_depth=10,min_samples_leaf=1,min_samples_split=10,random_state=42)
model.fit(X_train,y_train)
predictions=model.predict(X_test)
print('classification report for decision tree: \n',classification_report(y_test,predictions))
print('confusion matrix for decision tree: \n',confusion_matrix(y_test,predictions))

#plot tree
fig = plt.figure(figsize=(10, 5))
_ = plot_tree(model,
              feature_names=X.columns,
              class_names=model.classes_,
              filled=True)
fig.savefig("decision_tree.png")

# Compute the confusion matrix
cm = confusion_matrix(y_test, predictions, labels=model.classes_)

# Create a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix Heatmap for decision tree')
plt.show()

#kNN
knn_model = KNeighborsClassifier(n_neighbors=4)
knn_model.fit(X_train,y_train)
y_pred= knn_model.predict(X_test)
print('classification report for knn: \n',classification_report(y_test,y_pred))
print('confusion matrix for knn: \n',confusion_matrix(y_test,y_pred))

# Compute the confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=knn_model.classes_)

# Create a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=knn_model.classes_, yticklabels=knn_model.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix Heatmap for kNN')
plt.show()


#Naive Bayes

# Build a Gaussian Classifier
Gmodel = GaussianNB()

# Model training
Gmodel.fit(X_train, y_train)

# Predict Output
predicted = Gmodel.predict(X_test)

print('classification report for Naive Bayes:\n',classification_report(y_test,predicted))
print('confusion matrix for Naive Bayes:\n',confusion_matrix(y_test,predicted))

# Compute the confusion matrix
cm = confusion_matrix(y_test, predicted, labels=Gmodel.classes_)

# Create a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=Gmodel.classes_, yticklabels=Gmodel.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix Heatmap for Naive Bayes')
plt.show()
