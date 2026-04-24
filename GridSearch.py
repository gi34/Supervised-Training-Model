from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
import pandas as pd

df=pd.read_csv('covid.csv')
X = df[['cases_pvax', 'cases_unvax', 'cases_fvax']]
mean = df['cases_boost'].mean()
median = df['cases_boost'].median()

df['boost'] = pd.cut(df['cases_boost'],bins=[-float('inf'), median, mean, float('inf')],labels=['low', 'medium', 'high'])
y=df['boost']

#Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
#Splitting the dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

#GridSearchCV
model=DecisionTreeClassifier(random_state=42)

param_grid = {
   'criterion': ['gini', 'entropy'],
   'max_depth': [10, 50, 100, 5],
   'min_samples_split': [5, 10, 20],
   'min_samples_leaf': [1, 10, 20]
}

grid_search = GridSearchCV(estimator=model, param_grid=param_grid,
                          cv=5, n_jobs=-1, verbose=2)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

predictions = best_model.predict(X_test)

# Determine the best hyperparameters
print("\nBest parameters found: ", grid_search.best_params_)
