
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split

# 1. Create dummy regression data
X = np.random.rand(100, 3) # 100 samples, 3 features
y = np.random.rand(100)     # Continuous target variable

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Instantiate the baseline model
base_knn = KNeighborsRegressor()

# 3. Define the "Grid" of hyperparameters you want to test
# We will test 5 different neighbor sizes and 2 different distance metrics
param_grid = {
    'n_neighbors':[3],
    'weights': ['uniform', 'distance']
}

# 4. Set up the Grid Search with 5-Fold Cross-Validation
# cv=5 means it splits the training data 5 times to validate performance
grid_search = GridSearchCV(estimator=base_knn, 
                           param_grid=param_grid, 
                           cv=5, 
                           scoring='neg_mean_squared_error', # Evaluates based on MSE
                           n_jobs=-1)                       # Uses all computer cores

# 5. Fit the grid search to your training data
grid_search.fit(X_train, y_train)

# 6. Extract the best settings discovered
print("Best Hyperparameters Found:", grid_search.best_params_)
print("Best Cross-Validated Score:", -grid_search.best_score_) # Flips negative sign back to positive MSE

# 7. Make predictions using the automatically optimized model
best_model = grid_search.best_estimator_
predictions = best_model.predict(X_test)

from sklearn.metrics import mean_squared_error, r2_score

# 1. Grab the optimized model from your grid search
best_model = grid_search.best_estimator_

# 2. Predict on your unseen test data
y_pred = best_model.predict(X_test)

# 3. Calculate evaluation metrics
test_mse = mean_squared_error(y_test, y_pred)
test_r2 = r2_score(y_test, y_pred)

print(f"Final Test MSE: {test_mse:.4f}")
print(f"Final Test R-squared (R²): {test_r2:.4f}")
