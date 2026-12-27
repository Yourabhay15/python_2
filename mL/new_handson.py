import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.datasets import load_diabetes

# Load dataset
data = load_diabetes()
diabetes = pd.DataFrame(data.data, columns=data.feature_names)
diabetes['target'] = data.target

print(diabetes.head())

# Normalizing
scaler = MinMaxScaler()
diabetes[['target', 'bmi']] = scaler.fit_transform(diabetes[['target', 'bmi']])

print("After normalizing")
print(diabetes[['target', 'bmi']].head())

# Scatter plot
plt.scatter(diabetes['bmi'], diabetes['target'])
plt.xlabel('BMI')
plt.ylabel('Diabetes Progression')
plt.title('BMI vs Diabetes')
plt.grid(True)
plt.show()

# Linear Regression Model
X = diabetes[['bmi']]
Y = diabetes['target']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, Y_train)

# Predict
checkdiabetes = pd.DataFrame({'bmi': [0.5]})
result = model.predict(checkdiabetes)
print("Predicted Diabetes for BMI 0.5:", result)

# Plot regression line
plt.scatter(X, Y)
plt.plot(X, model.predict(X))
plt.xlabel('BMI')
plt.ylabel('Diabetes Progression')
plt.title('Linear Regression Fit')
plt.show()

# Mean Squared Error
Y_pred = model.predict(X_test)
mse = mean_squared_error(Y_test, Y_pred)
print("Mean Squared Error:", mse)

# R-Square Score    
r2 = r2_score(Y_test, Y_pred)
print(f"R-Square Score: {r2:.4}")

# Mean Absolute Error
mae = mean_absolute_error(Y_test, Y_pred)
print(f"Mean Absolute Error: {mae:.4}")