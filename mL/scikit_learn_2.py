import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Load dataset
data = pd.read_csv("D:/TEACHING/2024 teaching academic research/R/programs/datasets/LungCap.csv")

# View data structure and summary
print(data.info())
print(data.describe())

# Normalization
#nor <-function(x) { (x -min(x))/(max(x)-min(x))}  
scaler = MinMaxScaler()
data[['Age', 'Height', 'LungCap']] = scaler.fit_transform(data[['Age', 'Height',
                                                                'LungCap']])
print("\nAfter Normalization:")
print(data[['Age', 'Height', 'LungCap']].describe())
# Scatter plot
plt.scatter(data['Age'], data['LungCap'])
plt.xlabel('Age (Normalized)')
plt.ylabel('Lung Capacity')
plt.title('Scatterplot: Age vs Lung Capacity')
plt.grid(True)
plt.show()
# Linear Regression Model
X = data[['Age']]
y = data[['LungCap']]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=34)
model = LinearRegression()
model.fit(X_train, y_train)
# Predict
checklungs = pd.DataFrame({'Age': [9]})
result = model.predict(checklungs)
print("Predicted Lung Capacity for Age 9:", result)  
# Plot regression line
plt.scatter(X, y, color='blue')
plt.plot(X, model.predict(X), color='red', linewidth=3)
plt.xlabel('Age')
plt.ylabel('Lung Capacity')
plt.title('Linear Regression Fit')
plt.show()  
# Mean Squared Error
#Measures average squared difference between actual and predicted values (penalizes large errors)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error (MSE): {mse:.4f}")
# R-Square Score (goodness of fit) ^
r2 = r2_score(y_test, y_pred)
print(f"R-Square Score: {r2:.4f}")
# Mean Absolute Error (average of the absolute differences between actual and predicted values)
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error (MAE): {mae:.4f}")