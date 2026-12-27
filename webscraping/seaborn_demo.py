import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

data = sns.load_dataset("penguins")
print(data.head())

print(data.isnull().sum())
# Fill missing
data['sex'] = data['sex'].fillna(data['sex'].mode()[0])
data['body_mass_g'] = data['body_mass_g'].fillna(data['body_mass_g'].median())
data['bill_length_mm'] = data['bill_length_mm'].fillna(data['bill_length_mm'].median())
data['bill_depth_mm'] = data['bill_depth_mm'].fillna(data['bill_depth_mm'].median())
data['flipper_length_mm'] = data['flipper_length_mm'].fillna(data['flipper_length_mm'].median())
print(data.isnull().sum())

# Encode categorical variables
data = pd.get_dummies(data, columns=['species', 'island', 'sex'], drop_first=True)  
print(data.head())

# Normalizing
scaler = MinMaxScaler()
data[['body_mass_g', 'bill_length_mm', 'bill_depth_mm', 'flipper_length_mm']] = scaler.fit_transform(data[['body_mass_g', 'bill_length_mm', 'bill_depth_mm', 'flipper_length_mm']])
print("After normalizing")
print(data[['body_mass_g', 'bill_length_mm', 'bill_depth_mm', 'flipper_length_mm']].head())

# Scatter plot
plt.scatter(data['bill_length_mm'], data['body_mass_g'])
plt.xlabel('Bill Length (mm)')
plt.ylabel('Body Mass (g)')
plt.title('Bill Length vs Body Mass')
plt.grid(True)  
plt.show()

# Linear Regression Model
X = data[['bill_length_mm']]
Y = data['body_mass_g']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, Y_train)
# Predict
checkpenguin = pd.DataFrame({'bill_length_mm': [0.5]})
result = model.predict(checkpenguin)
print("Predicted Body Mass for Bill Length 0.5:", result)
# Plot regression line
plt.scatter(X, Y, color='blue')
plt.plot(X, model.predict(X), color='red', linewidth=3)
plt.xlabel('Bill Length (mm)')
plt.ylabel('Body Mass (g)')
plt.title('Linear Regression Fit')
plt.show()
# Mean Squared Error
Y_pred = model.predict(X_test)
mse = mean_squared_error(Y_test, Y_pred)
