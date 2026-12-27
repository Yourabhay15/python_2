import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

#load dataset
data = pd.read_csv(r"C:\Users\lenovo\Downloads\LungCap.csv")

data.describe()
data.info()

#Normalizing
scalar = MinMaxScaler()
data[['LungCap', 'Age', 'Height']] = scalar.fit_transform(data[['LungCap', 'Age', 'Height']])
print("after normalizing")
print(data[['LungCap', 'Age', 'Height']].head())

plt.scatter(data['Age'], data['LungCap'])
plt.xlabel('Age')
plt.ylabel('LungCap')
plt.title('Age vs LungCap')
plt.grid(True)
plt.show()

#Correlation between Age and LungCap
correlation = data['Age'].corr(data['LungCap']) 
print(f"Correlation between Age and LungCap: {correlation:.4f}")

#Linear Regression Model
X = data[['Age']]
Y = data['LungCap']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
#Random state is set to 42 for reproducibility of results. This means that every time you run the code, the same random split of the data will be generated, allowing for consistent results across different runs.
model = LinearRegression()
model.fit(X_train, Y_train)
#Predict 
checklungs = pd.DataFrame({'Age': [9]})
result = model.predict(checklungs)
print("Predicted Lung Capacity for Age 9:", result)

#Plot the regression line
plt.scatter(X, Y, color='blue')
plt.plot(X, model.predict(X), color='red', linewidth=3)
plt.xlabel('Age')
plt.ylabel('LungCap')
plt.title('Linear Regression fit')
plt.show()

#Mean Squared Error
Y_pred = model.predict(X_test)
mse = mean_squared_error(Y_test, Y_pred)
print("Mean Squared Error:", mse)

#R-Square Score
r2 = r2_score(Y_test, Y_pred)
print(f"R-Square Score: {r2:.4}")

#Mean Absolute Error
mae = mean_absolute_error(Y_test, Y_pred)
print(f"Mean Absolute Error: {mae:.4}")

#Using multiple linear regression to predict LungCap based on Age, Height, and LungCap status
