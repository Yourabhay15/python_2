# Use diabetes dataset from folder dataset to predict BMI wrt to age
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

data = pd.read_csv(r"C:\Users\lenovo\Desktop\Data Visualisation\diabetes.csv")
print(data.head())

#Replace zeros of BMI and Age if
data['BMI'] = data['BMI'].replace(0, data['BMI'].mean())
data['Age'] = data['Age'].replace(0, data['Age'].mean())

# Normalizing
scaler = MinMaxScaler()
data[['Age', 'BMI']] = scaler.fit_transform(data[['Age', 'BMI']])
print("After normalizing")
print(data[['Age', 'BMI']].head())

# Scatter plot
plt.scatter(data['Age'], data['BMI'])
plt.xlabel('Age')
plt.ylabel('BMI')
plt.title('Age vs BMI')
plt.grid(True)
plt.show()
