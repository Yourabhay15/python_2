# import pandas as pd
# from sklearn.linear_model import LinearRegression

# df = pd.read_csv(r'C:\Users\lenovo\Desktop\pp\Linear_reg\salary_data.csv')

# x = df[['YearsExperience']]
# y = df['Salary']

# # Create and train the model
# model = LinearRegression()
# model.fit(x, y)

# # Make predictions
# # predictions = model.predict(x)

# # Print model parameters
# print("Coefficient:", model.coef_[0])
# print("Intercept:", model.intercept_)


import numpy as np
# print(np.__version__)

# arr = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
# print(arr)
# # print(type(arr))
# arr1 = np.array([1, 2, 3], dtype=float)
# # arr2 = np.array([[1, 2], [3, 4]])   
# # arr3 = np.array([[[1]], [[2]], [[3]], [[4]]])
# print(arr1.dtype)
# print(arr1.ndim)
# print(arr2.ndim)
# print(arr3.ndim)
# print(arr1.shape)       
# print(arr2.shape)
# print(arr3.shape)
# print(arr1.size)
# print(arr2.size)
# print(arr3.size)

# arr1 = np.ones((3, 4))
# print(arr1)

a = np.arange(12)

print(a.reshape(2,2,3))

arr = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(arr.flatten())