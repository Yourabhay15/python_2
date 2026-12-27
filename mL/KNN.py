# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.preprocessing import MinMaxScaler
# from sklearn.model_selection import train_test_split
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# df = sns.load_dataset('iris')
# # Display the first few rows of the dataset     
# print(df.head())

# np.random.seed(55)

# ran = np.random.choice(df.index, size=int(len(df)*0.7), replace=False)
# print(ran)

# print(df.info())

# scaler = MinMaxScaler()
# iris_norm = pd.DataFrame(scaler.fit_transform(df.iloc[:, 0:4]), columns=df.columns[0:4])
# print(iris_norm.head())
# print("\nAfter Normalization:")
# print(iris_norm.describe())

# iris_train = iris_norm.iloc[ran, :]
# iris_test = iris_norm.drop(ran, axis=0)
# iris_target_category = df.iloc[ran, 4]
# iris_target_category_test = df.drop(ran, axis=0).iloc[:, 4]

# #KNN
# knn = KNeighborsClassifier(n_neighbors=10)
# knn.fit(iris_train, iris_target_category)
# pr = knn.predict(iris_test)

# #Confusion Matrix
# tab = confusion_matrix(iris_target_category_test, pr)
# print("Confusion Matrix:", tab)

# #Accuracy
# acc = accuracy_score(iris_target_category_test, pr)
# print("Accuracy: {:.4f}".format(acc))

import pandas as pd 
import numpy as np
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

dia = sns.load_dataset('diamonds')
print(dia.head())

# Structure 
print(dia.info())
print(dia.describe())
print(dia.info())

np.random.seed(55)
#using random sampling to select 70% of the data for training
ran = np.random.choice(dia.index, size=int(len(dia)*0.7), replace=False)
print(ran)

#Train-Test Split 90 and 10
train_data = dia.sample(frac=0.9, random_state=1221)
test_data = dia.drop(train_data.index)

#Normalization
scaler = MinMaxScaler()
norm = pd.DataFrame(scaler.fit_transform(dia[['carat', 'depth', 'table', 'x', 'y', 'z']]), columns=dia.columns[0:6])
print(norm.head())
train_data = norm.sample(frac=0.9, random_state=1221)
test_data = norm.drop(train_data.index)

knn = KNeighborsClassifier(n_neighbors=23)
knn.fit(train_data, dia.loc[train_data.index, 'cut'])

predictions = knn.predict(test_data)

#Confusion Matrix
tab = confusion_matrix(dia.loc[test_data.index, 'cut'], predictions)
print("Confusion Matrix:\n", tab)

#Accuracy
acc = accuracy_score(dia.loc[test_data.index, 'cut'], predictions)
print("Accuracy: {:.4f}".format(acc))

# ## Normalization
# scaler = MinMaxScaler()
# norm = pd.DataFrame(scaler.fit_transform(dia[['carat', 'depth', 'table', 'x', 'y', 'z']]), columns=dia.columns[0:6])
# print(norm.head())
# print("\nAfter Normalization:")
# print(norm.describe())

# # Train-Test Split 90 and 10
# train_data = norm.sample(frac=0.9, random_state=1221)
# test_data = norm.drop(train_data.index)

# # Target Variable
# target_train = dia.loc[train_data.index, 'cut']
# target_test = dia.loc[test_data.index, 'cut']

# # KNN Model
# knn = KNeighborsClassifier(n_neighbors=230)
# knn.fit(train_data, target_train)
# # Predict
# pr = knn.predict(test_data)

# # Confusion Matrix
# tab = confusion_matrix(target_test, pr)
# print("Confusion Matrix:\n", tab)

# # Accuracy
# acc = accuracy_score(target_test, pr)
# print("Accuracy: {:.4f}".format(acc))