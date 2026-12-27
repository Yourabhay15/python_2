# # Import libraries
# import pandas as pd
# import numpy as np

# from sklearn.preprocessing import MinMaxScaler
# from sklearn.naive_bayes import GaussianNB
# from sklearn.metrics import confusion_matrix, accuracy_score
# from sklearn.model_selection import train_test_split


# # 1. Load dataset
# df = pd.read_csv(r"C:\Users\lenovo\Downloads\BREAST CANCER.csv")


# # 2. Separate features and target
# X = df.drop("diagnosis", axis=1)
# y = df["diagnosis"]


# # 3. Split data into training and testing
# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42
# )


# # 4. Create scaler
# scaler = MinMaxScaler()


# # 5. Identify numeric columns
# num_cols = X_train.select_dtypes(include=[np.number]).columns


# # 6. Scale training data
# X_train[num_cols] = scaler.fit_transform(X_train[num_cols])


# # 7. Scale testing data
# X_test[num_cols] = scaler.transform(X_test[num_cols])


# # 8. Create Gaussian Naive Bayes model
# model = GaussianNB()


# # 9. Train the model
# model.fit(X_train, y_train)


# # 10. Make predictions
# pred = model.predict(X_test)


# # 11. Confusion Matrix
# tab = confusion_matrix(y_test, pred)

# print("Confusion Matrix:")
# print(tab)


# # 12. Accuracy
# acc = accuracy_score(y_test, pred) * 100

# print("\nAccuracy:", acc, "%")


import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
bc = pd.read_csv(r"C:\Users\lenovo\Downloads\BREAST CANCER.csv")
train = bc.iloc[:450]
test = bc.iloc[450:]
# Separate features and target
X_train = train.drop("diagnosis", axis=1)
y_train = train["diagnosis"]
X_test = test.drop("diagnosis", axis=1)
y_test = test["diagnosis"]
# Normalize data
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Gaussian Naive Bayes
model = GaussianNB()
model.fit(X_train, y_train)
# Prediction
pred = model.predict(X_test)
# Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, pred))
# Accuracy
print("\nAccuracy:", round(accuracy_score(y_test, pred) * 100, 2), "%")
# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, pred))
