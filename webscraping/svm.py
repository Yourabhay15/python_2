# from sklearn.datasets import load_breast_cancer
# import matplotlib.pyplot as plt
# from sklearn.inspection import DecisionBoundaryDisplay
# from sklearn.svm import SVC
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# from sklearn.metrics import roc_curve, auc
# import pandas as pd

# cancer = load_breast_cancer()
# df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
# df['target'] = cancer.target    
# print(df.head())
# print(df.describe())
# print(df.info())

# X = cancer.data[:, :2]  # Use only the first two features for visualization
# y = cancer.target

# # Train SVM Model
# svm = SVC(kernel='linear')
# svm.fit(X, y)

# # Plot decision boundary

# DecisionBoundaryDisplay.from_estimator(svm, 
#                                         X,
#                                         response_method="predict",
#                                         cmap="Pastel1",
#                                         alpha=0.8,
#                                         xlabel=cancer.feature_names[0],
#                                         ylabel=cancer.feature_names[1]
# )
# # Scatter plot 
# plt.scatter(X[:, 0], X[:, 1], s=30, edgecolors='black')
# plt.title("SVM Decision Boundary on Breast Cancer Dataset")
# plt.show()

# # Evaluate the model
# print("Accuracy:", accuracy_score(y, svm.predict(X)))
# print(classification_report(y, svm.predict(X)))
# print(confusion_matrix(y, svm.predict(X)))

#SVM with iris dataset

import pandas as pd
from sklearn import datasets

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc

df = datasets.load_iris()
X = df.data
y = df.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)