# from sklearn.datasets import load_iris
# from sklearn.tree import DecisionTreeClassifier, plot_tree
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# import matplotlib.pyplot as plt 

# iris = load_iris()
# x = iris.data
# y = iris.target

# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=88)

# clf = DecisionTreeClassifier()
# clf.fit(x_train, y_train)

# y_pred = clf.predict(x_test)
# accuracy = accuracy_score(y_test, y_pred)
# print(f"Accuracy: {accuracy}")  

# #plotting the decision tree
# plt.figure(figsize=(12,8))
# plot_tree(clf, filled=True, feature_names=iris.feature_names, class_names=iris.target_names)
# plt.title("Decision Tree for Iris Dataset")
# plt.show()


# #figure..  then classification report and confusion matrix
# print("Classification Report:\n", classification_report(y_test, y_pred))
# print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Load the Diamonds dataset
dia = sns.load_dataset('diamonds')

# Prepare features and target
X = dia.drop(columns=['price', 'cut', 'color', 'clarity'])
y = pd.Categorical(dia['cut']).codes

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=105
)

# Create and train the Decision Tree Classifier
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Make predictions
y_pred = clf.predict(X_test)

# Evaluate the model
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(
    y_test, y_pred,
    target_names=pd.Categorical(dia['cut']).categories
))

print("Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# Plot the decision tree (first few levels for readability)
plt.figure(figsize=(20, 10))
plot_tree(
    clf,
    max_depth=3,
    filled=True,
    feature_names=X.columns,
    class_names=pd.Categorical(dia['cut']).categories,
    rounded=True,
    fontsize=9
)
plt.title("Decision Tree for Diamonds Dataset")
plt.show()

# Plot confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=pd.Categorical(dia['cut']).categories,
    yticklabels=pd.Categorical(dia['cut']).categories
)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Confusion Matrix - Diamonds Dataset")
plt.show()
