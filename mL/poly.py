import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split


# Loading the dataset
data = fetch_california_housing()

# Taking MedInc as X
X = data.data[:, 0].reshape(-1, 1)

# Taking house value as y
y = data.target


# Print the first 5 rows of the dataset
print(data.data[:5])


# -----------------------------------------
# Visualize the data
# -----------------------------------------

plt.scatter(X, y, color='blue', alpha=0.5)

plt.xlabel('MedInc')
plt.ylabel('MedHouseVal')
plt.title('MedInc vs MedHouseVal')

plt.show()


# -----------------------------------------
# Linear Regression Model
# -----------------------------------------

linear_model = LinearRegression()

linear_model.fit(X, y)


# Predict
y_pred = linear_model.predict(X)

print("Predicted values:", y_pred[:5])


# Visualize Linear Regression
plt.scatter(X, y, color='blue', alpha=0.5)

plt.plot(X, y_pred, color='red', linewidth=2)

plt.xlabel('MedInc')
plt.ylabel('MedHouseVal')
plt.title('Linear Regression Fit')

plt.show()


# -----------------------------------------
# Polynomial Regression Degree 1
# -----------------------------------------

poly = PolynomialFeatures(degree=1)

poly_X = poly.fit_transform(X)


poly_model = LinearRegression()

poly_model.fit(poly_X, y)


# Predict
y_poly_pred = poly_model.predict(poly_X)

print("Polynomial Degree 1 Predicted values:", y_poly_pred[:5])


# Visualize Polynomial Regression Degree 1
plt.scatter(X, y, color='blue', alpha=0.5)

plt.scatter(X, y_poly_pred, color='red', alpha=0.5)

plt.xlabel('MedInc')
plt.ylabel('MedHouseVal')
plt.title('Polynomial Regression Fit - Degree 1')

plt.show()


# -----------------------------------------
# Polynomial Regression Degree 2
# -----------------------------------------

poly2 = PolynomialFeatures(degree=2)

poly2_X = poly2.fit_transform(X)


poly2_model = LinearRegression()

poly2_model.fit(poly2_X, y)


# Predict
y_poly2_pred = poly2_model.predict(poly2_X)

print("Polynomial Degree 2 Predicted values:", y_poly2_pred[:5])


# Visualize Polynomial Regression Degree 2
plt.scatter(X, y, color='blue', alpha=0.5)

plt.scatter(X, y_poly2_pred, color='red', alpha=0.5)

plt.xlabel('MedInc')
plt.ylabel('MedHouseVal')
plt.title('Polynomial Regression Fit - Degree 2')

plt.show()


# -----------------------------------------
# Comparing R2 Score
# -----------------------------------------

print("\n-----------------------------")
print("R2 SCORE")
print("-----------------------------")

print(
    "Linear Regression R2 Score:",
    r2_score(y, y_pred)
)

print(
    "Polynomial Regression R2 Score (Degree 1):",
    r2_score(y, y_poly_pred)
)

print(
    "Polynomial Regression R2 Score (Degree 2):",
    r2_score(y, y_poly2_pred)
)


# -----------------------------------------
# Comparing Mean Squared Error
# -----------------------------------------

print("\n-----------------------------")
print("MEAN SQUARED ERROR")
print("-----------------------------")

print(
    "Linear Regression MSE:",
    mean_squared_error(y, y_pred)
)

print(
    "Polynomial Regression MSE (Degree 1):",
    mean_squared_error(y, y_poly_pred)
)

print(
    "Polynomial Regression MSE (Degree 2):",
    mean_squared_error(y, y_poly2_pred)
)


# -----------------------------------------
# Comparing Mean Absolute Error
# -----------------------------------------

print("\n-----------------------------")
print("MEAN ABSOLUTE ERROR")
print("-----------------------------")

print(
    "Linear Regression MAE:",
    mean_absolute_error(y, y_pred)
)

print(
    "Polynomial Regression MAE (Degree 1):",
    mean_absolute_error(y, y_poly_pred)
)

print(
    "Polynomial Regression MAE (Degree 2):",
    mean_absolute_error(y, y_poly2_pred)
)


# =====================================================
# Creating Train and Test Sets
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------------------
# Linear Regression using Train/Test
# -----------------------------------------

linear_model2 = LinearRegression()

linear_model2.fit(X_train, y_train)


# Predict on training data
y_train_pred = linear_model2.predict(X_train)

# Predict on testing data
y_test_pred = linear_model2.predict(X_test)


print("\n-----------------------------")
print("LINEAR REGRESSION")
print("-----------------------------")

print(
    "Train R2 Score:",
    r2_score(y_train, y_train_pred)
)

print(
    "Test R2 Score:",
    r2_score(y_test, y_test_pred)
)


# -----------------------------------------
# Polynomial Regression Degree 1
# -----------------------------------------

poly = PolynomialFeatures(degree=1)


# Convert training data
x_poly_train = poly.fit_transform(X_train)

# Convert testing data
x_poly_test = poly.transform(X_test)


poly_model2 = LinearRegression()

poly_model2.fit(x_poly_train, y_train)


# Predict training data
y_train_poly_pred = poly_model2.predict(x_poly_train)

# Predict testing data
y_test_poly_pred = poly_model2.predict(x_poly_test)


print("\n-----------------------------")
print("POLYNOMIAL REGRESSION DEGREE 1")
print("-----------------------------")

print(
    "Train R2 Score:",
    r2_score(y_train, y_train_poly_pred)
)

print(
    "Test R2 Score:",
    r2_score(y_test, y_test_poly_pred)
)


# -----------------------------------------
# Polynomial Regression Degree 2
# -----------------------------------------

poly2 = PolynomialFeatures(degree=2)


# Convert training data
x_poly2_train = poly2.fit_transform(X_train)

# Convert testing data
x_poly2_test = poly2.transform(X_test)


poly2_model2 = LinearRegression()

poly2_model2.fit(x_poly2_train, y_train)


# Predict training data
y_train_poly2_pred = poly2_model2.predict(x_poly2_train)

# Predict testing data
y_test_poly2_pred = poly2_model2.predict(x_poly2_test)


print("\n-----------------------------")
print("POLYNOMIAL REGRESSION DEGREE 2")
print("-----------------------------")

print(
    "Train R2 Score:",
    r2_score(y_train, y_train_poly2_pred)
)

print(
    "Test R2 Score:",
    r2_score(y_test, y_test_poly2_pred)
)


# -----------------------------------------
# Final Comparison
# -----------------------------------------

print("\n======================================")
print("FINAL COMPARISON")
print("======================================")


print("\nLinear Regression")
print("R2 Score:",
      r2_score(y_test, y_test_pred))

print("MSE:",
      mean_squared_error(y_test, y_test_pred))

print("MAE:",
      mean_absolute_error(y_test, y_test_pred))


print("\nPolynomial Regression Degree 1")
print("R2 Score:",
      r2_score(y_test, y_test_poly_pred))

print("MSE:",
      mean_squared_error(y_test, y_test_poly_pred))

print("MAE:",
      mean_absolute_error(y_test, y_test_poly_pred))


print("\nPolynomial Regression Degree 2")
print("R2 Score:",
      r2_score(y_test, y_test_poly2_pred))

print("MSE:",
      mean_squared_error(y_test, y_test_poly2_pred))

print("MAE:",
      mean_absolute_error(y_test, y_test_poly2_pred))

# Hands on 1:
# Evaluate Naive Bayes and Logistic Regression
# for Cancer built-in dataset

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


# Load cancer dataset
data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Shape:", X.shape)
print("Target Names:", data.target_names)


# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# -------------------------------------------------
# Naive Bayes
# -------------------------------------------------

nb_model = GaussianNB()

# Train the model
nb_model.fit(X_train, y_train)

# Predict
y_pred_nb = nb_model.predict(X_test)

# Calculate accuracy
nb_accuracy = accuracy_score(y_test, y_pred_nb)

print("\n-----------------------------")
print("NAIVE BAYES")
print("-----------------------------")

print("Accuracy:", nb_accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_nb))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred_nb,
    target_names=data.target_names
))


# -------------------------------------------------
# Logistic Regression
# -------------------------------------------------

lr_model = LogisticRegression(max_iter=10000)

# Train the model
lr_model.fit(X_train, y_train)

# Predict
y_pred_lr = lr_model.predict(X_test)

# Calculate accuracy
lr_accuracy = accuracy_score(y_test, y_pred_lr)

print("\n-----------------------------")
print("LOGISTIC REGRESSION")
print("-----------------------------")

print("Accuracy:", lr_accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred_lr,
    target_names=data.target_names
))


# -------------------------------------------------
# Compare both models
# -------------------------------------------------

print("\n=============================")
print("MODEL COMPARISON")
print("=============================")

print("Naive Bayes Accuracy       :", nb_accuracy)
print("Logistic Regression Accuracy:", lr_accuracy)


# Plot accuracy comparison

models = ["Naive Bayes", "Logistic Regression"]
accuracies = [nb_accuracy, lr_accuracy]

plt.bar(models, accuracies)

plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.title("Naive Bayes vs Logistic Regression")

plt.ylim(0, 1)

plt.show()


# Conclusion

if nb_accuracy > lr_accuracy:
    print("\nConclusion:")
    print("Naive Bayes performs better on this dataset.")
elif lr_accuracy > nb_accuracy:
    print("\nConclusion:")
    print("Logistic Regression performs better on this dataset.")
else:
    print("\nConclusion:")
    print("Both models perform similarly on this dataset.")


# Hands on 2:
# Use tips built-in dataset to predict tip amount
# based on total bill.
# Check whether there is a relationship between
# total bill and tip using Linear Regression.


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score


# -------------------------------------------------
# Load Tips Dataset
# -------------------------------------------------

df = sns.load_dataset("tips")

print("First 5 rows:")
print(df.head())


# Check dataset information
print("\nDataset Information:")
print(df.info())


# Check statistical information
print("\nStatistical Information:")
print(df.describe())


# -------------------------------------------------
# Check relationship between Total Bill and Tip
# -------------------------------------------------

print("\nCorrelation between Total Bill and Tip:")

correlation = df[["total_bill", "tip"]].corr()

print(correlation)


# -------------------------------------------------
# Visualize relationship
# -------------------------------------------------

plt.scatter(df["total_bill"], df["tip"])

plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.title("Total Bill vs Tip")

plt.show()


# -------------------------------------------------
# Regression plot
# -------------------------------------------------

sns.regplot(
    x="total_bill",
    y="tip",
    data=df
)

plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.title("Regression Line: Total Bill vs Tip")

plt.show()


# -------------------------------------------------
# Prepare X and Y
# -------------------------------------------------

# Independent variable
X = df[["total_bill"]]

# Dependent variable
y = df["tip"]


# -------------------------------------------------
# Split data into training and testing
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# -------------------------------------------------
# Create Linear Regression Model
# -------------------------------------------------

model = LinearRegression()


# Train the model
model.fit(X_train, y_train)


# -------------------------------------------------
# Make Predictions
# -------------------------------------------------

y_pred = model.predict(X_test)

print("\nPredicted Tip Values:")
print(y_pred)


# -------------------------------------------------
# Display Regression Equation
# -------------------------------------------------

print("\nRegression Equation:")

print(
    "Tip =",
    model.intercept_,
    "+",
    model.coef_[0],
    "* Total Bill"
)


# -------------------------------------------------
# Model Evaluation
# -------------------------------------------------

mse = mean_squared_error(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)


print("\n-----------------------------")
print("MODEL EVALUATION")
print("-----------------------------")

print("Mean Squared Error:", mse)

print("Mean Absolute Error:", mae)

print("R2 Score:", r2)


# -------------------------------------------------
# Actual vs Predicted
# -------------------------------------------------

plt.scatter(
    X_test,
    y_test,
    label="Actual"
)

plt.scatter(
    X_test,
    y_pred,
    label="Predicted"
)

plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.title("Actual vs Predicted Tip")

plt.legend()

plt.show()


# -------------------------------------------------
# Final Conclusion
# -------------------------------------------------

print("\n=============================")
print("CONCLUSION")
print("=============================")

if correlation.loc["total_bill", "tip"] > 0:
    print("There is a positive relationship between")
    print("Total Bill and Tip.")

    print("\nAs the Total Bill increases,")
    print("the Tip generally also increases.")

    print("\nLinear Regression is suitable for")
    print("predicting Tip based on Total Bill.")

else:
    print("There is no positive relationship between")
    print("Both models have the same accuracy.")


