import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
# Load the dataset and display 10 rows
deb = pd.read_csv(r"C:\Users\lenovo\Downloads\diabetes\diabetes.csv")
# print(deb.head(10))

# # Display the dataset information and check data types of each column
# print(deb.info())

# # Check the total number of rows and columns
# print(f"Total rows: {deb.shape[0]}, Total columns: {deb.shape[1]}")

# # Check for missing values in each column
# print(deb.isnull().sum())

# # Replace zero values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI with NaN
# # cols_to_replace = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
# # deb[cols_to_replace] = deb[cols_to_replace].replace(0, pd.NA)

# for col in ['BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'Glucose']:
#     deb.loc[deb[col] == 0, col] = pd.NA
# # Fill Missing Values of:
# # Glucose with the median   
# deb["Glucose"] = deb['Glucose'].fillna(deb['Glucose'].median())
# #BMI with the mean
# deb['BMI'] = deb['BMI'].fillna(deb['BMI'].mean(), )
# # Insulin with the median
# deb['Insulin'] = deb['Insulin'].fillna(deb['Insulin'].median())

# Detect outliers in Glucose using the IQR method
# Q1 = deb['Glucose'].quantile(0.25)
# Q3 = deb['Glucose'].quantile(0.75)
# IQR = Q3 - Q1
# lower_bound = Q1 - 1.5 * IQR
# upper_bound = Q3 + 1.5 * IQR
# outliers = deb[(deb['Glucose'] < lower_bound) | (deb['Glucose'] > upper_bound)]
# print(outliers)
#print(f"Number of outliers in Glucose: {outliers.shape[0]}")

# Remove outliers from BMI column using IQR
deb_no_outliers = []
Q1_bmi = deb['BMI'].quantile(0.25)
Q3_bmi = deb['BMI'].quantile(0.75)
IQR_bmi = Q3_bmi - Q1_bmi
lower_bound_bmi = Q1_bmi - 1.5 * IQR_bmi
upper_bound_bmi = Q3_bmi + 1.5 * IQR_bmi
deb_no_outliers = deb[(deb['BMI'] >= lower_bound_bmi) & (deb['BMI'] <= upper_bound_bmi)]
print(f"Number of rows after removing BMI outliers: {deb_no_outliers.shape[0]}")


# # Standardize all numerical features using min-max normalization
numerical_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
deb[numerical_cols] = (deb[numerical_cols] - deb[numerical_cols].min()) / (deb[numerical_cols].max() - deb[numerical_cols].min())
print(deb.head())

# Convert Outcome to categorical type
deb['Outcome'] = deb['Outcome'].astype('string')

# Encode Outcome(0 = Non diabetic, 1 = Diabetic) without encoding libraries
deb.loc[deb['Outcome'] == '0', 'Outcome'] = 'Non diabetic'
deb.loc[deb['Outcome'] == '1', 'Outcome'] = 'Diabetic'

# Create a new column BMI_Category:Underweight (<18.5), Normal(18.5-24.9), Overweight(25-29.9), Obese(>=30)
deb['BMI_Category'] = 'Obese'
deb.loc[deb['BMI'] < 30, 'BMI_Category'] = 'Overweight'
deb.loc[deb['BMI'] < 25, 'BMI_Category'] = 'Normal'
deb.loc[deb['BMI'] < 18.5, 'BMI_Category'] = 'Underweight'

deb['BMI_Category']

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

# After normalising BMI, the BMI_Category will not be accurate. So we need to create a new column with the original BMI values before normalisation.
deb['BMI_Original'] = deb['BMI'] * (deb['BMI'].max() - deb['BMI'].min()) + deb['BMI'].min()
deb['BMI_Category_Original'] = 'Obese'
