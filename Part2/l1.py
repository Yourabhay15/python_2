import pandas as pd
import numpy as np 
import seaborn as sns

df =  pd.read_csv(r"C:\Users\lenovo\Desktop\Data Visualisation\SalesDatafor preprocessing(maneet kaur) (1).csv")
print(df.head())
print(df.info())
print(df.describe())
print(df.isna().sum())

#handling missing values
#df["Order Priority"] = df["Order Priority"].fillna(df["Order Priority"].mode()[0])
#df["Sales"] = df["Sales"].fillna(df["Sales"].mean())
#df["Ship Mode"] = df["Ship Mode"].fillna(df["Ship Mode"].mode()[0])
#df["Profit"] = df["Profit"].fillna(df["Profit"].mean())
#df["Unit Price"] = df["Unit Price"].fillna(df["Unit Price"].mode()[0])
#df["Customer Name"] = df["Customer Name"].fillna(df["Customer Name"].mode()[0])
#print(df.isna().sum())

for col in ["Sales", "Profit", "Unit Price"]:
    df[col] = df[col].fillna(np.random.uniform(df[col].min(), df[col].max()))


for col in ["Order Priority", "Ship Mode", "Customer Name"]:
        df[col] = df[col].fillna(np.random.choice(df[col].dropna().unique()))
        
print(df.isna().sum())

# Checking spelling mistakes in categorical columns using visualization

import matplotlib.pyplot as plt

x = df["Order Priority"].value_counts()

plt.figure(figsize=(8, 5))
plt.bar(x.index, x.values)

plt.xlabel("Order Priority")
plt.ylabel("Count")
plt.title("Order Priority Distribution")
plt.xticks(rotation=45)
plt.show()
#fix
df.loc[df["Order Priority"] == "Loww", "Order Priority"] = "Low"
#show
x = df["Order Priority"].value_counts()

plt.figure(figsize=(8, 5))
plt.bar(x.index, x.values)

plt.xlabel("Order Priority")
plt.ylabel("Count")
plt.title("Order Priority Distribution")
plt.xticks(rotation=45)
plt.show()
# Checking the correlation between two numerical variables

plt.figure(figsize=(8, 5))
plt.scatter(df["Sales"], df["Profit"])

plt.xlabel("Sales")
plt.ylabel("Profit")
plt.title("Correlation between Sales and Profit")
plt.show()

#Heatmap for correlation matrix order quantity and shipping cost
plt.figure(figsize=(8, 5))
plot = sns.heatmap(df[["Order Quantity", "Shipping Cost"]].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation between Order Quantity and Shipping Cost")
plt.show()

correlation = df[["Order Quantity", "Shipping Cost"]].corr().iloc[0, 1]
print("Correlation between Order Quantity and Shipping Cost:", correlation)

# Correlation coefficient
correlation = df["Sales"].corr(df["Profit"])
print("Correlation between Sales and Profit:", correlation)

#Outliers 
numeric_cols = ["Order Quantity", "Sales", "Profit", "Unit Price" ,"Shipping Cost"]

outliers = []
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers.extend(df[(df[col] < lower_bound) | (df[col] > upper_bound)].index)
print(outliers)
S2 = df.drop(set(outliers))
print(S2)

#checking whether there are not specified values in Order Priority column
print(df["Order Priority"].value_counts())

#Handle 'Not Specified' in Order Priority column   
df["Order Priority"] = df["Order Priority"].replace("Not Specified", pd.NA)
df["Order Priority"] = df["Order Priority"].fillna(df["Order Priority"].mode()[0])
print(df["Order Priority"].info())

#checking whether there are other columns with similar not specified values
for col in df.columns:
        print(f"Column: {col}")
        print(df[col].value_counts())
        print() 

#Min max Normalization
min_val = df[numeric_cols].min()
max_val = df[numeric_cols].max()

df[numeric_cols] = (df[numeric_cols] - min_val) / (max_val - min_val)
print(df.head())