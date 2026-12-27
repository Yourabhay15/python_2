import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
S1 = pd.read_csv(r"C:\Users\lenovo\Desktop\Data Visualisation\SalesDatafor preprocessing.csv")

# S1

numeric_cols = ["Order Quantity", "Sales", "Profit", "Unit Price" ,"Shipping Cost"]

outliers = []
for col in numeric_cols:
    Q1 = S1[col].quantile(0.25)
    Q3 = S1[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers.extend(S1[(S1[col] < lower_bound) | (S1[col] > upper_bound)].index)
print(outliers)
S2 = S1.drop(set(outliers))
print(S2)

#S1.loc[S1["Order Priority"] == "Loww", "Order Priority"] = "Low"

# #Correlation analysis
# print(S1[["Shipping Cost", "Order Quantity"]].corr())
# sns.scatterplot(x=S1["Order Quantity"], y=S1["Shipping Cost"])
# plt.show()

# #MinMax normalization
# S1[numeric_cols] = (S1[numeric_cols] - S1[numeric_cols].min()) / (S1[numeric_cols].max() - S1[numeric_cols].min())
# print(S1)
# print(S1.describe())

# #Create a new varible T.cost
# S1["T.cost"] = S1["Unit Price"] * S1["Order Quantity"] + S1["Shipping Cost"]
# sns.histplot(S1["T.cost"], bins=20, kde=True)
# plt.title("Total Cost Distribution")
# plt.show()

#Changing "Not Specified" with Nan in Order Priority column 
# print(S1["Order Priority"].info())
# S1["Order Priority"] = S1["Order Priority"].replace("Not Specified", pd.NA)
# print(S1["Order Priority"].info())
# #Filling missing values in Order Priority with the mode
# S1["Order Priority"] = S1["Order Priority"].fillna(S1["Order Priority"].mode()[0])
# print(S1["Order Priority"].info())

