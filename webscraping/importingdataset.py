# import pandas as pd 
# # -------------------------------
# df_csv = pd.read_csv(r'C:\Users\lenovo\Desktop\texttoimage\salesdataset.csv')
# # print("\nDataFrame info:")
# # print(df_csv.info())
# # print('\nSummary Statistics:', df_csv.describe())
# print("\nMinimum Sales Value:")
# print(df_csv['Sales'].min())

import pandas as pd 
# import dtale

# Configure pandas display options
pd.set_option('display.max_rows', 200)
pd.set_option('display.max_columns', 50)

# Load the CSV file
df_csv = pd.read_csv('salesdataset.csv')

# Find maximum sales amount
max_sales = df_csv['Sales_Amt'].max()
print(f'Maximum sales value: {max_sales}')

# Get row(s) with maximum sales
retval = df_csv[df_csv['Sales_Amt'] == max_sales]
print("\nRow with maximum sales:")
print(retval)

# Display all data
print("\nAll Sales Data:")
print(df_csv)

# Display data in dtale dashboard
print("\nOpening dtale dashboard...")
# d = dtale.show(df_csv)
# d.open_browser()
#Fetch only the details of the Finance Department
dt_f = df_csv[(df_csv['Department'] == 'Finance') & (df_csv['Sales_Amt'] > 1000)]
print("\nFinance Department Data:")
print(dt_f)       
#Fetch specific colums for Finance department with sales amount greater than 1000 (Employee Name and Country)\ using loc
d_specific = df_csv.loc[(df_csv['Department'] == 'Finance') & (df_csv['Sales_Amt'] > 1000), ['Employee Name', 'Country']]
print("\nSpecific columns for Finance Department with Sales Amount > 1000:")