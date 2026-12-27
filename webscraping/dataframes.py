# ===============================
# FULL PANDAS DATAFRAME PROGRAM
# ===============================

# Step 1: Import pandas library
import pandas as pd


# ------------------------------------------------
# METHOD 1: Creating DataFrame using a LIST
# ------------------------------------------------

# List of lists (each inner list is a row)
data_list = [
    ['Alice', 25, 'New York'],
    ['Bob', 30, 'Los Angeles'],
    ['Charlie', 35, 'Chicago']
]

# Convert list to DataFrame
df_list = pd.DataFrame(data_list, columns=['Name', 'Age', 'City'])

# Display DataFrame
print("DataFrame created using LIST:")
print(df_list)


# ------------------------------------------------
# METHOD 2: Creating DataFrame using a DICTIONARY
# ------------------------------------------------

# Dictionary data (keys = columns, values = data)
data_dict = {
    'Name': ['Alice', 'Bob', 'Charlie'],
    'Age': [25, 30, 35],
    'Salary': [50000, 60000, 70000]
}

# Convert dictionary to DataFrame
df = pd.DataFrame(data_dict)

print("\nDataFrame created using DICTIONARY:")
print(df)


# ------------------------------------------------
# VIEWING DATA
# ------------------------------------------------

# First 5 rows
print("\nFirst 5 rows:")
print(df.head())

# Last 2 rows
print("\nLast 2 rows:")
print(df.tail(2))


# ------------------------------------------------
# DATAFRAME INFORMATION
# ------------------------------------------------

# Structure and data types
print("\nDataFrame Info:")
print(df.info())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())


# ------------------------------------------------
# SELECTING COLUMNS
# ------------------------------------------------

# Select single column
print("\nSingle Column (Name):")
print(df['Name'])

# Select multiple columns
print("\nMultiple Columns (Name & Age):")
print(df[['Name', 'Age']])


# ------------------------------------------------
# FILTERING ROWS
# ------------------------------------------------

# Filter rows where Age > 30
print("\nRows where Age > 30:")
print(df[df['Age'] > 30])


# ------------------------------------------------
# ADDING A NEW COLUMN
# ------------------------------------------------

# Add City column
df['City'] = ['New York', 'Chicago', 'L.A']

print("\nAfter adding City column:")
print(df)


# ------------------------------------------------
# MODIFYING AN EXISTING COLUMN
# ------------------------------------------------

# Increase Age by 1 for all rows
df['Age'] = df['Age'] + 1

print("\nAfter increasing Age by 1:")
print(df)


# ------------------------------------------------
# DROPPING A COLUMN
# ------------------------------------------------

# Remove Salary column
df.drop('Salary', axis=1, inplace=True)

print("\nAfter dropping Salary column:")
print(df)


# ------------------------------------------------
# DROPPING A ROW
# ------------------------------------------------

# Drop row with index 1 (Bob)
df.drop(1, axis=0, inplace=True)

print("\nAfter dropping row with index 1:")
print(df)


# ------------------------------------------------
# FINAL DATAFRAME
# ------------------------------------------------

print("\nFinal DataFrame:")
print(df)
