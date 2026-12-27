import pandas as pd

def create_dataframes():
    # List of lists (each inner list is a row)
    data_list = [
        ['Alice', 25, 'New York'],
        ['Bob', 30, 'Los Angeles'],
        ['Charlie', 35, 'Chicago']
    ]

    # Convert list to DataFrame
    df_list = pd.DataFrame(data_list, columns=['Name', 'Age', 'City'])
    print("DataFrame created using LIST:")
    print(df_list)

    # Separate dataset with Salary (strings converted to numeric)
    data = [
        ['Alice', 25, '50000'],
        ['Bob', 30, '60000'],
        ['Charlie', 35, '70000']
    ]
    df_list2 = pd.DataFrame(data, columns=['Name', 'Age', 'Salary'])

    # Convert Salary column to numeric (integers) and handle errors
    df_list2['Salary'] = pd.to_numeric(df_list2['Salary'], errors='coerce').astype('Int64')

    print("\nDataFrame with Salary (Salary converted to numeric):")
    print(df_list2)

    # Show examples of iloc and loc
    print("\nFirst row using iloc[0]:")
    print(df_list.iloc[0].to_dict())

    print("\nName at index 2 using loc:")
    print(df_list.loc[2, 'Name'])

    return df_list, df_list2


def main():
    create_dataframes()


if __name__ == "__main__":
    main()












