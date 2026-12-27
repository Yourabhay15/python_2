
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv(r"C:\Users\lenovo\Desktop\Data Visualisation\8d3b6596-b09e-4077-aebf-425193185a5b.csv")

df.columns = df.columns.str.strip()
df = df.drop_duplicates()

df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
df['Quantity (000 Metric Tonnes)'] = pd.to_numeric(
    df['Quantity (000 Metric Tonnes)'], errors='coerce'
)

df['Month'] = df['Month'].astype(str).str.strip()
df['OIL COMPANIES'] = df['OIL COMPANIES'].astype(str).str.strip()

df = df.dropna()

df = df[df['Quantity (000 Metric Tonnes)'] >= 0]

month_order = {
    'January': 1, 'February': 2, 'March': 3,
    'April': 4, 'May': 5, 'June': 6,
    'July': 7, 'August': 8, 'September': 9,
    'October': 10, 'November': 11, 'December': 12
}

df['Month_Number'] = df['Month'].map(month_order)

df = df.dropna(subset=['Month_Number'])

df['Month_Number'] = df['Month_Number'].astype(int)

df = df[
    ~df['OIL COMPANIES'].str.contains('TOTAL', case=False, na=False)
].copy()

df['Date'] = pd.to_datetime(
    dict(
        year=df['Year'].astype(int),
        month=df['Month_Number'],
        day=1
    )
)

df = df.sort_values('Date').reset_index(drop=True)

print("Dataset Shape:", df.shape)
print(df.head())
print(df.describe(include='all'))

plt.figure(figsize=(10, 5))
sns.histplot(df['Quantity (000 Metric Tonnes)'], kde=True)
plt.title('Distribution of Oil Production Quantity')
plt.show()

plt.figure(figsize=(12, 6))
sns.boxplot(
    data=df,
    x='OIL COMPANIES',
    y='Quantity (000 Metric Tonnes)'
)
plt.xticks(rotation=90)
plt.title('Oil Production by Company')
plt.tight_layout()
plt.show()

yearly_data = df.groupby('Year')['Quantity (000 Metric Tonnes)'].sum()

plt.figure(figsize=(12, 5))
yearly_data.plot()
plt.title('Yearly Oil Production Trend')
plt.xlabel('Year')
plt.ylabel('Total Quantity')
plt.show()

monthly_data = df.groupby('Month_Number')['Quantity (000 Metric Tonnes)'].mean()

plt.figure(figsize=(10, 5))
monthly_data.plot(kind='bar')
plt.title('Average Monthly Oil Production')
plt.xlabel('Month Number')
plt.ylabel('Average Quantity')
plt.show()

unique_dates = sorted(df['Date'].unique())

split_index = int(len(unique_dates) * 0.8)
split_date = unique_dates[split_index]

train_df = df[df['Date'] < split_date]
test_df = df[df['Date'] >= split_date]

X_train = train_df[['Year', 'Month_Number', 'OIL COMPANIES']]
X_test = test_df[['Year', 'Month_Number', 'OIL COMPANIES']]

y_train = train_df['Quantity (000 Metric Tonnes)']
y_test = test_df['Quantity (000 Metric Tonnes)']

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), ['Year', 'Month_Number']),
    ('cat', OneHotEncoder(handle_unknown='ignore'), ['OIL COMPANIES'])
])

models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    ),
    'Random Forest': RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        min_samples_split=5,
        random_state=42
    ),
    'SVR': SVR(
        kernel='rbf',
        C=100,
        epsilon=0.1,
        gamma='scale'
    )
}

trained_models = {}
predictions = {}
results = []

for name, model in models.items():

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    trained_models[name] = pipeline
    predictions[name] = y_pred

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results.append({
        'Model': name,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2 Score': r2
    })

    print("\n", name)
    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by='RMSE').reset_index(drop=True)

print("\nMODEL COMPARISON")
print(results_df)

best_model_name = results_df.iloc[0]['Model']
best_model = trained_models[best_model_name]

print("BEST MODEL:", best_model_name)

plt.figure(figsize=(12, 6))
sns.barplot(data=results_df, x='Model', y='RMSE')
plt.title('RMSE Comparison of Five ML Models')
plt.xticks(rotation=25)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
sns.barplot(data=results_df, x='Model', y='R2 Score')
plt.title('R2 Score Comparison of Five ML Models')
plt.xticks(rotation=25)
plt.tight_layout()
plt.show()

predictions_df = pd.DataFrame({
    'Actual': y_test.values
})

for name, pred in predictions.items():
    predictions_df[name] = pred

plt.figure(figsize=(12, 6))
plt.plot(y_test.values, label='Actual', linewidth=2)
plt.plot(
    predictions[best_model_name],
    label='Predicted',
    linewidth=2
)
plt.title(f'Actual vs Predicted - {best_model_name}')
plt.xlabel('Test Record')
plt.ylabel('Quantity')
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

min_value = min(y_test.min(), predictions[best_model_name].min())
max_value = max(y_test.max(), predictions[best_model_name].max())

plt.scatter(y_test, predictions[best_model_name], alpha=0.7)
plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle='--'
)

plt.xlabel('Actual Quantity')
plt.ylabel('Predicted Quantity')
plt.title(f'Actual vs Predicted Scatter - {best_model_name}')
plt.tight_layout()
plt.show()

error_data = pd.DataFrame({
    name: y_test.values - pred
    for name, pred in predictions.items()
})

plt.figure(figsize=(12, 6))
plt.boxplot(error_data.values, tick_labels=error_data.columns)
plt.xticks(rotation=25)
plt.title('Prediction Error Comparison')
plt.ylabel('Prediction Error')
plt.tight_layout()
plt.show()

last_date = df['Date'].max()
next_date = last_date + pd.DateOffset(months=1)

companies = sorted(df['OIL COMPANIES'].unique())

future_data = pd.DataFrame({
    'Year': [next_date.year] * len(companies),
    'Month_Number': [next_date.month] * len(companies),
    'OIL COMPANIES': companies
})

future_predictions = best_model.predict(future_data)

future_results = pd.DataFrame({
    'Year': future_data['Year'],
    'Month': next_date.strftime('%B'),
    'OIL COMPANIES': future_data['OIL COMPANIES'],
    'Predicted Quantity (000 Metric Tonnes)': future_predictions
})

future_results = future_results.sort_values(
    by='Predicted Quantity (000 Metric Tonnes)',
    ascending=False
)

print("\nFUTURE OIsL PRODUCTION PREDICTION")
print(future_results)
results_df.to_csv('model_comparison.csv', index=False)
predictions_df.to_csv('model_predictions.csv', index=False)
future_results.to_csv('future_oil_predictions.csv', index=False)
