# Q1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
data = {
        'LungCap' : [6.475, 10.125, 9.55, 11.125, 4.8],
        'Age' : [6, 18, 16, np.nan, 5],
        'Height' : [62.1, 74.7, 69.7, 71, 56.9],
        'Smoke' : [np.nan, "yes", "no", "no", "no"],
        'Gender' : ["male", "female", np.nan, "male", "male"],
        "Caesarean" : ["no", "no", "yes", "no", "no"]
}
lungcap = pd.DataFrame(data)
lungcap['Age'] = lungcap['Age'].fillna(lungcap['Age'].mean())
lungcap['LungCap'] = lungcap['LungCap'].fillna(lungcap['LungCap'].mean())
lungcap['Smoke'] = lungcap['Smoke'].fillna(lungcap['Smoke'].mode()[0])
lungcap['Gender'] = lungcap['Gender'].fillna(lungcap['Gender'].mode()[0])

print(lungcap)
plt.figure(figsize=(6,4))
sns.scatterplot(x='Age', y='LungCap', data=lungcap)
plt.title("Effect of Age on Lung Capacity")
plt.xlabel("Age")
plt.ylabel("Lung Capacity")
plt.show()

