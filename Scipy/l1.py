import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import scipy.stats as stats

# Generate sample data
np.random.seed(38)
data = np.random.laplace(loc=50, scale=10, size=100)
print(data)
# 1. Descriptive Statistics
print("\n Descriptive Statistics: ")
df = pd.DataFrame(data, columns=['Scores'])
print(df.describe())


print("\n Skewness: ", df['Scores'].skew()) 
# Measure of asymmetry (0 is symmetric, >0 is right-skewed, <0 is left-skewed)
# Positive skewness indicates a longer tail on the right side of the distribution.
# Negative skewness indicates a longer tail on the left side of the distribution.

sns.histplot(df['Scores'], kde=True)
plt.show()
print("\n Kurtosis: ", df['Scores'].kurt())
# Measure of tail heaviness (3 is normal, >3 is heavy-tailed, <3 is light-tailed)
# High kurtosis indicates more outliers and heavier tails, while low kurtosis indicates fewer out
sns.histplot(x=df['Scores']) 
plt.show()
