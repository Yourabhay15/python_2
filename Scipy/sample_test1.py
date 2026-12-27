import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
# Significance level
alpha = 0.05
# One - sample t-test
sample_data = [12, 15, 14, 10, 13, 14, 15, 16, 14, 13]
population_mean = 13
t_stat, p_value_one = stats.ttest_1samp(sample_data, population_mean)
print(f"One-sample t-test: t-statistic = {t_stat:.4f}")
print(f"P-value = {p_value_one:.4f}")

if p_value_one < alpha:
    print("Reject the null hypothesis.")
else:    
    print("Fail to reject the null hypothesis.")

# Two - sample t-test
group1 = [23, 21, 19, 24, 25]
group2 = [27, 29, 26, 30, 28]

t_stat, p_value_two = stats.ttest_ind(group1, group2)
print(f"\nTwo-sample t-test: t-statistic = {t_stat:.4f}")
print(f"P-value = {p_value_two:.4f}")

if p_value_two < alpha:
    print("Reject the null hypothesis.")
else:
    print("Fail to reject the null hypothesis.")

#Probability Distribution

#uniform distribution
data_uniform = np.random.uniform(low=0, high=1, size=1000)
sns.histplot(data_uniform, bins=30, kde=True)
plt.title('Uniform Distribution')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.show()

#normal distribution
data_normal = np.random.normal(loc=0, scale=1, size=1000)

sns.histplot(data_normal, bins=30, kde=True)
plt.title('Normal Distribution')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.show()