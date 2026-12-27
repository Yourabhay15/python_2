import numpy as np
from scipy import stats
# Rows: {CS, Non-CS}
# Columns: {Python, Java, C++}
observed = np.array([
    [30, 10, 10],
    [10, 20, 20]
])
# chi-square test
chi2_stat, p, dof, expected = chi2_contingency(observed)
print("Chi-Square Test of Independence")
print("--------------------------------")
print(f"Chi-Square Statistic: {chi2_stat:.4f}")  
print(f"Degrees of Freedom: {dof}")
print(f"P-value: {p:.4f}")
print("\nExpected Frequencies:")
print(expected)
print(expected)
alpha = 0.05
if p < alpha:
    print("\nReject the null hypothesis: There is a significant association between Major and Language")
else:
    print("\nFail to reject the null hypothesis: No significant association between Major and Language")


# Shapiro-Wilk Test for Normality
from scipy.stats import shapiro
data = [12.1, 13.4,  13.8, 14.0, 13.9, 13.3, 12.9, 13.7, 13.5, 14.1]
stat, p = shapiro(data)
print("Shapiro-Wilk Test for Normality")
print("-----------------------------")
print(f"Test Statistic: {stat:.4f}")
print(f"P-value: {p:.4f}")
alpha = 0.05
if p > alpha:
    print("Fail to reject the null hypothesis: Data is normally distributed.")
else:    
    print("Reject the null hypothesis: Data is not normally distributed.")

# A/B Testing Example
#=========================
# A/B Testing is a statical method used to compare two groups (A and B) to determine if there is a significant difference between them.
# For example, we want to test if a new website design (B) leads to higher conversion rates compared to the current design (A).

print("\nA/B Testing Example")
group_A = np.random.binomial(n=1, p=0.10, size=1000)  # 10% conversion rate
group_B = np.random.binomial(n=1, p=0.13, size=1000)  # 10% conversion rate
t_stat, p_value = stats.ttest_ind(group_A, group_B)
print(f"A/B T-statistic: {t_stat:.4f}, p-value: {p_value:.4f}")
if p_value < alpha:
    print("Reject the null hypothesis: New design (B) has a significantly different conversion rate.")
else:
    print("Fail to reject the null hypothesis: No significant difference in conversion rates between designs.")