#Q1 . You are working as a data scientist for a luxury jewelry retailer. 
#Your task is to analyze the physical characteristics of a diamond(like caret, depth, and table) affect its price. Use built in diamonds dataset from seaborn library to perform the following tasks:

# 1.Perform exploratory data analysis (EDA) on the dataset and mention the findings using various visualizations methods such as histograms, box plots, and scatter plots.
import seaborn as sns
import matplotlib.pyplot as plt
# Load the diamonds dataset
diamonds = sns.load_dataset('diamonds')
# Heatmap to show correlation between features
numeric_diamonds = diamonds.select_dtypes(include='number')
sns.heatmap(numeric_diamonds.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# EDA: Histograms
sns.histplot(diamonds['carat'], bins=30, kde=True)  
plt.title('Distribution of Carat')  
plt.xlabel('Carat')
plt.ylabel('Frequency')
plt.show()
sns.histplot(diamonds['depth'], bins=30, kde=True)
plt.title('Distribution of Depth')
plt.xlabel('Depth')
plt.ylabel('Frequency')
plt.show()  
sns.histplot(diamonds['table'], bins=30, kde=True)
plt.title('Distribution of Table')  
plt.xlabel('Table')
plt.ylabel('Frequency')