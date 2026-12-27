import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
# Sample dataset
data = {
    'Milk' : [0, 1, 1, 1, 0],
    'Bread' : [1, 0, 1, 1, 1],
    'Butter' : [1, 0, 1, 1, 0],
    'Yogurt' : [0, 1, 0, 1, 1],
    'Cheese' : [1, 0, 0, 0, 1],
    'Juice' : [0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)
print(df)
frequent_itemsets = apriori(df, min_support=0.4, use_colnames=True)
print("Frequent Itemsets:\n", frequent_itemsets)
#Association rules 
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.6)
print("Association Rules:\n", rules)
