# import pandas as pd 
# import matplotlib.pyplot as plt
# from sklearn.cluster import KMeans

# data = {
#     'X': [1, 2, 3, 8, 9, 10, 1.5, 2.5, 8.5, 9.2],
#     'Y': [1, 2, 1, 8, 9, 8, 1.2, 1.8, 8.2, 9.1]
# }
# df = pd.DataFrame(data)
# X = df[['X', 'Y']]
# wcss = []
# for k in range(1, 8):
#     kmeans = KMeans(n_clusters=k, random_state=0)
#     kmeans.fit(X)
#     wcss.append(kmeans.inertia_)

# plt.plot(range(1, 8), wcss, marker='o')
# plt.title('Elbow Method')
# plt.xlabel('Number of clusters')
# plt.ylabel('WCSS')
# plt.grid(True)
# plt.show()

#elbow method using iris dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

df = load_iris(as_frame=True)
df = df.frame
print(df.head())
print(df.info())
X = df[['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']]
wcss = []
for k in range(1, 8):
    kmeans = KMeans(n_clusters=k, random_state=0)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 8), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.grid(True)
plt.show()
