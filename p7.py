import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix

# Load data
data = load_breast_cancer()
X = data.data
y = data.target

# Scaling and clustering
X = StandardScaler().fit_transform(X)
k = KMeans(n_clusters=2, random_state=42, n_init=10)
labels = k.fit_predict(X)

# PCA
p = PCA(n_components=2).fit_transform(X)
df = pd.DataFrame(p, columns=['PCA1', 'PCA2'])
df['Cluster'] = labels
df['True Label'] = y

# Graphs
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
sns.scatterplot(data=df, x='PCA1', y='PCA2', hue='Cluster')
plt.title("K-Means Clustering")

plt.subplot(1, 2, 2)
sns.scatterplot(data=df, x='PCA1', y='PCA2', hue='True Label')
plt.title("Actual Labels")
plt.show()

# Accuracy and confusion matrix
acc = max(accuracy_score(y, labels),
          accuracy_score(y, 1-labels))

print("Clustering Accuracy (best match):", f"{acc:.4f}")
print("Confusion Matrix:")
print(confusion_matrix(y, labels))
