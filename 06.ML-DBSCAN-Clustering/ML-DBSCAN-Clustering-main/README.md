# DBSCAN Clustering

## 📌 Overview

This project demonstrates **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)**, an unsupervised Machine Learning algorithm used to identify clusters based on the density of data points.

The practical uses a wine dataset containing different chemical properties. Since DBSCAN is an unsupervised learning algorithm, no target variable is required for clustering.

The project covers data preprocessing, feature scaling, DBSCAN clustering, noise detection, cluster visualization, Silhouette Score evaluation, and experimentation with different `eps` values.

---

# 🌱 Unsupervised Learning

**Unsupervised Learning** is a type of Machine Learning where the model learns patterns and structures from data without using a predefined target variable.

Common Unsupervised Learning techniques include:

* K-Means Clustering
* Hierarchical Clustering
* DBSCAN
* PCA

In this project, DBSCAN is used to discover groups of similar data points based on their density.

---

# 🎯 Project Objective

The main objectives of this practical are:

* Understand DBSCAN clustering
* Perform feature preprocessing
* Apply feature scaling
* Identify clusters using DBSCAN
* Understand `eps` and `min_samples`
* Identify noise and outlier points
* Visualize the generated clusters
* Evaluate clustering using Silhouette Score
* Experiment with different `eps` values

---

# 📊 Dataset

The dataset contains chemical properties of wine samples.

### Dataset Features

| Feature              | Description            |
| -------------------- | ---------------------- |
| Alcohol              | Alcohol content        |
| Malic_Acid           | Malic acid content     |
| Ash                  | Ash content            |
| Ash_Alcanity         | Ash alkalinity         |
| Magnesium            | Magnesium content      |
| Total_Phenols        | Total phenols          |
| Flavanoids           | Flavanoid content      |
| Nonflavanoid_Phenols | Nonflavanoid phenols   |
| Proanthocyanins      | Proanthocyanin content |
| Color_Intensity      | Color intensity        |
| Hue                  | Hue value              |
| OD280                | OD280/OD315 value      |
| Proline              | Proline content        |

---

# 🔄 Project Workflow

```text
Load Dataset
     ↓
Inspect Dataset
     ↓
Check Missing Values
     ↓
Select Features
     ↓
Feature Scaling
     ↓
Apply DBSCAN
     ↓
Generate Cluster Labels
     ↓
Identify Noise Points
     ↓
Visualize Clusters
     ↓
Calculate Silhouette Score
     ↓
Experiment with eps
```

---

# 🔹 What is DBSCAN?

**DBSCAN** stands for:

> Density-Based Spatial Clustering of Applications with Noise

It is a density-based clustering algorithm.

Instead of creating clusters around centroids like K-Means, DBSCAN identifies areas where data points are densely packed together.

It can also identify data points that do not belong to any dense region as **noise points**.

---

# ⚙️ Important DBSCAN Parameters

DBSCAN mainly uses two important parameters:

### 1. `eps`

`eps` defines the maximum distance between two points for them to be considered neighbors.

```python
eps = 1.5
```

A smaller `eps` can create more noise points, while a larger value can connect more points together.

---

### 2. `min_samples`

`min_samples` defines the minimum number of nearby points required to form a dense region.

```python
min_samples = 5
```

---

# 💻 DBSCAN Implementation

```python
from sklearn.cluster import DBSCAN

dbscan = DBSCAN(
    eps=1.5,
    min_samples=5
)

cluster_labels = dbscan.fit_predict(X_scaled)

print("Cluster Labels:")
print(cluster_labels)
```

---

# 🚨 Noise Points

DBSCAN represents noise points using the label:

```text
-1
```

For example:

```text
-1 → Noise
 0 → Cluster 0
 1 → Cluster 1
 2 → Cluster 2
```

Noise points are data points that do not belong to a sufficiently dense region according to the selected DBSCAN parameters.

---

# 📈 Cluster Visualization

The generated clusters were visualized using selected scaled features.

```python
plt.figure(figsize=(10, 6))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 12],
    c=cluster_labels
)

plt.xlabel("Alcohol")
plt.ylabel("Proline")
plt.title("DBSCAN Clustering")

plt.show()
```

---

# 📊 Silhouette Score

The **Silhouette Score** is used to evaluate the quality of clustering.

Its value generally ranges from:

```text
-1 to +1
```

A higher score generally indicates that clusters are better separated.

The Silhouette Score was calculated after excluding DBSCAN noise points.

```python
mask = cluster_labels != -1

if len(set(cluster_labels[mask])) > 1:

    score = silhouette_score(
        X_scaled[mask],
        cluster_labels[mask]
    )

    print("Silhouette Score:", score)

else:
    print("Silhouette Score cannot be calculated.")
```

---

# 🔬 Experimenting with Different eps Values

DBSCAN clustering can change depending on the value of `eps`.

Different values were tested to observe their effect on:

* Number of clusters
* Number of noise points

```python
eps_values = [0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0]

for eps in eps_values:

    dbscan = DBSCAN(
        eps=eps,
        min_samples=5
    )

    labels = dbscan.fit_predict(X_scaled)

    n_clusters = len(set(labels)) - (
        1 if -1 in labels else 0
    )

    n_noise = list(labels).count(-1)

    print(
        "eps =", eps,
        "| Clusters =", n_clusters,
        "| Noise =", n_noise
    )
```

---

# 🔄 K-Means vs DBSCAN

| Feature                  | K-Means                          | DBSCAN                                    |
| ------------------------ | -------------------------------- | ----------------------------------------- |
| Learning Type            | Unsupervised                     | Unsupervised                              |
| Clustering Type          | Centroid-based                   | Density-based                             |
| K Required               | Yes                              | No                                        |
| Main Parameters          | `n_clusters`                     | `eps`, `min_samples`                      |
| Noise Detection          | Not specifically designed for it | Yes                                       |
| Centroids                | Yes                              | No                                        |
| Handles Irregular Shapes | Limited                          | Can handle density-based irregular shapes |

---

# 🛠️ Technologies Used

* Python
* Pandas
* Matplotlib
* Scikit-learn
* Jupyter Notebook / Google Colab

---

# 📚 Concepts Covered

* Unsupervised Learning
* Clustering
* DBSCAN
* Density-Based Clustering
* `eps`
* `min_samples`
* Noise Points
* Feature Scaling
* StandardScaler
* Cluster Visualization
* Silhouette Score

---

# 🎓 Key Learning

Through this practical, I learned how DBSCAN can discover clusters based on the density of data points.

I also learned:

* Why feature scaling is important for distance-based clustering
* How `eps` controls the neighborhood radius
* How `min_samples` controls the minimum density
* How DBSCAN identifies noise points
* How to evaluate clustering using Silhouette Score
* How changing `eps` can affect clustering results
* The difference between K-Means and DBSCAN

---

# 📌 Conclusion

This project demonstrates **DBSCAN clustering** using wine chemical properties.

DBSCAN provides a different approach to clustering compared with K-Means because it focuses on **data density** rather than cluster centroids. It can also identify points that do not belong to dense regions as noise.

This practical builds a foundation for further Unsupervised Learning techniques such as **PCA and other clustering algorithms**.

---
