# Module 5: Dimensionality Reduction - Knowledge Summary

## Overview
Module 5 focuses on **Dimensionality Reduction** techniques in unsupervised machine learning. This module covers various methods to reduce the number of features while preserving important information, enabling better visualization and analysis of high-dimensional data.

## Key Learning Objectives
- Understand different types of dimensionality reduction techniques
- Apply Principal Component Analysis (PCA) effectively
- Implement Kernel PCA for non-linear data
- Use Multi-Dimensional Scaling (MDS) for distance preservation
- Compare different dimensionality reduction methods

---

## 1. Principal Component Analysis (PCA)

### 1.1 What is PCA?
PCA is a linear dimensionality reduction technique that finds the directions (principal components) of maximum variance in the data.

**Key Concepts:**
- **Principal Components**: Orthogonal directions of maximum variance
- **Explained Variance**: Amount of variance captured by each component
- **Eigenvalues**: Measure of variance along each principal component
- **Eigenvectors**: Direction of each principal component

### 1.2 Mathematical Foundation
```
Covariance Matrix: C = (1/n) * X^T * X
Eigenvalue Decomposition: C = V * Λ * V^T
Principal Components: PC = X * V
```

### 1.3 PCA Implementation Steps
1. **Standardize the data** (mean=0, std=1)
2. **Calculate covariance matrix**
3. **Find eigenvalues and eigenvectors**
4. **Select top k components**
5. **Transform data to new space**

### 1.4 Advantages and Limitations
**Advantages:**
- Reduces dimensionality while preserving maximum variance
- Removes correlation between features
- Fast and computationally efficient
- Works well with linear relationships

**Limitations:**
- Assumes linear relationships
- Sensitive to scaling
- May lose important non-linear patterns
- Difficult to interpret transformed features

---

## 2. Kernel Principal Component Analysis (Kernel PCA)

### 2.1 What is Kernel PCA?
Kernel PCA extends PCA to handle non-linear relationships by mapping data to higher-dimensional space using kernel functions.

### 2.2 Kernel Functions
**RBF (Radial Basis Function) Kernel:**
```
K(x, x') = exp(-γ||x - x'||²)
```

**Polynomial Kernel:**
```
K(x, x') = (x^T * x' + c)^d
```

### 2.3 Kernel PCA Process
1. **Choose appropriate kernel function**
2. **Compute kernel matrix K**
3. **Center the kernel matrix**
4. **Find eigenvalues and eigenvectors of K**
5. **Project data onto principal components**

### 2.4 Advantages over Regular PCA
- Handles non-linear relationships
- Can separate non-linearly separable data
- More flexible for complex datasets
- Better performance on certain data types

### 2.5 Limitations
- Computationally expensive (O(n²))
- Memory intensive for large datasets
- Requires careful parameter tuning
- Approximate reconstruction (not exact)

---

## 3. Multi-Dimensional Scaling (MDS)

### 3.1 What is MDS?
MDS is a technique that preserves pairwise distances between data points when projecting to lower dimensions.

### 3.2 Types of MDS

#### 3.2.1 Metric MDS
- Preserves exact distances
- Minimizes stress function:
```
Stress = √(Σ(d_ij - ||z_i - z_j||)²)
```

#### 3.2.2 Non-Metric MDS
- Preserves order of distances
- Uses monotonic transformation
- Better for ordinal data

### 3.3 MDS Applications
- **Geographic mapping**: Reconstructing city positions from distances
- **Market research**: Visualizing product similarities
- **Psychology**: Understanding perceptual relationships
- **Biology**: Phylogenetic tree construction

### 3.4 Distance Metrics
- **Euclidean**: Standard geometric distance
- **Manhattan (Cityblock)**: Sum of absolute differences
- **Cosine**: Angle between vectors
- **Chebyshev**: Maximum coordinate difference
- **Canberra**: Weighted version of Manhattan distance

---

## 4. t-Distributed Stochastic Neighbor Embedding (t-SNE)

### 4.1 What is t-SNE?
t-SNE is a non-linear dimensionality reduction technique that focuses on preserving local neighborhood structure.

### 4.2 Key Features
- **Probabilistic approach**: Uses probability distributions
- **Local structure preservation**: Maintains neighborhood relationships
- **Non-linear mapping**: Handles complex data structures
- **Good for visualization**: Produces interpretable 2D/3D plots

### 4.3 Advantages
- Excellent for data visualization
- Preserves local structure well
- Works well with high-dimensional data
- Good for clustering visualization

### 4.4 Limitations
- Computationally expensive
- Non-deterministic results
- Cannot preserve global structure
- Sensitive to hyperparameters

---

## 5. Practical Applications

### 5.1 Data Preprocessing
- **Feature reduction**: Reduce computational complexity
- **Noise reduction**: Remove less important features
- **Visualization**: Create 2D/3D plots of high-dimensional data

### 5.2 Machine Learning Pipeline
- **Preprocessing step**: Reduce features before classification
- **Dimensionality reduction**: Improve model performance
- **Feature engineering**: Create new meaningful features

### 5.3 Real-World Examples
- **Image processing**: Reduce pixel dimensions
- **Text analysis**: Reduce word vector dimensions
- **Genomics**: Analyze gene expression data
- **Finance**: Risk analysis and portfolio optimization

---

## 6. Comparison of Methods

| Method | Type | Preserves | Best For | Computational Cost |
|--------|------|-----------|----------|-------------------|
| PCA | Linear | Global variance | Linear data | Low |
| Kernel PCA | Non-linear | Non-linear patterns | Complex data | High |
| MDS | Distance-based | Pairwise distances | Distance matrices | Medium |
| t-SNE | Probabilistic | Local structure | Visualization | High |

---

## 7. Implementation Guidelines

### 7.1 Data Preprocessing
1. **Handle missing values**
2. **Standardize features** (for PCA)
3. **Choose appropriate distance metrics** (for MDS)
4. **Scale data** (for Kernel PCA)

### 7.2 Parameter Selection
- **PCA**: Number of components (explained variance threshold)
- **Kernel PCA**: Kernel type, gamma parameter, number of components
- **MDS**: Distance metric, number of components
- **t-SNE**: Perplexity, learning rate, number of iterations

### 7.3 Evaluation Metrics
- **Explained variance ratio** (PCA)
- **Stress value** (MDS)
- **Reconstruction error** (Kernel PCA)
- **Visual inspection** (t-SNE)

---

## 8. Code Examples Summary

### 8.1 PCA Implementation
```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Check explained variance
print(pca.explained_variance_ratio_)
```

### 8.2 Kernel PCA Implementation
```python
from sklearn.decomposition import KernelPCA

# Apply Kernel PCA
kpca = KernelPCA(n_components=2, kernel='rbf', gamma=0.1)
X_kpca = kpca.fit_transform(X)
```

### 8.3 MDS Implementation
```python
from sklearn.manifold import MDS

# Metric MDS
mds = MDS(n_components=2, dissimilarity='precomputed')
X_mds = mds.fit_transform(distance_matrix)

# Non-metric MDS
mds_nonmetric = MDS(n_components=2, metric=False)
X_mds_nm = mds_nonmetric.fit_transform(distance_matrix)
```

### 8.4 t-SNE Implementation
```python
from sklearn.manifold import TSNE

# Apply t-SNE
tsne = TSNE(n_components=2, random_state=42)
X_tsne = tsne.fit_transform(X)
```

---

## 9. Best Practices

### 9.1 Method Selection
- **Use PCA** for linear data and when interpretability is important
- **Use Kernel PCA** for non-linear data with clear patterns
- **Use MDS** when you have distance/similarity matrices
- **Use t-SNE** for visualization and exploration

### 9.2 Parameter Tuning
- **Start with default parameters**
- **Use cross-validation** for parameter selection
- **Visualize results** to assess quality
- **Compare multiple methods** for the same dataset

### 9.3 Common Pitfalls
- **Not standardizing data** before PCA
- **Choosing wrong kernel** for Kernel PCA
- **Using inappropriate distance metrics** for MDS
- **Over-interpreting t-SNE** results

---

## 10. Conclusion

Dimensionality reduction is a crucial technique in unsupervised machine learning that helps:
- **Reduce computational complexity**
- **Improve data visualization**
- **Remove noise and redundancy**
- **Enable better analysis** of high-dimensional data

The choice of method depends on:
- **Data characteristics** (linear vs non-linear)
- **Available information** (raw data vs distances)
- **Purpose** (visualization vs feature reduction)
- **Computational resources**

Understanding these techniques and their appropriate applications is essential for effective data analysis and machine learning workflows.

---

## References
- [IBM Unsupervised Machine Learning Course](https://www.coursera.org/learn/ibm-unsupervised-machine-learning/home/module/5)
- Scikit-learn Documentation
- "Pattern Recognition and Machine Learning" by Christopher Bishop
- "The Elements of Statistical Learning" by Hastie, Tibshirani, and Friedman
