# Module 1 – GMM Lab Key Visualizations Explained

## Overview
This document highlights two critical visualizations from the GMM lab that illustrate core concepts: soft clustering probabilities and covariance shape effects.

---

## Image 1: Soft Clustering Probabilities (predict_proba)

![GMM predict_proba visualization](output1.png)

### What This Shows
- **Top plot**: Univariate Gaussian mixture PDF with 3 components (means at x=2, 5, 8).
- **Bottom plot**: Soft clustering probabilities p(cluster|x) for each cluster (3 colored curves).
- **Black markers**: Example point at x=2 showing probability ≈ 1.0 for cluster 1 (peak of first Gaussian).

### Key Insights
- **Soft vs Hard**: Unlike K-Means, GMM assigns probabilistic membership rather than binary labels.
- **Peak behavior**: At the center of a Gaussian component, membership probability approaches 1.0 for that cluster.
- **Overlap regions**: Where Gaussians overlap, probabilities are distributed across multiple clusters.
- **Business value**: Enables ranking customers by purchase likelihood (e.g., 90% vs 75% confidence) for targeted actions.

### Code Context
```python
GMM = GaussianMixture(n_components=3, random_state=10)
GMM.fit(X1_sorted)
prob_X1 = GMM.predict_proba(X1_sorted)
# Plot probability curves for each cluster
```

---

## Image 2: Covariance Type Effects on Cluster Shapes

![GMM covariance types comparison](output2.png)

### What This Shows
- **Left**: `covariance_type='full'` - each component has its own general covariance matrix (flexible ellipses).
- **Right**: `covariance_type='tied'` - all components share the same covariance matrix (same ellipse shape/orientation).

### Key Insights
- **Shape flexibility**: 'full' allows different ellipse orientations and aspect ratios per cluster.
- **Model complexity**: 'full' has more parameters but can capture complex cluster geometries.
- **Regularization**: 'tied' reduces overfitting and can be more stable when data is limited.
- **Visual validation**: Ellipses should align with actual data distribution; 'full' often fits better for synthetic mixtures.

### Code Context
```python
# Full covariance (default)
plot_gmm(GaussianMixture(n_components=3, covariance_type='full', random_state=0), X4)

# Tied covariance
plot_gmm(GaussianMixture(n_components=3, covariance_type='tied', random_state=0), X4)
```

---

## Practical Applications

### When to Use Soft Probabilities
- **Customer segmentation**: Rank customers by likelihood of high-value purchases.
- **Anomaly detection**: Low probability across all clusters indicates outliers.
- **Recommendation systems**: Use probabilities to weight recommendations.

### Choosing Covariance Type
- **'full'**: When clusters have different shapes/orientations (most flexible).
- **'tied'**: When clusters have similar shapes but different sizes/positions.
- **'diag'**: When clusters are axis-aligned ellipses.
- **'spherical'**: When clusters are roughly circular (similar to K-Means).

---

## Technical Notes
- Both visualizations use the same synthetic 2D Gaussian mixture data with 3 components.
- The `plot_gmm` helper function draws ellipses scaled by component weights for visual clarity.
- Soft clustering probabilities sum to 1.0 for each data point across all clusters.
