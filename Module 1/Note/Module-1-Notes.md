# Module 1 – Introduction to Unsupervised Learning (Detailed Notes)

Source: IBM Unsupervised Machine Learning, Module 1 [Course home](https://www.coursera.org/learn/ibm-unsupervised-machine-learning/home/module/1)

## What is Unsupervised Learning?
- Learn patterns from unlabeled data; discover structure without target labels.
- Core tasks:
  - Clustering: group similar samples (e.g., customer segmentation, anomaly detection, recommendation pre-clustering).
  - Density modeling: estimate data distribution (e.g., GMM).
  - Representation learning/dimensionality reduction (teased here; covered later): PCA, t‑SNE, UMAP.

## Clustering at a Glance
- Goal: partition data into K clusters such that samples within a cluster are more similar to each other than to others.
- Similarity typically measured with distance (e.g., Euclidean) or probabilistic similarity.
- Two popular approaches introduced in Module 1:
  - K‑Means (hard clustering, centroid-based)
  - Gaussian Mixture Models (GMM, soft/probabilistic clustering via EM)

---

## K‑Means Clustering

### Intuition
- Represent each cluster by its centroid (mean vector).
- Alternate between assigning each point to the nearest centroid and recomputing centroids as the mean of assigned points until convergence.

### Algorithm (Lloyd’s algorithm)
1) Initialize K centroids (random or k‑means++).
2) Assignment step: assign each sample x to cluster c(x) = argmin_j ||x − μ_j||².
3) Update step: μ_j = mean of all points assigned to cluster j.
4) Repeat 2–3 until assignments stop changing or max iterations reached.

### Objective
- Minimize within-cluster sum of squares (WCSS), also called inertia:
  J = Σ_j Σ_{x in C_j} ||x − μ_j||²

### Key Parameters (sklearn.cluster.KMeans)
- n_clusters (K): number of clusters.
- init: 'k-means++' (default) or 'random'.
- n_init: independent initializations (higher increases robustness).
- max_iter, tol, random_state.

### Strengths
- Simple, fast (O(n·k·d·iter)), scales to large datasets.
- Works well for roughly spherical, similarly sized clusters.

### Limitations
- Requires K in advance; sensitive to initialization/outliers/feature scaling.
- Assumes Euclidean geometry; struggles with non-spherical clusters and varying densities.

### Choosing K
- Elbow method: plot inertia vs K, choose the “elbow” where marginal gain sharply decreases.
- Silhouette score: mean silhouette over samples (closer to 1 is better). Helpful when elbow is ambiguous.

### Practical Tips
- Scale features (StandardScaler) when magnitudes differ.
- Use k‑means++ init and larger n_init (e.g., 10–20) for stability.
- Remove or cap extreme outliers; consider robust scaling.
- Try different K and validate with silhouette, downstream task, or domain constraints.

### Common Usage (Python)
```python
from sklearn.cluster import KMeans
km = KMeans(n_clusters=K, n_init=10, random_state=42)
km.fit(X)
labels = km.labels_
centroids = km.cluster_centers_
inertia = km.inertia_
```

### Application Example: Image Quantization
- Treat each pixel as a point in RGB space; cluster into K colors; replace each pixel by its cluster center to compress colors while preserving structure.

---

## Gaussian Mixture Models (GMM)

### Intuition
- Model data as a weighted mixture of K Gaussian components with parameters (π_k, μ_k, Σ_k).
- Soft clustering: provides p(cluster | x) for each sample (probabilistic membership), unlike K‑Means’ hard assignments.

### Probability Model
- p(x) = Σ_k π_k · 𝒩(x | μ_k, Σ_k), with Σ_k π_k = 1.
- Covariance type choices affect cluster shape flexibility:
  - 'full': each component has its own full covariance matrix (most flexible).
  - 'tied': all components share one covariance matrix.
  - 'diag': diagonal covariances (axis-aligned ellipses).
  - 'spherical': single variance per component (spherical clusters).

### Learning via EM (Expectation–Maximization)
1) Initialize parameters (π, μ, Σ).
2) E-step: compute responsibilities γ_{nk} = p(k | x_n) using current params.
3) M-step: update π_k, μ_k, Σ_k to maximize expected complete-data log-likelihood given γ.
4) Iterate until convergence.

### Strengths
- Soft assignments with membership probabilities (useful for ranking, risk/propensity, and tailored actions by confidence).
- Flexible cluster shapes via covariance modeling.

### Limitations
- More computationally expensive than K‑Means.
- Sensitive to initialization; may converge to local optima.
- Full covariance can be ill-conditioned; regularization sometimes needed.

### Model Selection for K
- Compare K with information criteria (BIC/AIC) or cross-validated likelihood.

### Practical Tips
- Standardize features.
- Start from multiple initializations; consider using K‑Means means as μ init.
- Choose covariance_type based on data shape and stability.

### Common Usage (Python)
```python
from sklearn.mixture import GaussianMixture
G = GaussianMixture(n_components=K, covariance_type='full', random_state=42)
G.fit(X)
labels = G.predict(X)                 # hard labels
probas = G.predict_proba(X)           # membership probabilities
means = G.means_
covars = G.covariances_
```

### Application Example: Image Segmentation
- Cluster RGB pixels with GMM to segment by color distribution; soft probabilities can inform post-processing or uncertainty handling.

---

## K‑Means vs GMM (Module 1 Perspective)
- Assignment: K‑Means hard vs GMM soft (probabilities).
- Geometry: K‑Means uses Euclidean distance to centroids; GMM learns covariance, capturing ellipses and correlations.
- Speed: K‑Means is typically faster; GMM is more expressive but costlier.
- When to prefer GMM: when probabilistic membership matters, clusters are elliptical/overlapping, or you need likelihood-based model selection.

---

## Evaluation and Diagnostics
- Inertia (K‑Means): internal objective; decreases with K; use elbow.
- Silhouette score: cohesion vs separation; works for any clustering with a distance metric.
- Visual diagnostics: scatter plots (2D/3D), PCA projections, color segmentation previews for images.

---

## Typical Module 1 Workflows

### Customer Segmentation with K‑Means
1) Load and inspect data (e.g., income, spending score).
2) Visualize distributions and relationships.
3) Select features; scale.
4) Fit K‑Means (try K in a range); use elbow/silhouette.
5) Interpret clusters and label segments (e.g., high income–low spenders).

### Image Segmentation (K‑Means or GMM)
1) Load image; reshape to (num_pixels, channels).
2) Fit model (K‑Means or GMM) for chosen K.
3) Replace pixels by cluster center (K‑Means) or component mean (GMM).
4) Reshape to image; preview and compare Ks.

---

## Pitfalls and Best Practices
- Always scale features when magnitudes differ.
- Randomness matters; use sufficient n_init (K‑Means) and multiple runs (GMM).
- Beware outliers; consider robust scaling or trimming.
- Don’t overfit K; validate with silhouette/BIC and business constraints.
- For images: converting to a perceptual space (e.g., Lab) can improve color clustering over raw RGB.

---

## Glossary
- Inertia (WCSS): sum of squared distances to assigned centroid.
- Silhouette coefficient: (b − a) / max(a, b) where a is intra-cluster distance, b is nearest-cluster distance.
- Responsibility (γ_{nk}): probability that sample n belongs to component k in GMM.
- Covariance types: full/tied/diag/spherical; control component shape assumptions.

---

## Quick Reference (scikit-learn)
- K‑Means: `sklearn.cluster.KMeans`
  - Attributes: `labels_`, `cluster_centers_`, `inertia_`
- GMM: `sklearn.mixture.GaussianMixture`
  - Attributes: `means_`, `covariances_`, `weights_`
  - Methods: `fit`, `predict`, `predict_proba`, `score`, `bic`, `aic`

---

## Further Reading
- IBM Unsupervised ML – Module 1 overview and labs: [Module 1 on Coursera](https://www.coursera.org/learn/ibm-unsupervised-machine-learning/home/module/1)

---

## Additional Details

### Elbow Method (Step-by-step)
1) Choose a range of K (e.g., 1…10).
2) Fit K‑Means for each K and record `inertia_`.
3) Plot inertia vs. K; pick the elbow where marginal decrease flattens.

```python
Ks = range(1, 11)
inertias = []
for k in Ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertias.append(km.inertia_)
plt.plot(Ks, inertias, marker='o');
```

### Silhouette Score (Formula + Code)
- For sample i:
  - a(i): mean distance to points in the same cluster
  - b(i): minimum mean distance to points in the nearest other cluster
- Silhouette: s(i) = (b(i) − a(i)) / max(a(i), b(i)) ∈ [−1, 1]

```python
from sklearn.metrics import silhouette_score
labels = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(X)
score = silhouette_score(X, labels)
```

### Model Selection for GMM with BIC/AIC
- AIC = 2p − 2 ln L
- BIC = p ln N − 2 ln L
  - p: number of free parameters; N: number of samples; L: maximized likelihood
- Prefer lower AIC/BIC. BIC penalizes complexity more than AIC.

```python
from sklearn.mixture import GaussianMixture
Ks = range(1, 11)
bics, aics = [], []
for k in Ks:
    G = GaussianMixture(n_components=k, covariance_type='full', random_state=42).fit(X)
    bics.append(G.bic(X))
    aics.append(G.aic(X))
```

### k‑means++ Initialization (Intuition)
1) Pick first centroid uniformly at random from data.
2) For each subsequent centroid, sample points with probability proportional to squared distance to nearest chosen centroid.
3) Reduces chance of poor local minima and speeds up convergence.

### Brief EM Update Intuition for GMM
- E-step: responsibilities
  - γ_{nk} = π_k 𝒩(x_n | μ_k, Σ_k) / Σ_j π_j 𝒩(x_n | μ_j, Σ_j)
- M-step: weighted updates
  - N_k = Σ_n γ_{nk}
  - μ_k = (1/N_k) Σ_n γ_{nk} x_n
  - Σ_k = (1/N_k) Σ_n γ_{nk} (x_n − μ_k)(x_n − μ_k)^T (plus optional regularization)
  - π_k = N_k / N

### Distance Metrics (Notes)
- K‑Means is tied to Euclidean distance (squared). If cosine or Manhattan distance is important, consider alternate algorithms (spherical k‑means, k‑medoids, or density-based methods).

### Practical Checklists
- Data prep
  - Remove/clip extreme outliers; scale features.
  - Use PCA to visualize in 2D/3D when needed.
- K‑Means
  - Use k‑means++, n_init ≥ 10; check elbow and silhouette.
  - Inspect centroids; label clusters meaningfully.
- GMM
  - Try covariance_type in {full, tied, diag}; compare BIC/AIC.
  - Use soft probabilities for thresholding or ranking.

### Quick Cheat Sheet
- K‑Means: fast, hard labels, spherical clusters, minimize inertia.
- GMM: soft labels, elliptical clusters, maximize likelihood (EM), select K via BIC/AIC.
- Pick K: elbow (K‑Means), silhouette (either), BIC/AIC (GMM).
- Always scale; multiple inits; visualize results and sanity-check with domain knowledge.
