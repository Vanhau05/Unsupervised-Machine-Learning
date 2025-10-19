# Module 6: Non-Negative Matrix Factorization (NMF) - Knowledge Summary

## 📚 Module 6 Overview

Module 6 focuses on **Non-Negative Matrix Factorization (NMF)**, a powerful technique in unsupervised machine learning for dimensionality reduction and discovering hidden patterns in data.

---

## 🎯 Learning Objectives

After completing Module 6, you will be able to:

- **Understand** basic matrix operations such as matrix addition, vector multiplication, and eigenvalue decomposition
- **Apply** these matrix operations using numpy
- **Implement** NMF on real-world data
- **Build** image retrieval systems using NMF
- **Understand** and apply TF-IDF for text processing

---

## 🔬 Core Theory

### 1. Non-Negative Matrix Factorization (NMF)

#### Definition
NMF is a matrix factorization technique where the original matrix **X** (N × D) is decomposed into the product of two non-negative matrices **W** and **H**:

```
X ≈ W × H
```

Where:
- **X**: Original matrix (N samples × D features)
- **W**: Encoding matrix (N × r components)
- **H**: Basis/components matrix (r × D features)
- **r**: Number of components (r << min(N, D))

#### Mathematical Formula
```
X̂ = W × H

Where:
- W[i,j]: Weight of component j in sample i
- H[j,k]: Value of feature k in component j
```

#### Key Characteristics
- **Non-negativity**: All elements in W and H are ≥ 0
- **Interpretability**: Components can be understood as "parts" of the data
- **Dimensionality reduction**: r << min(N, D) helps reduce complexity

### 2. Term Frequency - Inverse Document Frequency (TF-IDF)

#### Purpose
TF-IDF is used to evaluate the importance of a word in a document within a collection of documents.

#### Formula
```
TF-IDF(t,d,D) = TF(t,d) × IDF(t,D)

Where:
- TF(t,d): Frequency of term t in document d
- IDF(t,D) = log(N / |{d ∈ D: t ∈ d}|) + 1
- N: Total number of documents in corpus
- |{d ∈ D: t ∈ d}|: Number of documents containing term t
```

#### Benefits
- **Reduces impact** of common words (like "the", "and", "so")
- **Increases weight** for document-specific terms
- **Improves** text analysis quality

---

## 🛠️ Practical Applications

### 1. Image Retrieval System

#### Problem
- Detect copyright-infringing images
- Search for similar images in large databases
- Require interpretability for legal purposes

#### NMF Solution
```python
# 1. Prepare data
X = load_images()  # Image matrix (N × pixels)

# 2. Apply NMF
nmf = NMF(n_components=10)
W = nmf.fit_transform(X)  # Image encoding

# 3. Calculate distances
distances = pairwise_distances(W, metric='cosine')

# 4. Find similar images
similar_images = find_similar(distances, threshold=0.1)
```

#### Benefits
- **Efficiency**: Reduce from millions of pixels to 10-50 components
- **Interpretable**: Components can be understood as "parts" of images
- **Speed**: Distance calculations are much faster

### 2. Text Processing with TF-IDF

#### Process
```python
# 1. Text preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)  # Remove numbers
    return text

# 2. Create TF matrix
cv = CountVectorizer(max_features=500, preprocessor=preprocess_text)
tf_matrix = cv.fit_transform(documents)

# 3. Convert to TF-IDF
tfidf_transformer = TfidfTransformer()
tfidf_matrix = tfidf_transformer.fit_transform(tf_matrix)
```

#### Applications
- **Text classification**: Find main topics in documents
- **Search**: Rank documents by relevance
- **Clustering**: Group similar documents

---

## 💻 Code Implementation

### 1. NMF with Scikit-learn

```python
from sklearn.decomposition import NMF
import numpy as np

# Create sample data
X = np.random.rand(100, 10000) * 255  # 100 images, 10000 pixels

# Apply NMF
nmf = NMF(n_components=10, tol=5e-3, max_iter=2000)
W = nmf.fit_transform(X)  # Encoding matrix
H = nmf.components_      # Basis matrix

# Reconstruct data
X_reconstructed = W @ H
```

### 2. TF-IDF Implementation

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

# Text data
documents = [
    "We like dogs and cats",
    "We like cars and planes"
]

# Create TF matrix
cv = CountVectorizer()
tf_matrix = cv.fit_transform(documents)

# Convert to TF-IDF
tfidf_transformer = TfidfTransformer(smooth_idf=False)
tfidf_matrix = tfidf_transformer.fit_transform(tf_matrix)
```

### 3. Image Retrieval System

```python
from sklearn.metrics import pairwise_distances

# Calculate cosine distances
distances = pairwise_distances(W_query, W_database, metric='cosine')

# Find most similar images
similar_indices = np.argmin(distances, axis=1)
similar_distances = np.min(distances, axis=1)

# Filter by threshold
threshold = 0.1
matches = similar_distances < threshold
```

---

## 📊 Results and Analysis

### 1. NMF Matrix
- **W matrix**: Shows which components each image is made from
- **H matrix**: Describes the basic components (can be displayed as images)
- **Reconstruction**: X̂ = W × H is close to original X

### 2. TF-IDF Matrix
- **Sparse matrix**: Many zero values, memory efficient
- **Normalized**: Each document vector has length = 1
- **Interpretable**: High values = important words in document

### 3. Performance
- **Dimensionality reduction**: From 10,000 features to 10-50 components
- **Speed**: Calculations 100-1000x faster
- **Quality**: Still preserves important information

---

## 🔧 Important Parameters

### NMF Parameters
- **n_components**: Number of components (typically 10-100)
- **tol**: Convergence threshold (default 1e-4)
- **max_iter**: Maximum iterations (default 200)

### TF-IDF Parameters
- **max_features**: Maximum number of words (typically 500-5000)
- **min_df**: Minimum document frequency of words
- **max_df**: Maximum document frequency of words

---

## 🎯 Practical Exercises

### Exercise 1: NMF with Face Dataset
```python
# Load face data
from sklearn.datasets import fetch_olivetti_faces
faces = fetch_olivetti_faces()

# Split data
X_train = faces.images[:300].reshape(300, -1)
X_query = faces.images[300:].reshape(100, -1)

# Apply NMF
nmf = NMF(n_components=10)
W_train = nmf.fit_transform(X_train)
W_query = nmf.transform(X_query)
```

### Exercise 2: TF-IDF with Text Data
```python
# Load text data
import pandas as pd
df = pd.read_csv('text_data.csv')

# Preprocess and create TF-IDF
cv = CountVectorizer(max_features=500, preprocessor=preprocess_text)
tfidf = TfidfTransformer()

tf_matrix = cv.fit_transform(df)
tfidf_matrix = tfidf.fit_transform(tf_matrix)
```

---

## 📈 Evaluation and Comparison

### NMF vs PCA
| Criteria | NMF | PCA |
|----------|-----|-----|
| **Non-negativity** | ✅ Required | ❌ Can be negative |
| **Interpretability** | ✅ Easy to understand | ❌ Hard to understand |
| **Speed** | ⚠️ Slower | ✅ Faster |
| **Applications** | Images, text | Numerical data |

### TF-IDF vs Bag of Words
| Criteria | TF-IDF | Bag of Words |
|----------|--------|--------------|
| **Common words** | ✅ Reduces weight | ❌ Still has high weight |
| **Specific words** | ✅ Increases weight | ⚠️ Normal weight |
| **Quality** | ✅ Better | ⚠️ Worse |

---

## 🚀 Advanced Applications

### 1. Recommendation Systems
- **Collaborative Filtering**: Use NMF to find patterns in user data
- **Content-based**: Use TF-IDF to describe product content

### 2. Computer Vision
- **Face Recognition**: NMF for face recognition
- **Object Detection**: Find parts of objects

### 3. Natural Language Processing
- **Topic Modeling**: Find hidden topics in text
- **Document Clustering**: Group similar documents

---

## 📚 References

### Papers
1. Lee, D. D., & Seung, H. S. (1999). Learning the parts of objects by non-negative matrix factorization.
2. Salton, G., & McGill, M. J. (1986). Introduction to modern information retrieval.

### Online Resources
- [Scikit-learn NMF Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.NMF.html)
- [TF-IDF Wikipedia](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
- [Coursera Course](https://www.coursera.org/learn/ibm-unsupervised-machine-learning)

---

## 🎓 Conclusion

Module 6 provides core knowledge about:

1. **NMF**: Powerful technique for dimensionality reduction with high interpretability
2. **TF-IDF**: Effective method for text processing and analysis
3. **Practical applications**: Image retrieval systems and text processing

This knowledge creates a solid foundation for applying unsupervised machine learning to real-world problems, especially in image and text processing domains.

---

*This document is created based on Module 6 content from the "Unsupervised Machine Learning" course on Coursera and the lab exercises.*
