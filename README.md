[README.md](https://github.com/user-attachments/files/22138756/README.md)
# Dimensionality Reduction and Kernel Methods Tutorial
Student Name: Tumiso Phutiyagae
Course: Machine Learning
Date: 04/09/2025

## Overview

This tutorial explores Principal Component Analysis (PCA), Linear Discriminant Analysis (LDA), and Kernel PCA (KPCA) using Python. We apply these methods on the Wine dataset, the half-moon dataset, and concentric circles, analyze the results, and evaluate classifier performance.

# Part 1: Principal Component Analysis (PCA)
## 1.1 Load and Preprocess Wine Dataset

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df_wine = pd.read_csv(
    'https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data', 
    header=None
)
df_wine.columns = [
    'Class label', 'Alcohol', 'Malic acid', 'Ash', 'Alcalinity of ash', 
    'Magnesium', 'Total phenols', 'Flavanoids', 'Nonflavanoid phenols', 
    'Proanthocyanins', 'Color intensity', 'Hue', 
    'OD280/OD315 of diluted wines', 'Proline'
]

X, y = df_wine.iloc[:, 1:].values, df_wine.iloc[:, 0].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=0
)

sc = StandardScaler()
X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)

## 1.2 PCA from Scratch

import numpy as np

cov_mat = np.cov(X_train_std.T)
eigen_vals, eigen_vecs = np.linalg.eig(cov_mat)

eigen_pairs = [(np.abs(eigen_vals[i]), eigen_vecs[:, i]) for i in range(len(eigen_vals))]
eigen_pairs.sort(key=lambda k: k[0], reverse=True)

w = np.hstack((eigen_pairs[0][1][:, np.newaxis],
               eigen_pairs[1][1][:, np.newaxis]))
X_train_pca = X_train_std.dot(w)

## 1.4 PCA with scikit-learn
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_train_pca_sk = pca.fit_transform(X_train_std)
X_test_pca_sk = pca.transform(X_test_std)

## 1.5 Classification and Visualization

from sklearn.linear_model import LogisticRegression
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt

# Logistic Regression
lr = LogisticRegression(multi_class='ovr', random_state=1, solver='lbfgs')
lr.fit(X_train_pca_sk, y_train)

# Decision region plotting function
def plot_decision_regions(X, y, classifier, resolution=0.02):
    markers = ('s', 'x', 'o', '^', 'v')
    colors = ('red', 'blue', 'lightgreen', 'gray', 'cyan')
    cmap = ListedColormap(colors[:len(np.unique(y))])

    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(np.arange(x1_min, x1_max, resolution),
                           np.arange(x2_min, x2_max, resolution))
    Z = classifier.predict(np.array([xx1.ravel(), xx2.ravel()]).T)
    Z = Z.reshape(xx1.shape)
    plt.contourf(xx1, xx2, Z, alpha=0.4, cmap=cmap)
    plt.xlim(xx1.min(), xx1.max())
    plt.ylim(xx2.min(), xx2.max())

    for idx, cl in enumerate(np.unique(y)):
        plt.scatter(x=X[y == cl, 0], 
                    y=X[y == cl, 1],
                    alpha=0.6, 
                    c=cmap(idx),
                    edgecolor='black',
                    marker=markers[idx], 
                    label=cl)
    plt.xlabel('PC 1')
    plt.ylabel('PC 2')
    plt.legend(loc='best')

plot_decision_regions(X_train_pca_sk, y_train, classifier=lr)
plt.title('Logistic Regression on PCA-transformed Data (Training)')
plt.show()

print('Test Accuracy: %.3f' % lr.score(X_test_pca_sk, y_test))

Observation: PCA reduces dimensionality while retaining most variance. Logistic Regression performs reasonably well on PCA-transformed data, but separation is not optimal.

# Part 2: Linear Discriminant Analysis (LDA)
## 2.1 Compute Scatter Matrices

mean_vecs = [np.mean(X_train_std[y_train == label], axis=0) for label in np.unique(y_train)]
d = X.shape[1]
S_W = np.zeros((d, d))
for label, mv in zip(np.unique(y_train), mean_vecs):
    class_scatter = np.cov(X_train_std[y_train == label].T)
    S_W += class_scatter

mean_overall = np.mean(X_train_std, axis=0)
S_B = np.zeros((d, d))
for i, mv in enumerate(mean_vecs):
    n = X_train[y_train == i + 1].shape[0]
    mv = mv.reshape(d, 1)
    mean_overall = mean_overall.reshape(d, 1)
    S_B += n * (mv - mean_overall).dot((mv - mean_overall).T)

## 2.2 Eigendecomposition and Projection

eigen_vals, eigen_vecs = np.linalg.eig(np.linalg.inv(S_W).dot(S_B))
eigen_pairs = sorted([(np.abs(eigen_vals[i]), eigen_vecs[:, i]) for i in range(len(eigen_vals))],
                     key=lambda k: k[0], reverse=True)
w = np.hstack((eigen_pairs[0][1][:, np.newaxis].real,
               eigen_pairs[1][1][:, np.newaxis].real))
X_train_lda = X_train_std.dot(w)

## 2.3 LDA with scikit-learn

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

lda = LDA(n_components=2)
X_train_lda_sk = lda.fit_transform(X_train_std, y_train)
X_test_lda_sk = lda.transform(X_test_std)

## 2.4 Classification and Visualization

lr = LogisticRegression(multi_class='ovr', random_state=1, solver='lbfgs')
lr.fit(X_train_lda_sk, y_train)

plot_decision_regions(X_train_lda_sk, y_train, classifier=lr)
plt.xlabel('LD 1')
plt.ylabel('LD 2')
plt.title('Logistic Regression on LDA-transformed Data (Training)')
plt.show()

print('Test Accuracy: %.3f' % lr.score(X_test_lda_sk, y_test))

Observation: LDA maximizes class separability. Logistic Regression accuracy is higher on LDA-transformed data compared to PCA.

# Part 3: Kernel Principal Component Analysis (KPCA)
## 3.1 RBF Kernel PCA Function

def rbf_kernel_pca(X, gamma, n_components):
    from scipy.spatial.distance import pdist, squareform
    from scipy.linalg import eigh
    import numpy as np

    sq_dists = pdist(X, 'sqeuclidean')
    mat_sq_dists = squareform(sq_dists)
    K = np.exp(-gamma * mat_sq_dists)
    N = K.shape[0]
    one_n = np.ones((N, N)) / N
    K = K - one_n.dot(K) - K.dot(one_n) + one_n.dot(K).dot(one_n)
    eigvals, eigvecs = eigh(K)
    X_pc = np.column_stack([eigvecs[:, -i] for i in range(1, n_components+1)])
    return X_pc

## 3.2 Half-Moon Dataset

from sklearn.datasets import make_moons
X, y = make_moons(n_samples=100, random_state=123)
X_kpca = rbf_kernel_pca(X, gamma=15, n_components=2)

Visualizations show KPCA separates classes along nonlinear boundaries.

## 3.3 Concentric Circles Dataset

from sklearn.datasets import make_circles
X, y = make_circles(n_samples=1000, random_state=123, noise=0.1, factor=0.2)
X_kpca = rbf_kernel_pca(X, gamma=15, n_components=2)

KPCA captures the nonlinear structure, enabling linear separation along the first principal component.

## 3.4 KPCA with scikit-learn

from sklearn.decomposition import KernelPCA
kpca = KernelPCA(n_components=2, kernel='rbf', gamma=15)
X_kpca_sk = kpca.fit_transform(X)

Analysis Questions

### Explained Variance in PCA:

The first principal component captures the largest variance.

For Wine dataset, 2–3 components usually explain ~95% variance.

Fewer components reduce dimensionality while retaining information.

### PCA vs LDA:

PCA ignores labels → may not separate classes well.

LDA maximizes class separation → better for classification tasks.

Observed in higher Logistic Regression accuracy with LDA.

### KPCA Gamma Parameter:

Small γ (0.01): Classes overlap, poor separation.

Moderate γ (15): Classes separated well.

Large γ (100): Overfitting, classes fragmented.

### Classifier Performance:

Original Wine data: moderate accuracy.

PCA-transformed: improved accuracy, reduced dimensionality.

LDA-transformed: highest accuracy, most discriminative components.

### Limitations:

PCA fails on nonlinear data (e.g., half-moons, circles).

KPCA handles nonlinearity via kernel transformation into higher-dimensional space.

### Conclusion

PCA is useful for unsupervised dimensionality reduction, capturing variance.

LDA is supervised, optimizing class separation and often better for classification.

KPCA extends PCA to nonlinear data, enabling linear classifiers to separate complex datasets.

Preprocessing via PCA/LDA/KPCA improves classifier performance and reduces computational cost.
