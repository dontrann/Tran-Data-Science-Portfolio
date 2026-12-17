# Unsupervised Machine Learning Explorer

## 1. Project Overview

This Streamlit app explores patterns in datasets without needing a target variable. Users can upload their own CSV file or choose the included Iris sample, select numeric features, and experiment with k-means clustering, hierarchical clustering, and principal component analysis (PCA).

The app builds on my earlier supervised learning project by focusing on discovering patterns rather than predicting known labels. It includes cluster scatterplots, cluster sizes and averages, a dendrogram, elbow and silhouette diagnostics, PCA visualizations and component coefficients, and a comparison of the clustering methods.

**Data source:** [Iris — OpenML dataset 61](https://www.openml.org/d/61), included as [data/iris_openml.csv](data/iris_openml.csv). The sample has 150 flowers and four numeric measurements. The species column is not used as a feature.

## 2. Live App

**Streamlit App:** [Launch the Unsupervised ML Explorer](https://tran-data-science-portfolio-h5ylaxdgcqjvqd9fj5vf8q.streamlit.app)

## 3. How to Run Locally

1. Clone [my portfolio repository](https://github.com/dontrann/Tran-Data-Science-Portfolio) or download it from GitHub.
2. Open the repository's main folder in VS Code and open its terminal. Use Python 3.12.
3. Install the required libraries:

   ```bash
   python -m pip install -r MLUnsupervisedApp/requirements.txt
   ```

4. Run the app:

   ```bash
   python -m streamlit run MLUnsupervisedApp/app.py
   ```

5. Open http://localhost:8501 in your browser. Select the included Iris sample or upload a CSV, choose features, and explore the method tabs.

## 4. Required Libraries

The following tested versions are pinned in [requirements.txt](requirements.txt).

| Library | Version |
|---|---|
| Streamlit | 1.68.0 |
| pandas | 2.2.3 |
| NumPy | 2.3.5 |
| scikit-learn | 1.8.0 |
| SciPy | 1.17.0 |
| Matplotlib | 3.10.8 |

## 5. Methods and Interactive Settings

| Method | Adjustable setting | Results |
|---|---|---|
| K-means clustering | Number of clusters, k (2–8, depending on the data) | Scatterplot, cluster averages and sizes, inertia, elbow plot, and silhouette scores |
| Hierarchical clustering | Number of clusters and linkage (ward, complete, average, single) | Dendrogram, scatterplot, cluster averages and sizes, silhouette score |
| PCA | Number of components | PCA scores plot, individual and cumulative explained variance, component coefficients |

The sidebar allows users to select numeric features, turn standardization on or off, and choose the axes for both cluster scatterplots. Standardization is on by default. Missing or infinite feature values are replaced with column medians. The same cleaned feature matrix is used by all three methods.

Changing a widget automatically reruns the app and updates its plots. The **Compare clusters** tab uses the adjusted Rand index and a cross-tabulation to show how the two clustering solutions agree or disagree.

**Limitations:** This is an exploratory demonstration, not a prediction model. Constant or completely missing selected features must be deselected. At least three rows and two distinct profiles are required. Datasets over 1,000 rows are analyzed using the same reproducible 1,000-row sample for all three methods. Text columns are not modeled, and numeric identifiers should be excluded. The dendrogram is compressed for readability.

## 6. References

- [Streamlit Documentation](https://docs.streamlit.io/get-started)
- [Scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html)
- [Scikit-learn: Silhouette Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
- [SciPy: Hierarchical Linkage](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html)
- [Scikit-learn: PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
