"""Interactive unsupervised machine learning portfolio app."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# -------------------------
# PAGE SETUP
# -------------------------

st.set_page_config(page_title="Unsupervised ML Explorer", page_icon="🔎", layout="wide")
st.title("🔎 Unsupervised Machine Learning Explorer")
st.write(
    "Explore patterns in a dataset without choosing a target to predict. "
    "Use k-means, hierarchical clustering, and PCA to discover groups "
    "and understand how your features vary together."
)

SAMPLE_PATH = Path(__file__).resolve().parent / "data" / "iris_openml.csv"
MAX_ROWS = 1000
RANDOM_STATE = 42

# -------------------------
# LOAD DATA
# -------------------------

@st.cache_data
def load_sample():
    return pd.read_csv(SAMPLE_PATH)


source = st.sidebar.radio("Data source", ["Sample: Iris (OpenML)", "Upload my CSV"])

if source == "Sample: Iris (OpenML)":
    try:
        df = load_sample()
    except (OSError, ValueError) as exc:
        st.error(f"Could not load the included Iris CSV: {exc}")
        st.stop()
    st.caption(
        "Sample: [Iris dataset, OpenML #61](https://www.openml.org/d/61). "
        "The four flower measurements are features; the species label is not used to fit the models."
    )
else:
    uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV file or choose the Iris sample to get started.")
        st.stop()
    try:
        df = pd.read_csv(uploaded)
    except (ValueError, OSError, UnicodeError) as exc:
        st.error(f"Could not read the CSV: {exc}")
        st.stop()

if df.empty:
    st.error("The dataset has no rows.")
    st.stop()

st.subheader("Explore your data")
st.write(f"**{len(df):,} rows · {len(df.columns):,} columns**")
st.dataframe(df.head(10), width="stretch")

# -------------------------
# CHOOSE FEATURES AND PREPROCESS
# -------------------------

numeric_columns = df.select_dtypes(include="number").columns.tolist()
if not numeric_columns:
    st.warning("Choose a dataset with numeric columns. Text categories are not used as features.")
    st.stop()

st.sidebar.header("Features and preprocessing")
st.sidebar.caption("Select numeric measurements. Leave out identifiers or numeric labels.")
features = st.sidebar.multiselect("Choose features", numeric_columns, default=numeric_columns)
scale = st.sidebar.checkbox("Standardize features", value=True,
    help="Centers each feature at zero and scales it to unit variance.")

if not features:
    st.info("Select at least one numeric feature in the sidebar.")
    st.stop()

# Use the same manageable sample for all three methods.
if len(df) > MAX_ROWS:
    st.warning(
        f"For performance, all methods use the same reproducible random sample "
        f"of {MAX_ROWS:,} of the {len(df):,} rows."
    )
    analysis_df = df.sample(n=MAX_ROWS, random_state=RANDOM_STATE).sort_index().copy()
else:
    analysis_df = df.copy()

# Convert infinities to missing values, then fill missing cells with column medians.
clean = analysis_df[features].astype(float).replace([np.inf, -np.inf], np.nan)
missing_columns = clean.columns[clean.isna().all()].tolist()
if missing_columns:
    st.error(f"These selected features have no usable values: {', '.join(missing_columns)}. Deselect them.")
    st.stop()

missing_count = int(clean.isna().sum().sum())
clean = clean.fillna(clean.median())
constant_columns = clean.columns[clean.nunique() <= 1].tolist()
if constant_columns:
    st.warning(f"These selected features have no variation: {', '.join(constant_columns)}. Deselect them.")
    st.stop()

if len(clean) < 3 or len(clean.drop_duplicates()) < 2:
    st.warning("Use at least three rows and two distinct feature profiles.")
    st.stop()

# All models use X, while charts and summaries can use the original feature units.
X = StandardScaler().fit_transform(clean) if scale else clean.to_numpy()
if not np.isfinite(X).all():
    st.error("These values are too large to process safely. Try different features or a cleaned CSV.")
    st.stop()

a, b, c = st.columns(3)
a.metric("Rows analyzed", f"{len(clean):,}")
b.metric("Features selected", len(features))
c.metric("Missing cells filled", missing_count)
st.caption(
    "Missing or infinite selected values are replaced with that feature's median. "
    + ("Standardization is on: measurements are put on a comparable scale."
       if scale else "Standardization is off: larger numeric scales may dominate the models.")
)

max_k = min(8, len(clean) - 1, len(clean.drop_duplicates()))
# The same display axes make the two cluster plots easier to compare.
st.sidebar.header("Cluster plot axes")
x_feature = st.sidebar.selectbox("Horizontal axis", features, index=max(0, len(features) - 2))
if len(features) > 1:
    y_options = [feature for feature in features if feature != x_feature]
    y_feature = st.sidebar.selectbox("Vertical axis", y_options, index=len(y_options) - 1)
else:
    y_feature = None

# -------------------------
# HELPER FUNCTIONS
# -------------------------

def show_cluster_results(labels, title):
    """Plot the chosen original features and summarize average feature values."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster
        y = clean.loc[mask, y_feature] if y_feature else np.zeros(mask.sum())
        ax.scatter(clean.loc[mask, x_feature], y, alpha=0.75, s=35, label=f"Cluster {cluster + 1}")
    ax.set_xlabel(x_feature)
    ax.set_ylabel(y_feature if y_feature else "Display only (one feature)")
    if y_feature is None:
        ax.set_yticks([])
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Each dot is one row and colors show assigned clusters. This chart shows only "
        "the chosen display axes in original units; the model uses all selected features."
    )
    # Using a named Series avoids overwriting an original feature called Cluster.
    groups = pd.Series(labels + 1, index=clean.index, name="Cluster")
    st.write("**Cluster sizes**")
    st.dataframe(groups.value_counts().sort_index().rename("Rows").to_frame(), width="stretch")
    st.write("**Cluster average feature values (original units)**")
    st.dataframe(clean.groupby(groups).mean().round(3), width="stretch")
    st.caption("Compare each cluster's average measurements to understand what makes its members similar.")


def safe_silhouette(labels):
    if 2 <= len(np.unique(labels)) < len(labels):
        return silhouette_score(X, labels)
    return np.nan


@st.cache_data(show_spinner=False)
def kmeans_diagnostics(matrix, largest_k):
    """Compute inertia and silhouette for the same data over several values of k."""
    results = []
    for k in range(1, largest_k + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(matrix)
        score = (silhouette_score(matrix, labels)
                 if 2 <= len(np.unique(labels)) < len(labels) else np.nan)
        results.append({"k": k, "Inertia": model.inertia_, "Silhouette": score})
    return pd.DataFrame(results).set_index("k")


# -------------------------
# MODEL RESULTS
# -------------------------

kmeans_tab, hierarchy_tab, pca_tab, compare_tab = st.tabs(
    ["K-means", "Hierarchical clustering", "PCA", "Compare clusters"]
)

with kmeans_tab:
    st.subheader("K-means clustering")
    st.write("K-means groups similar rows around a fixed number of cluster centers.")
    k = st.slider("Number of k-means clusters (k)", 2, max_k, min(3, max_k)) if max_k > 2 else 2
    if max_k == 2:
        st.info("Only two k-means clusters are available for this dataset.")
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    kmeans_labels = kmeans.fit_predict(X)
    score = safe_silhouette(kmeans_labels)

    left, right = st.columns(2)
    left.metric("Inertia", f"{kmeans.inertia_:,.2f}")
    right.metric("Silhouette score", f"{score:.3f}" if np.isfinite(score) else "Undefined")
    show_cluster_results(kmeans_labels, "K-means clusters")

    st.subheader("Choosing the number of clusters")
    diagnostics = kmeans_diagnostics(X, max_k)
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(diagnostics.index, diagnostics["Inertia"], marker="o", color="#355070")
        ax.axvline(k, linestyle="--", color="#d97732", label="Selected k")
        ax.set(xlabel="Number of clusters (k)", ylabel="Inertia", title="Elbow plot")
        ax.set_xticks(diagnostics.index)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Inertia measures how far observations are from their assigned centers. "
                   "Look for a bend where adding more clusters gives smaller improvements. "
                   "Inertia alone usually favors larger k.")
    with right:
        scores = diagnostics["Silhouette"].dropna()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(scores.index, scores, marker="o", color="#328273")
        ax.axvline(k, linestyle="--", color="#d97732", label="Selected k")
        ax.set(xlabel="Number of clusters (k)", ylabel="Silhouette score", title="Silhouette scores", ylim=(-1, 1))
        ax.set_xticks(range(2, max_k + 1))
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Silhouette ranges from −1 to 1. Higher values usually mean tighter, "
                   "better-separated clusters. It is undefined for one cluster.")
    st.dataframe(diagnostics.round(3), width="stretch")
    if not scores.empty:
        best = int(scores.idxmax())
        st.info(f"The highest silhouette score among the tested values is at k = {best}. "
                "Use the elbow plot, feature averages, and your goal before deciding.")

with hierarchy_tab:
    st.subheader("Hierarchical clustering")
    st.write("Hierarchical clustering begins with individual rows and repeatedly merges nearby groups.")
    h_left, h_right = st.columns(2)
    with h_left:
        h_k = st.slider("Number of hierarchical clusters", 2, max_k, min(3, max_k)) if max_k > 2 else 2
        if max_k == 2:
            st.info("Only two clusters are available for this dataset.")
    with h_right:
        method = st.selectbox("Linkage method", ["ward", "complete", "average", "single"],
            help="Ward minimizes the increase in within-cluster variation; complete uses the farthest pair, "
                 "average uses average pair distances, and single uses the closest pair.")

    # linkage builds the hierarchy; cut_tree creates the requested number of clusters.
    tree = linkage(X, method=method, metric="euclidean")
    hierarchy_labels = cut_tree(tree, n_clusters=h_k).ravel()
    h_score = safe_silhouette(hierarchy_labels)
    st.metric("Silhouette score", f"{h_score:.3f}" if np.isfinite(h_score) else "Undefined")
    fig, ax = plt.subplots(figsize=(10, 4))
    dendrogram(tree, truncate_mode="lastp", p=min(30, len(clean)), no_labels=True,
               color_threshold=0, above_threshold_color="#355070", ax=ax)
    ax.set_title(f"Hierarchical dendrogram ({method} linkage)")
    ax.set_xlabel("Leaves (individual rows or compressed groups)")
    ax.set_ylabel("Merge distance")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("The tree shows which groups merge first. Lower joins are closer; high joins "
               "represent larger differences according to the chosen linkage rule. "
               "Large trees are compressed to show at most 30 leaves. "
               "The requested cluster count cuts the same tree into groups, shown below.")
    show_cluster_results(hierarchy_labels, "Hierarchical clusters")

with pca_tab:
    st.subheader("Principal component analysis (PCA)")
    st.write("PCA summarizes several correlated features into fewer new variables, called principal components. "
             "Unlike clustering, PCA does not assign rows to groups.")
    max_components = min(len(clean), len(features))
    n_components = st.slider("Number of principal components", 1, max_components, min(2, max_components)) if max_components > 1 else 1
    if max_components == 1:
        st.info("Only one component is possible with one selected feature.")
    pca = PCA(n_components=n_components, svd_solver="full")
    transformed = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_
    names = [f"PC{i + 1}" for i in range(n_components)]
    st.metric("Total explained variance retained", f"{explained.sum():.1%}")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(transformed[:, 0], transformed[:, 1] if n_components >= 2 else np.zeros(len(clean)),
                   alpha=0.65, color="#328273")
        ax.set_xlabel(f"PC1 ({explained[0]:.1%})")
        ax.set_ylabel(f"PC2 ({explained[1]:.1%})" if n_components >= 2 else "Display only (one component)")
        if n_components == 1:
            ax.set_yticks([])
        ax.set_title("PCA scores")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Each dot is a row projected onto the first one or two components. "
                   "Nearby dots have similar component scores; this is not a predicted cluster label.")
    with right:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(names, explained * 100, color="#355070", label="Individual")
        ax.plot(names, np.cumsum(explained) * 100, marker="o", color="#d97732", label="Cumulative")
        ax.set(ylabel="Explained variance (%)", ylim=(0, 105), title="Variance retained")
        ax.tick_params(axis="x", labelrotation=45)
        if len(names) > 12:
            for i, tick in enumerate(ax.xaxis.get_major_ticks()):
                tick.label1.set_visible(i % max(1, len(names) // 12) == 0)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Bars show the percentage of original variation captured by each component. "
                   "The line adds those percentages to show how much variation is retained in total.")

    st.write("**Component coefficients (loading directions)**")
    loadings = pd.DataFrame(pca.components_.T, index=features, columns=names)
    st.dataframe(loadings.round(3), width="stretch")
    st.caption("A larger absolute coefficient means a feature has more influence on that component's direction. "
               "Positive and negative signs indicate opposite directions; the overall sign of a component can flip "
               "without changing the PCA solution.")
    st.write("**Explained variance by component**")
    st.dataframe(pd.DataFrame({"Explained variance (%)": explained * 100,
                               "Cumulative variance (%)": np.cumsum(explained) * 100}, index=names).round(2),
                 width="stretch")

with compare_tab:
    st.subheader("Compare the two clustering methods")
    st.write("Both methods use the same rows, features, and scaling settings. "
             "Cluster numbers are arbitrary, so equal numbers do not necessarily mean equal groups.")
    agreement = adjusted_rand_score(kmeans_labels, hierarchy_labels)
    st.metric("Adjusted Rand index", f"{agreement:.3f}")
    st.caption("An index of 1 means identical groupings, around 0 means chance-level agreement, "
               "and negative values mean worse than chance. Agreement does not prove either grouping is correct.")
    table = pd.crosstab(pd.Series(kmeans_labels + 1, name="K-means cluster"),
                        pd.Series(hierarchy_labels + 1, name="Hierarchical cluster"))
    st.dataframe(table, width="stretch")
    st.caption("Each cell counts rows assigned to that pair of clusters. Concentrated counts show where "
               "the methods agree; counts split across several cells show disagreement.")

st.divider()
st.caption("Educational exploration • Model outputs depend on the dataset, selected features, and settings. "
           "Avoid uploading sensitive personal data.")
