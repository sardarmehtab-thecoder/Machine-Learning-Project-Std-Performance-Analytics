# Smart Student Performance & Risk Analytics System
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from streamlit_option_menu import option_menu

from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score,
                             silhouette_score, roc_curve, auc, confusion_matrix)

st.set_page_config(page_title="Student Analytics System", page_icon="🎓", layout="wide")

st.markdown("""
<style>
[data-testid="stMetric"] {background:#f5f7fb; border-radius:12px; padding:14px;
                          border-left:5px solid #4f6df5;}
@media (prefers-color-scheme: dark) {
  [data-testid="stMetric"] {background:#1e2230;}
}
.badge {display:inline-block; padding:10px 22px; border-radius:30px; color:white;
        font-size:22px; font-weight:700;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

NUM = ["age", "Medu", "Fedu", "studytime", "failures", "famrel", "freetime",
       "goout", "Dalc", "Walc", "health", "absences"]
CAT = ["sex", "address", "schoolsup", "famsup", "paid", "internet", "higher", "romantic"]
CLASS_NAMES = {"Pass": ["Fail", "Pass"], "Risk": ["High", "Medium", "Low"]}
COLORS = {"Risk": ["#d9534f", "#f0ad4e", "#5cb85c"], "Pass": ["#d9534f", "#5cb85c"]}


# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------
@st.cache_data
def make_synthetic(n=600, seed=42):
    """Demo data (same columns as UCI Student Performance) if no CSV file is uploaded."""
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "sex": r.choice(["M", "F"], n),
        "age": r.integers(15, 22, n),
        "address": r.choice(["U", "R"], n, p=[0.7, 0.3]),
        "Medu": r.integers(0, 5, n), "Fedu": r.integers(0, 5, n),
        "studytime": r.integers(1, 5, n),
        "failures": r.choice([0, 1, 2, 3], n, p=[0.75, 0.15, 0.06, 0.04]),
        "schoolsup": r.choice(["yes", "no"], n, p=[0.15, 0.85]),
        "famsup": r.choice(["yes", "no"], n, p=[0.6, 0.4]),
        "paid": r.choice(["yes", "no"], n),
        "internet": r.choice(["yes", "no"], n, p=[0.85, 0.15]),
        "higher": r.choice(["yes", "no"], n, p=[0.9, 0.1]),
        "romantic": r.choice(["yes", "no"], n),
        "famrel": r.integers(1, 6, n), "freetime": r.integers(1, 6, n),
        "goout": r.integers(1, 6, n), "Dalc": r.integers(1, 6, n),
        "Walc": r.integers(1, 6, n), "health": r.integers(1, 6, n),
        "absences": r.poisson(5, n),
    })
    idx = r.choice(n, 25, replace=False)          # unusual students (for DBSCAN)
    d.loc[idx, "absences"] = r.integers(30, 75, 25)
    ability = r.normal(0, 1, n)
    g1 = (10 + 2.5 * ability + 0.8 * (d["studytime"] - 2.5) - 1.2 * d["failures"]
          - 0.05 * d["absences"] + r.normal(0, 1, n))
    g1 = np.clip(np.round(g1), 0, 20)
    g2 = np.clip(np.round(g1 + r.normal(0, 1.2, n)), 0, 20)
    g3 = np.clip(np.round(g2 + r.normal(0, 1.2, n) - 0.02 * d["absences"]), 0, 20)
    d["G1"], d["G2"], d["G3"] = g1.astype(int), g2.astype(int), g3.astype(int)
    return d


def add_targets(d):
    d = d.copy()
    d["Pass"] = (d["G3"] >= 10).astype(int)
    d["Risk"] = pd.cut(d["G3"], bins=[-1, 9, 13, 20], labels=[0, 1, 2]).astype(int)
    return d


def make_pre(nums, cats):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), nums),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore",
                                               sparse_output=False))]), cats),
    ], sparse_threshold=0)


def build_models(nums, cats):
    def P(clf):
        return Pipeline([("pre", make_pre(nums, cats)), ("clf", clf)])
    return {
        "Logistic Regression": ("Base", P(LogisticRegression(max_iter=2000))),
        "KNN": ("Base", P(KNeighborsClassifier(n_neighbors=7))),
        "Naive Bayes": ("Base", P(GaussianNB())),
        "Decision Tree": ("Base", P(DecisionTreeClassifier(max_depth=5, random_state=42))),
        "SVM": ("Base", P(SVC(probability=True, random_state=42))),
        "ANN (MLP)": ("Base", P(MLPClassifier(hidden_layer_sizes=(64, 32),
                                              max_iter=1000, random_state=42))),
    }


# ----------------------------------------------------------------------------
# TRAINING (cached)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training Classification Model...")
def train_classifiers(df, nums, cats, target):
    X, y = df[nums + cats], df[target]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    rows, fitted = [], {}
    for name, (kind, model) in build_models(nums, cats).items():
        model.fit(Xtr, ytr)
        ptr, pte = model.predict(Xtr), model.predict(Xte)
        cv = cross_val_score(model, Xtr, ytr, cv=5, scoring="accuracy").mean()
        rows.append({
            "Model": name, "Type": kind,
            "Train Acc": accuracy_score(ytr, ptr), "Test Acc": accuracy_score(yte, pte),
            "Precision": precision_score(yte, pte, average="weighted", zero_division=0),
            "Recall": recall_score(yte, pte, average="weighted", zero_division=0),
            "F1": f1_score(yte, pte, average="weighted", zero_division=0),
            "CV Acc (5-fold)": cv,
        })
        fitted[name] = model
    res = pd.DataFrame(rows)
    res["Overfit Gap"] = res["Train Acc"] - res["Test Acc"]
    return res.round(3), fitted, Xte, yte


@st.cache_resource(show_spinner="Training Regression Model...")
def train_regressors(df, nums, cats):
    X, y = df[nums + cats], df["G3"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "Linear Regression": Pipeline([("pre", make_pre(nums, cats)), ("reg", LinearRegression())]),
        "Decision Tree Regressor": Pipeline([("pre", make_pre(nums, cats)),
                                             ("reg", DecisionTreeRegressor(max_depth=5, random_state=42))]),
    }
    rows, fitted = [], {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        rows.append({"Model": name, "MAE": mean_absolute_error(yte, p),
                     "RMSE": np.sqrt(mean_squared_error(yte, p)), "R2": r2_score(yte, p)})
        fitted[name] = m
    return pd.DataFrame(rows).round(3), fitted, Xte, yte


# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
with st.sidebar:
    st.title("🎓 Student Analytics")
    page = option_menu(
        "Menu",
        ["1. Overview", "2. Regression", "3. Classification", "4. Clustering",
         "5. Predict & What-If"],
        icons=["bar-chart", "graph-up", "diagram-3", "bullseye", "magic"],
        default_index=0)
    st.divider()
    uploaded = st.file_uploader("Upload UCI student-mat.csv (optional)", type=["csv"])
    use_grades = st.checkbox("Use G1 and G2 in feature", value=True,
                             help="G1/G2 are very strong predictors. If disabled, the model "
                                  "will predict using only lifestyle/background features "
                                  "(harder, realistic).")
    target = st.radio("Classification target", ["Risk", "Pass"],
                      format_func=lambda x: "Risk Level (High/Medium/Low)" if x == "Risk" else "Pass / Fail")

raw = pd.read_csv(uploaded, sep=None, engine="python") if uploaded else make_synthetic()
if "G3" not in raw.columns:
    st.error("The dataset must contain a 'G3' column (UCI Student Performance format).")
    st.stop()
if not uploaded:
    st.sidebar.info("Upload the real UCI CSV file.")

df = add_targets(raw)
nums = [c for c in NUM if c in df.columns]
if use_grades:
    nums += [c for c in ["G1", "G2"] if c in df.columns]
cats = [c for c in CAT if c in df.columns]
class_names = CLASS_NAMES[target]

st.title("Smart Student Performance & Risk Analytics System")

# ----------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# ----------------------------------------------------------------------------
if page.startswith("1"):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👩‍🎓 Students", len(df))
    c2.metric("🧩 Features", len(nums) + len(cats))
    c3.metric("✅ Pass rate", f"{df['Pass'].mean():.0%}")
    c4.metric("📈 Avg G3", f"{df['G3'].mean():.1f}")

    t1, t2, t3, t4 = st.tabs(["📋 Data", "📊 Grades", "🔗 Correlation", "🕳️ Missing"])
    with t1:
        q = st.text_input("🔍 Search / filter (e.g. absences > 10)")
        view = df
        if q:
            try:
                view = df.query(q)
            except Exception:
                st.warning("Invalid query. Example: failures >= 1 and absences > 5")
        st.dataframe(view, use_container_width=True, height=350)
        st.caption(f"{len(view)} rows")
    with t2:
        a, b = st.columns(2)
        with a:
            st.plotly_chart(px.histogram(df, x="G3", nbins=20, title="Final grade (G3)"),
                            use_container_width=True)
        with b:
            rc = df["Risk"].map({0: "High", 1: "Medium", 2: "Low"}).value_counts().reset_index()
            rc.columns = ["Risk", "Students"]
            st.plotly_chart(px.pie(rc, names="Risk", values="Students", hole=0.5,
                                   color="Risk", title="Risk balance",
                                   color_discrete_map={"High": "#d9534f", "Medium": "#f0ad4e",
                                                       "Low": "#5cb85c"}),
                            use_container_width=True)
        feat = st.selectbox("Check impact of any feature on G3", nums + cats)
        if feat in cats or df[feat].nunique() < 12:
            st.plotly_chart(px.box(df, x=feat, y="G3"), use_container_width=True)
        else:
            st.plotly_chart(px.scatter(df, x=feat, y="G3"), use_container_width=True)
    with t3:
        corr = df[nums].corrwith(df["G3"]).sort_values()
        st.plotly_chart(px.bar(corr, orientation="h", title="Correlation with G3")
                        .update_layout(showlegend=False), use_container_width=True)
    with t4:
        miss = df[nums + cats].isna().sum()
        st.write(miss[miss > 0] if miss.sum() else "No missing values ✅")

# ----------------------------------------------------------------------------
# PAGE 2: REGRESSION
# ----------------------------------------------------------------------------
elif page.startswith("2"):
    st.header("📈 Regression: Final grade (G3) prediction")
    res, fitted, Xte, yte = train_regressors(df, nums, cats)
    st.dataframe(res, use_container_width=True)
    name = st.selectbox("Model", list(fitted))
    pred = np.clip(fitted[name].predict(Xte), 0, 20)

    a, b = st.columns(2)
    with a:
        fig = px.scatter(x=yte, y=pred, opacity=0.6,
                         labels={"x": "Actual G3", "y": "Predicted G3"}, title=name)
        fig.add_trace(go.Scatter(x=[0, 20], y=[0, 20], mode="lines",
                                 line=dict(color="red", dash="dash"), name="Perfect"))
        st.plotly_chart(fig, use_container_width=True)
    with b:
        lin = fitted["Linear Regression"]
        coef = pd.Series(lin.named_steps["reg"].coef_,
                         index=lin.named_steps["pre"].get_feature_names_out())
        top = coef.reindex(coef.abs().sort_values(ascending=False).head(10).index).sort_values()
        st.plotly_chart(px.bar(top, orientation="h", title="Linear Regression: top 10 coefficients")
                        .update_layout(showlegend=False), use_container_width=True)

# ----------------------------------------------------------------------------
# PAGE 3: CLASSIFICATION
# ----------------------------------------------------------------------------
elif page.startswith("3"):
    st.header(f"🧠 Classification ({target})")
    res, fitted, Xte, yte = train_classifiers(df, nums, cats, target)
    st.subheader("Model comparison")
    st.dataframe(res.sort_values("Test Acc", ascending=False), use_container_width=True)
    st.caption("Overfit Gap = Train Acc - Test Acc. A large gap indicates that the model may be overfitting.")

    long = res.melt(id_vars="Model", value_vars=["Train Acc", "Test Acc"],
                    var_name="Set", value_name="Accuracy")
    st.plotly_chart(px.bar(long, x="Model", y="Accuracy", color="Set", barmode="group",
                           title="Train vs Test accuracy").update_yaxes(range=[0, 1.05]),
                    use_container_width=True)

    st.subheader("Model detail")
    name = st.selectbox("Select a model", list(fitted))
    model = fitted[name]
    a, b = st.columns(2)
    with a:
        cm = confusion_matrix(yte, model.predict(Xte))
        fig = px.imshow(cm, text_auto=True, x=class_names, y=class_names,
                        labels=dict(x="Predicted", y="Actual"),
                        color_continuous_scale="Blues", title=f"Confusion matrix: {name}")
        st.plotly_chart(fig, use_container_width=True)
    with b:
        if target == "Pass":
            fig = go.Figure()
            for n_, m_ in fitted.items():
                fpr, tpr, _ = roc_curve(yte, m_.predict_proba(Xte)[:, 1])
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                         name=f"{n_} ({auc(fpr, tpr):.2f})"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                     line=dict(color="black", dash="dash"), showlegend=False))
            fig.update_layout(title="ROC curves", xaxis_title="FPR", yaxis_title="TPR")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("The ROC curve is displayed only for the binary (Pass/Fail) target.")

    st.subheader("Feature importance (Decision Tree)")
    dt = fitted["Decision Tree"]
    imp = pd.Series(dt.named_steps["clf"].feature_importances_,
                    index=dt.named_steps["pre"].get_feature_names_out())
    imp = imp.sort_values().tail(10)
    st.plotly_chart(px.bar(imp, orientation="h").update_layout(showlegend=False),
                    use_container_width=True)

# ----------------------------------------------------------------------------
# PAGE 4: CLUSTERING
# ----------------------------------------------------------------------------
elif page.startswith("4"):
    st.header("🎯 Unsupervised Learning: K-Means, DBSCAN, Agglomerative + PCA")
    cl_cols = [c for c in nums if c in df.columns]
    if "G3" not in cl_cols:
        cl_cols.append("G3")
    Xc = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[cl_cols]))

    # --- Elbow + silhouette
    ks = list(range(2, 9))
    inertia, sil = [], []
    for k_ in ks:
        m = KMeans(k_, n_init=10, random_state=42).fit(Xc)
        inertia.append(m.inertia_)
        sil.append(silhouette_score(Xc, m.labels_))
    a, b = st.columns(2)
    with a:
        st.plotly_chart(px.line(x=ks, y=inertia, markers=True, title="Elbow method",
                                labels={"x": "K", "y": "Inertia"}), use_container_width=True)
    with b:
        st.plotly_chart(px.line(x=ks, y=sil, markers=True, title="Silhouette score",
                                labels={"x": "K", "y": "Silhouette"}), use_container_width=True)
    st.caption(f"Best K according to the silhouette score = {ks[int(np.argmax(sil))]}")

    # --- Controls
    c1, c2, c3 = st.columns(3)
    k = c1.slider("K-Means / Agglomerative: K", 2, 8, 3)
    eps = c2.slider("DBSCAN eps", 0.5, 6.0, 2.5, 0.1)
    min_s = c3.slider("DBSCAN min_samples", 3, 20, 5)

    km = KMeans(k, n_init=10, random_state=42).fit(Xc)
    db = DBSCAN(eps=eps, min_samples=min_s).fit(Xc)
    ag = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Xc)

    order = df.assign(c=km.labels_).groupby("c")["G3"].mean().sort_values().index.tolist()
    if k == 3:
        kmap = dict(zip(order, ["Struggling", "Average", "Toppers"]))
    else:
        kmap = {c: f"Group {i + 1} (low to high G3)" for i, c in enumerate(order)}

    # --- PCA
    pca = PCA(n_components=2).fit(Xc)
    Z = pca.transform(Xc)
    st.subheader("PCA 2D visualization")
    st.write(f"Explained variance: PC1 = {pca.explained_variance_ratio_[0]:.1%}, "
             f"PC2 = {pca.explained_variance_ratio_[1]:.1%}")

    plot_df = pd.DataFrame({
        "PC1": Z[:, 0], "PC2": Z[:, 1], "G3": df["G3"].values,
        "Absences": df["absences"].values if "absences" in df.columns else 0,
        "K-Means": pd.Series(km.labels_).map(kmap).values,
        "DBSCAN": pd.Series(db.labels_).map(lambda l: "Outlier" if l == -1 else f"Cluster {l}").values,
    })
    a, b = st.columns(2)
    with a:
        st.plotly_chart(px.scatter(plot_df, x="PC1", y="PC2", color="K-Means",
                                   hover_data=["G3", "Absences"], title="K-Means (Hover to see details)"),
                        use_container_width=True)
    with b:
        st.plotly_chart(px.scatter(plot_df, x="PC1", y="PC2", color="DBSCAN", symbol="DBSCAN",
                                   hover_data=["G3", "Absences"],
                                   title="DBSCAN (Outliers are shown separately)"),
                        use_container_width=True)

    # --- Comparison table
    mask = db.labels_ != -1
    n_db = len(set(db.labels_[mask]))
    db_sil = silhouette_score(Xc[mask], db.labels_[mask]) if n_db >= 2 else np.nan
    comp = pd.DataFrame({
        "Algorithm": ["K-Means", "DBSCAN", "Agglomerative (Ward)"],
        "Clusters": [k, n_db, k],
        "Outliers found": [0, int((~mask).sum()), 0],
        "Silhouette": [silhouette_score(Xc, km.labels_), db_sil, silhouette_score(Xc, ag.labels_)],
    }).round(3)
    st.subheader("Algorithm comparison")
    st.dataframe(comp, use_container_width=True)

    # --- Cluster profiles
    st.subheader("K-Means cluster profiles")
    prof_cols = [c for c in ["G3", "studytime", "absences", "failures"] if c in df.columns]
    grp = pd.Series(km.labels_).map(kmap).values
    prof = df.assign(Group=grp).groupby("Group")[prof_cols].mean().round(2)
    prof["Students"] = pd.Series(grp).value_counts()
    st.dataframe(prof, use_container_width=True)

    # --- DBSCAN outliers
    st.subheader("Unusual students detected by DBSCAN")
    out = df.loc[~mask, [c for c in ["G3", "absences", "failures", "studytime"] if c in df.columns]]
    st.write(f"{len(out)} students were detected as outliers.")
    st.dataframe(out.head(30), use_container_width=True)

    # --- Dendrogram
    st.subheader("Agglomerative: dendrogram (first 60 students)")
    fig, ax = plt.subplots(figsize=(10, 4))
    dendrogram(linkage(Xc[:60], method="ward"), ax=ax, no_labels=True)
    st.pyplot(fig)

    # --- Explained variance
    st.subheader("PCA: cumulative explained variance")
    full = PCA().fit(Xc)
    cum = np.cumsum(full.explained_variance_ratio_)
    fig = px.line(x=list(range(1, len(cum) + 1)), y=cum, markers=True,
                  labels={"x": "Components", "y": "Cumulative variance"})
    fig.add_hline(y=0.95, line_dash="dash", line_color="red", annotation_text="95%")
    st.plotly_chart(fig, use_container_width=True)

    # --- PCA effect on classifier
    st.subheader("Effect of PCA on classification")
    y = df[target]
    Xtr, Xte, ytr, yte = train_test_split(df[nums + cats], y, test_size=0.2,
                                          random_state=42, stratify=y)
    base = Pipeline([("pre", make_pre(nums, cats)),
                     ("clf", LogisticRegression(max_iter=2000))]).fit(Xtr, ytr)
    n_comp = st.slider("PCA components", 2, 15, 8)
    withp = Pipeline([("pre", make_pre(nums, cats)), ("pca", PCA(n_components=n_comp)),
                      ("clf", LogisticRegression(max_iter=2000))]).fit(Xtr, ytr)
    st.write(f"Logistic Regression test accuracy: **without PCA = {base.score(Xte, yte):.3f}**, "
             f"**with PCA({n_comp}) = {withp.score(Xte, yte):.3f}**")

# ----------------------------------------------------------------------------
# PAGE 5: PREDICT & WHAT-IF
# ----------------------------------------------------------------------------
else:
    st.header("🔮 Student Predictor")
    clf_res, clf_models, _, _ = train_classifiers(df, nums, cats, target)
    reg_res, reg_models, _, _ = train_regressors(df, nums, cats)

    # ---- presets (1-click)
    srt = df["G3"].sort_values()
    i_low, i_mid, i_top = srt.index[0], srt.index[len(srt) // 2], srt.index[-1]

    def load_preset(i):
        r = df.loc[i]
        for c in nums:
            st.session_state[f"s_{c}"] = int(r[c])
        for c in cats:
            st.session_state[f"s_{c}"] = r[c]

    for c in nums:
        st.session_state.setdefault(f"s_{c}", int(df[c].median()))
    for c in cats:
        st.session_state.setdefault(f"s_{c}", sorted(df[c].dropna().unique())[0])

    st.write("**Quick start:** Load an example student, then adjust the sliders 👇")
    p1, p2, p3 = st.columns(3)
    p1.button("🔴 At-risk student", on_click=load_preset, args=(i_low,), use_container_width=True)
    p2.button("🟡 Average student", on_click=load_preset, args=(i_mid,), use_container_width=True)
    p3.button("🟢 Topper student", on_click=load_preset, args=(i_top,), use_container_width=True)

    # ---- inputs in tabs
    ACAD = ["studytime", "failures", "absences", "G1", "G2", "paid", "schoolsup", "higher", "famsup"]

    def widget(c):
        if c in nums:
            return st.slider(c, int(df[c].min()), int(df[c].max()), key=f"s_{c}")
        return st.selectbox(c, sorted(df[c].dropna().unique()), key=f"s_{c}")

    t_acad, t_life = st.tabs(["📚 Academic", "🏠 Family & Lifestyle"])
    row = {}
    with t_acad:
        cols = st.columns(3)
        for i, c in enumerate([c for c in nums + cats if c in ACAD]):
            with cols[i % 3]:
                row[c] = widget(c)
    with t_life:
        cols = st.columns(3)
        for i, c in enumerate([c for c in nums + cats if c not in ACAD]):
            with cols[i % 3]:
                row[c] = widget(c)
    x = pd.DataFrame([row])[nums + cats]

    model_name = st.selectbox("🤖 Model", list(clf_models))
    clf = clf_models[model_name]
    pred_cls = int(clf.predict(x)[0])
    proba = clf.predict_proba(x)[0]
    g3 = float(np.clip(reg_models["Linear Regression"].predict(x)[0], 0, 20))
    col = COLORS[target][pred_cls]

    # ---- result
    st.divider()
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=g3, title={"text": "Predicted Final Grade (G3)"},
            gauge={"axis": {"range": [0, 20]}, "bar": {"color": "#4f6df5"},
                   "steps": [{"range": [0, 10], "color": "#f8d7da"},
                             {"range": [10, 14], "color": "#fff3cd"},
                             {"range": [14, 20], "color": "#d4edda"}]}))
        fig.update_layout(height=300, margin=dict(t=60, b=10, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)
    with b:
        st.markdown(f"#### Predicted {target}")
        st.markdown(f'<span class="badge" style="background:{col}">{class_names[pred_cls]}</span>',
                    unsafe_allow_html=True)
        st.write("")
        pf = pd.DataFrame({"Class": [class_names[c] for c in clf.classes_],
                           "Probability": proba,
                           "col": [COLORS[target][c] for c in clf.classes_]})
        st.plotly_chart(px.bar(pf, x="Probability", y="Class", orientation="h", color="Class",
                               color_discrete_sequence=pf["col"].tolist(), range_x=[0, 1])
                        .update_layout(showlegend=False, height=200, margin=dict(t=10, b=10)),
                        use_container_width=True)

    # ---- personal tips
    st.subheader("💡 Tips")
    tips = []
    if row.get("absences", 0) > 10:
        tips.append("Absences are high. Improve attendance.")
    if row.get("studytime", 4) <= 2:
        tips.append("Increase study time. Each higher study-time level has a positive effect on the grade.")
    if row.get("failures", 0) >= 1:
        tips.append("Previous failures increase risk. Give extra attention to weak subjects.")
    if row.get("Walc", 0) >= 4 or row.get("goout", 0) >= 4:
        tips.append("Reduce weekend outings and alcohol consumption to improve focus.")
    if row.get("higher") == "no":
        tips.append("Having a goal of pursuing higher education can increase motivation.")
    for t in tips or ["Everything looks good. Keep it up! 🎉"]:
        st.info(t)

    # ---- similar students
    with st.expander("👥 Similar students (KNN)"):
        pre = clf_models["KNN"].named_steps["pre"]
        nn = NearestNeighbors(n_neighbors=5).fit(pre.transform(df[nums + cats]))
        _, idx = nn.kneighbors(pre.transform(x))
        show = [c for c in ["G3", "studytime", "absences", "failures"] if c in df.columns]
        st.dataframe(df.iloc[idx[0]][show], use_container_width=True)

    # ---- what-if
    st.subheader("🧪 What-If")
    wf_options = [c for c in nums if c not in ("G1", "G2")]
    wf = st.selectbox("Which feature would you like to change?", wf_options,
                      index=wf_options.index("studytime") if "studytime" in wf_options else 0)
    vals = np.arange(int(df[wf].min()), int(df[wf].max()) + 1)
    sweep = pd.concat([x] * len(vals), ignore_index=True)
    sweep[wf] = vals
    preds = np.clip(reg_models["Linear Regression"].predict(sweep), 0, 20)
    fig = px.line(x=vals, y=preds, markers=True,
                  labels={"x": wf, "y": "Predicted G3"}, title=f"{wf} Effect of changing {wf} on the grade")
    fig.add_vline(x=row[wf], line_dash="dash", annotation_text="current")
    st.plotly_chart(fig, use_container_width=True)