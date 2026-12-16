"""Reproduce the notebook's validation ROC: logistic2, LASSO, and chance."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, RocCurveDisplay
from sklearn.model_selection import train_test_split
import statsmodels.formula.api as smf
import statsmodels.api as sm

df = pd.read_csv(
    "/Users/mcn/Desktop/Career/Products/Data/Lending Club/LendingClub_Data copy.csv",
    skiprows=1,
    low_memory=False,
)
df_clean = df.iloc[:, :19]
df_clean = df_clean[df_clean["int_rate"].notna()].copy()
df_clean["issue_d"] = pd.to_datetime(df_clean["issue_d"], format="%m/%d/%Y", errors="coerce")
df_clean["term"] = df_clean["term (months)"].astype("category")
df_clean["loan_amnt"] = pd.to_numeric(df_clean["loan_amnt"], errors="coerce")
df_clean["grade"] = pd.Categorical(df_clean["grade"], categories=df_clean["grade"].unique(), ordered=True)
df_clean = df_clean.drop(columns=["emp_title", "term (months)"])
df_clean["default_num"] = df_clean["loan_status"].map({"Charged Off": 1, "Fully Paid": 0}).astype(float)
df_clean = df_clean[df_clean["default_num"].notna()].copy()

train, remaining = train_test_split(df_clean, test_size=0.40, random_state=1111, shuffle=True)
test, validation = train_test_split(remaining, test_size=0.50, random_state=2222, shuffle=True)

def make_features(d):
    X = pd.DataFrame(index=d.index)
    term = d["term"]
    inc = d["annual_inc"].astype(float)
    X["int_rate"] = d["int_rate"].astype(float)
    X["loan_amnt"] = pd.to_numeric(d["loan_amnt"], errors="coerce").astype(float)
    X["term60"] = (term.astype(float) == 60).astype(float)
    X["installment"] = pd.to_numeric(d["installment"].astype(str).str.replace(",", ""), errors="coerce")
    X["dti"] = d["dti"].astype(float)
    X["delinq"] = d["delinq_2yrs"].astype(float).clip(upper=3)
    X["log_inc"] = np.log(inc)
    X["loan_to_inc"] = X["loan_amnt"] / inc
    X["pay_to_inc"] = X["installment"] * 12 / inc
    years = (d["emp_length"].astype(str).str.replace("< 1", "0").str.extract(r"(\d+)")[0].astype(float))
    X["emp_missing"] = years.isna().astype(float)
    X["emp_years"] = years.fillna(5)
    X["grade"] = d["grade"].astype(str)
    X["home"] = d["home_ownership"].replace({"NONE": "OTHER"}).astype(str)
    X["verif"] = d["verification_status"].astype(str)
    return X

num_cols = ["int_rate", "loan_amnt", "installment", "dti", "delinq", "log_inc", "loan_to_inc", "pay_to_inc", "emp_years"]
bin_cols = ["term60", "emp_missing"]
cat_cols = ["grade", "home", "verif"]
X_train, y_train = make_features(train), train["default_num"].to_numpy()
X_val, y_val = make_features(validation), validation["default_num"].to_numpy()

C = 10 ** (-3 + 4 * 3 / 9)
features = ColumnTransformer([
    ("spline", Pipeline([("scale", StandardScaler()), ("spl", SplineTransformer(n_knots=5, degree=3))]), num_cols),
    ("binary", "passthrough", bin_cols),
    ("dummy", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
])
lasso = Pipeline([
    ("features", features),
    ("scale", StandardScaler()),
    ("logit", LogisticRegression(l1_ratio=1.0, C=C, solver="liblinear", max_iter=2000)),
])
lasso.fit(X_train, y_train)
logistic2 = smf.glm(
    "default_num ~ I(annual_inc/1000) + term + grade + loan_amnt",
    data=train,
    family=sm.families.Binomial(),
).fit()
p_l2 = logistic2.predict(validation).to_numpy()
p_new = lasso.predict_proba(X_val)[:, 1]
print(f"AUC logistic2 {roc_auc_score(y_val, p_l2):.4f} LASSO {roc_auc_score(y_val, p_new):.4f} n {len(y_val)}")

fig, ax = plt.subplots(figsize=(6, 6))
RocCurveDisplay.from_predictions(y_val, p_l2, name="logistic2", ax=ax)
RocCurveDisplay.from_predictions(y_val, p_new, name="LASSO", ax=ax)
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Validation ROC curves")
ax.legend()
fig.tight_layout()
out = "/Users/mcn/Desktop/Career/Products/Data/Lending Club/site/figures/11-roc-compare.png"
fig.savefig(out, dpi=140, facecolor="white")
print("saved", out)
