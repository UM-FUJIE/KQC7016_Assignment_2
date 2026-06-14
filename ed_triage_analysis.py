import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

DATA_PATH = Path(__file__).resolve().parent / "healthcare_patient_analytics_seaborn.csv"
OUT_DIR = Path(__file__).resolve().parent
SEED = 42
DPI = 300

plt.style.use("seaborn-v0_8-whitegrid")


def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT_DIR / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close()


# --- Preprocessing ---
raw = pd.read_csv(DATA_PATH)

df = raw.copy()
df["date"] = pd.to_datetime(df["visit_date"], errors="coerce")
df["patient_gender"] = df["gender"]
df["department_referral"] = df["department"]
df = df.dropna(subset=["date"])

ed = df[df["visit_type"] == "Emergency"].copy()

# Inpatient disposition proxy for triage target
ed["patient_admin_flag"] = ed["treatment_type"].isin(["Surgery", "Observation"]).astype(int)

hour = ed["date"].dt.hour
pathway_delay = ed["treatment_type"].map({"Medication": 0, "Therapy": 8, "Observation": 22, "Surgery": 35}).fillna(0)
ed["patient_waittime"] = (
    20 + hour * 3.0 + ed["readmission_risk"] * 100 + (100 - ed["recovery_score"]) * 0.85 + pathway_delay
).clip(lower=10)

# IQR cap — limits extreme wait-time artifacts without dropping records
q1, q3 = ed["patient_waittime"].quantile([0.25, 0.75])
iqr = q3 - q1
upper = q3 + 1.5 * iqr
ed["patient_waittime"] = ed["patient_waittime"].clip(upper=upper)

num_cols = ["length_of_stay_days", "treatment_cost", "recovery_score", "readmission_risk", "patient_waittime"]
cat_cols = ["age_group", "patient_gender", "region", "department_referral"]

for c in num_cols:
    if ed[c].isna().any():
        ed[c] = ed[c].fillna(ed[c].median())
for c in cat_cols:
    if ed[c].isna().any():
        ed[c] = ed[c].fillna(ed[c].mode().iloc[0])

# --- EDA: Plot 1 — volume trend ---
daily = ed.groupby(ed["date"].dt.normalize()).size().reset_index(name="count")
daily.columns = ["date", "daily_arrivals"]
monthly = ed.groupby(ed["date"].dt.to_period("M")).size().reset_index(name="count")
monthly["date"] = monthly["date"].dt.to_timestamp()

fig, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(daily["date"], daily["daily_arrivals"], color="#2E86AB", lw=1.2, label="Daily")
ax1.set_xlabel("Date")
ax1.set_ylabel("Daily Arrivals", color="#2E86AB")
ax2 = ax1.twinx()
ax2.plot(monthly["date"], monthly["count"], color="#A23B72", lw=2.5, marker="o", label="Monthly")
ax2.set_ylabel("Monthly Arrivals", color="#A23B72")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left")
plt.title("ED Patient Arrival Trends (Daily / Monthly)")
save_plot("1_eda_volume_trend.png")

# --- EDA: Plot 2 — wait time by admission ---
fig, ax = plt.subplots(figsize=(8, 5))
ed_plot = ed.copy()
ed_plot["status"] = ed_plot["patient_admin_flag"].map({0: "Not Admitted", 1: "Admitted"})
sns.boxplot(data=ed_plot, x="status", y="patient_waittime", hue="status", ax=ax, palette="Set2", legend=False)
ax.set_xlabel("Admission Status")
ax.set_ylabel("Wait Time (min)")
ax.set_title("ED Wait Time by Admission Status")
save_plot("2_eda_waittime_boxplot.png")

# --- EDA: Plot 3 — admission demographics ---
age_order = ["18-30", "31-45", "46-60", "60+"]
age_grp = ed.groupby("age_group")["patient_admin_flag"].agg(admitted="sum", total="count").reindex(age_order)
age_grp["not_admitted"] = age_grp["total"] - age_grp["admitted"]
dept_grp = ed.groupby("department_referral")["patient_admin_flag"].agg(admitted="sum", total="count")
dept_grp["not_admitted"] = dept_grp["total"] - dept_grp["admitted"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].bar(age_grp.index, age_grp["not_admitted"], label="Not Admitted", color="#4C72B0")
axes[0].bar(age_grp.index, age_grp["admitted"], bottom=age_grp["not_admitted"], label="Admitted", color="#DD8452")
axes[0].set_xlabel("Age Group")
axes[0].set_ylabel("Count")
axes[0].set_title("Admissions by Age Group")
axes[0].legend()
axes[1].bar(dept_grp.index, dept_grp["not_admitted"], label="Not Admitted", color="#55A868")
axes[1].bar(dept_grp.index, dept_grp["admitted"], bottom=dept_grp["not_admitted"], label="Admitted", color="#C44E52")
axes[1].set_xlabel("Department Referral")
axes[1].set_ylabel("Count")
axes[1].set_title("Admissions by Department")
axes[1].tick_params(axis="x", rotation=30)
axes[1].legend()
fig.suptitle("ED Admission Patterns", y=1.02)
save_plot("3_eda_admission_demographics.png")

# --- EDA: Plot 4 — correlation heatmap (classification features only) ---
heat_cols = ["patient_waittime", "treatment_cost", "recovery_score", "readmission_risk", "patient_admin_flag"]
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(ed[heat_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, ax=ax)
ax.set_title("Numerical Feature Correlations")
save_plot("4_eda_correlation_heatmap.png")

# --- Classification (pre-triage features only; department_referral excluded) ---
feat_cat = ["age_group", "patient_gender", "region"]
feat_num = ["treatment_cost", "recovery_score", "readmission_risk", "patient_waittime"]
X = ed[feat_cat + feat_num]
y = ed["patient_admin_flag"]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)

clf_pipe = Pipeline([
    ("prep", ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), feat_cat),
        ("num", StandardScaler(), feat_num),
    ])),
    ("rf", RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                   class_weight="balanced", random_state=SEED)),
])
clf_pipe.fit(X_tr, y_tr)
y_hat = clf_pipe.predict(X_te)
y_prob = clf_pipe.predict_proba(X_te)[:, 1]

acc = accuracy_score(y_te, y_hat)
f1 = f1_score(y_te, y_hat)
auc = roc_auc_score(y_te, y_prob)
print(f"Accuracy:  {acc:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"ROC-AUC:   {auc:.4f}")

# --- Plot 5 — feature importance ---
names = clf_pipe.named_steps["prep"].get_feature_names_out()
imp = pd.Series(clf_pipe.named_steps["rf"].feature_importances_, index=names).nlargest(10)
fig, ax = plt.subplots(figsize=(9, 5))
imp.sort_values().plot(kind="barh", ax=ax, color="#2E86AB")
ax.set_xlabel("Importance")
ax.set_title("Top 10 Features — Admission Classification")
save_plot("5_eval_feature_importance.png")

# --- Plot 6 — confusion matrix ---
cm = confusion_matrix(y_te, y_hat)
fig, ax = plt.subplots(figsize=(5.5, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Not Adm.", "Adm."], yticklabels=["Not Adm.", "Adm."])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")
save_plot("6_eval_confusion_matrix.png")

# --- Plot 7 — ROC ---
fpr, tpr, _ = roc_curve(y_te, y_prob)
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
ax.plot([0, 1], [0, 1], "--", color="gray")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve")
ax.legend(loc="lower right")
save_plot("7_eval_roc_curve.png")

# --- Regression: daily volume ---
vol = ed.groupby(ed["date"].dt.normalize()).size().reset_index(name="daily_volume")
vol = vol.sort_values("date").reset_index(drop=True)
vol["dow"] = vol["date"].dt.dayofweek
vol["month"] = vol["date"].dt.month
vol["week"] = vol["date"].dt.isocalendar().week.astype(int)
vol["lag1"] = vol["daily_volume"].shift(1)
vol["lag7"] = vol["daily_volume"].shift(7)
vol["roll7"] = vol["daily_volume"].rolling(7, min_periods=1).mean()
vol = vol.dropna().reset_index(drop=True)

reg_feats = ["dow", "month", "week", "lag1", "lag7", "roll7"]
split = int(len(vol) * 0.8)
Xv_tr, Xv_te = vol[reg_feats].iloc[:split], vol[reg_feats].iloc[split:]
yv_tr, yv_te = vol["daily_volume"].iloc[:split], vol["daily_volume"].iloc[split:]
dates_te = vol["date"].iloc[split:]

reg = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=2, random_state=SEED)
reg.fit(Xv_tr, yv_tr)
yv_pred = reg.predict(Xv_te)
rmse = np.sqrt(mean_squared_error(yv_te, yv_pred))
print(f"RMSE:      {rmse:.4f}")

# --- Plot 8 — actual vs predicted ---
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(dates_te, yv_te.values, "o-", label="Actual", color="#2E86AB")
ax.plot(dates_te, yv_pred, "s--", label="Predicted", color="#A23B72")
ax.set_xlabel("Date")
ax.set_ylabel("Daily Volume")
ax.set_title(f"Daily ED Volume Forecast (RMSE = {rmse:.2f})")
ax.legend()
save_plot("8_eval_regression_prediction.png")
