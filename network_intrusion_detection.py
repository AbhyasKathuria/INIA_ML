import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

warnings.filterwarnings("ignore")

# =========================
# CONFIGURATION
# =========================
RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parent
TRAIN_FILE = BASE_DIR / "KDDTrain.csv"
TEST_FILE = BASE_DIR / "KDDTest.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_IMAGE = OUTPUT_DIR / "network_intrusion_analysis.png"

LABEL_MAP = {
    "normal": "Normal",
    "dos": "DoS",
    "probe": "Probe",
    "r2l": "R2L",
    "u2r": "U2R",
}

CLASS_COLORS = {
    "Normal": "#2196F3",
    "DoS": "#F44336",
    "Probe": "#FF9800",
    "R2L": "#4CAF50",
    "U2R": "#9C27B0",
}


def print_header(title):
    print("=" * 65)
    print(title)
    print("=" * 65)


def safe_fit_transform(train_col, test_col):
    le = LabelEncoder()
    all_values = pd.concat([train_col.astype(str), test_col.astype(str)], axis=0)
    le.fit(all_values)
    return le.transform(train_col.astype(str)), le.transform(test_col.astype(str))


def plot_class_distribution(ax, series, title):
    vc = series.value_counts().reindex(CLASS_COLORS.keys(), fill_value=0)
    colors = [CLASS_COLORS[c] for c in vc.index]
    bars = ax.bar(vc.index, vc.values, color=colors, edgecolor="white", linewidth=1.2)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Attack Category")
    ax.set_ylabel("Number of Samples")
    ax.tick_params(axis="x", rotation=15)

    max_val = max(vc.values) if len(vc.values) > 0 else 0
    for bar, val in zip(bars, vc.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_val * 0.01,
            f"{int(val):,}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )


print_header("NETWORK INTRUSION DETECTION — ML PROJECT")
print("CSA2518 Machine Learning Algorithms Lab\n")

print("[STEP 1] Loading Dataset...")
print(f"  Script folder    : {BASE_DIR}")
print(f"  Training file    : {TRAIN_FILE}")
print(f"  Test file        : {TEST_FILE}")

if not TRAIN_FILE.exists():
    raise FileNotFoundError(f"Training file not found: {TRAIN_FILE}")

if not TEST_FILE.exists():
    raise FileNotFoundError(f"Test file not found: {TEST_FILE}")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print(f"  Training samples : {len(train_df):,}")
print(f"  Test samples     : {len(test_df):,}")
print(f"  Features         : {train_df.shape[1] - 1}\n")

print("  Training label distribution:")
for label, count in train_df["label"].value_counts().items():
    print(f"    {label:<10} {count:>8,}")

print("\n[STEP 2] Mapping Attack Labels...")
train_df["label"] = train_df["label"].map(LABEL_MAP).fillna("Normal")
test_df["label"] = test_df["label"].map(LABEL_MAP).fillna("Normal")
print("  Labels mapped to: Normal, DoS, Probe, R2L, U2R")

print("\n[STEP 3] Preprocessing Data...")
cat_cols = [c for c in ["protocol_type", "service", "flag"] if c in train_df.columns]

for col in cat_cols:
    train_df[col], test_df[col] = safe_fit_transform(train_df[col], test_df[col])

print(f"  Categorical columns encoded: {cat_cols}")

missing_count = int(train_df.isnull().sum().sum() + test_df.isnull().sum().sum())
print(f"  Missing values: {missing_count}")

drop_cols = ["label"]
if "difficulty" in train_df.columns:
    drop_cols.append("difficulty")

X_train_raw = train_df.drop(columns=drop_cols)
y_train = train_df["label"]

X_test_raw = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns])
y_test = test_df["label"]

feature_names = X_train_raw.columns.tolist()

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

print("  Feature scaling: StandardScaler applied")
print(f"  Final feature count: {X_train.shape[1]}")

print("\n[STEP 4] Creating Validation Split...")
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y_train,
)

print(f"  Training   : {len(X_tr):,} samples (80%)")
print(f"  Validation : {len(X_val):,} samples (20%)")
print(f"  Test       : {len(X_test):,} samples (held-out)")

print("\n[STEP 5] Training Random Forest Model...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
model.fit(X_tr, y_tr)

print("  Model training complete!")
print(f"  Trees in forest : {model.n_estimators}")
print(f"  Max depth       : {model.max_depth}")

print("\n[STEP 6] Evaluating Model...")
y_val_pred = model.predict(X_val)
val_acc = accuracy_score(y_val, y_val_pred)
val_f1 = f1_score(y_val, y_val_pred, average="weighted")

y_test_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred, average="weighted")

print("\n  ── Validation Results ──")
print(f"  Accuracy : {val_acc * 100:.2f}%")
print(f"  F1 Score : {val_f1 * 100:.2f}%")

print("\n  ── Test Results ──")
print(f"  Accuracy : {test_acc * 100:.2f}%")
print(f"  F1 Score : {test_f1 * 100:.2f}%")

print("\n  ── Per-Class Report (Test) ──")
print(classification_report(y_test, y_test_pred, target_names=model.classes_))

print("\n[STEP 7] Generating Visualizations...")
plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(22, 22))
fig.patch.set_facecolor("#FAFAFA")

ax1 = fig.add_subplot(3, 3, 1)
plot_class_distribution(ax1, train_df["label"], "Training Set: Class Distribution")

ax2 = fig.add_subplot(3, 3, 2)
vc = train_df["label"].value_counts().reindex(CLASS_COLORS.keys(), fill_value=0)
ax2.pie(
    vc.values,
    labels=vc.index,
    autopct="%1.1f%%",
    colors=[CLASS_COLORS[c] for c in vc.index],
    startangle=90,
    wedgeprops={"edgecolor": "white", "linewidth": 1.5},
)
ax2.set_title("Training Set: Class Proportions", fontsize=11, fontweight="bold", pad=8)

ax3 = fig.add_subplot(3, 3, 3)
importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
top15 = importances.head(15).sort_values()
cmap = plt.cm.Blues(np.linspace(0.4, 0.9, len(top15)))
ax3.barh(top15.index, top15.values, color=cmap, edgecolor="white")
ax3.set_title("Top 15 Feature Importances", fontsize=11, fontweight="bold", pad=8)
ax3.set_xlabel("Importance Score")
ax3.tick_params(axis="y", labelsize=8)

ax4 = fig.add_subplot(3, 3, 4)
cm = confusion_matrix(y_test, y_test_pred, labels=model.classes_)
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_,
    ax=ax4,
    linewidths=0.5,
    linecolor="white",
    annot_kws={"size": 9, "weight": "bold"},
)
ax4.set_title("Confusion Matrix (Test Set)", fontsize=11, fontweight="bold", pad=8)
ax4.set_xlabel("Predicted Label")
ax4.set_ylabel("Actual Label")
ax4.tick_params(axis="x", rotation=25)

ax5 = fig.add_subplot(3, 3, 5)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
sns.heatmap(
    cm_norm,
    annot=True,
    fmt=".2f",
    cmap="RdYlGn",
    xticklabels=model.classes_,
    yticklabels=model.classes_,
    ax=ax5,
    linewidths=0.5,
    linecolor="white",
    vmin=0,
    vmax=1,
    annot_kws={"size": 9, "weight": "bold"},
)
ax5.set_title("Normalised Confusion Matrix", fontsize=11, fontweight="bold", pad=8)
ax5.set_xlabel("Predicted Label")
ax5.set_ylabel("Actual Label")
ax5.tick_params(axis="x", rotation=25)

ax6 = fig.add_subplot(3, 3, 6)
prec, rec, f1s, _ = precision_recall_fscore_support(
    y_test, y_test_pred, labels=model.classes_, zero_division=0
)
x = np.arange(len(model.classes_))
w = 0.25
ax6.bar(x - w, prec, w, label="Precision", color="#2196F3", edgecolor="white")
ax6.bar(x, rec, w, label="Recall", color="#4CAF50", edgecolor="white")
ax6.bar(x + w, f1s, w, label="F1-Score", color="#FF9800", edgecolor="white")
ax6.set_xticks(x)
ax6.set_xticklabels(model.classes_, rotation=15)
ax6.set_ylim(0, 1.12)
ax6.set_title("Precision / Recall / F1 per Class", fontsize=11, fontweight="bold", pad=8)
ax6.set_ylabel("Score")
ax6.legend(fontsize=8)

for i, (p, r, f) in enumerate(zip(prec, rec, f1s)):
    ax6.text(i - w, p + 0.01, f"{p:.2f}", ha="center", va="bottom", fontsize=7)
    ax6.text(i, r + 0.01, f"{r:.2f}", ha="center", va="bottom", fontsize=7)
    ax6.text(i + w, f + 0.01, f"{f:.2f}", ha="center", va="bottom", fontsize=7)

ax7 = fig.add_subplot(3, 3, 7)
if "src_bytes" in train_df.columns:
    plot_df = train_df[["label", "src_bytes"]].copy()
    for label, color in CLASS_COLORS.items():
        subset = plot_df.loc[plot_df["label"] == label, "src_bytes"]
        if len(subset) > 0:
            ax7.hist(
                np.log1p(subset.clip(upper=10000)),
                bins=40,
                alpha=0.55,
                color=color,
                label=label,
                density=True,
            )
    ax7.set_title("src_bytes Distribution by Class (log scale)", fontsize=11, fontweight="bold", pad=8)
    ax7.set_xlabel("log1p(src_bytes)")
    ax7.set_ylabel("Density")
    ax7.legend(fontsize=8)
else:
    ax7.axis("off")
    ax7.text(0.5, 0.5, "src_bytes column not found", ha="center", va="center")

ax8 = fig.add_subplot(3, 3, 8)
if "serror_rate" in train_df.columns:
    plot_df = train_df[["label", "serror_rate"]].copy()
    grp = [plot_df.loc[plot_df["label"] == cls, "serror_rate"].values for cls in model.classes_]
    bplot = ax8.boxplot(grp, tick_labels=model.classes_, patch_artist=True, notch=False)
    for patch, lbl in zip(bplot["boxes"], model.classes_):
        patch.set_facecolor(CLASS_COLORS.get(lbl, "#999999"))
        patch.set_alpha(0.75)
    ax8.set_title("SYN Error Rate by Class (DoS indicator)", fontsize=11, fontweight="bold", pad=8)
    ax8.set_xlabel("Attack Category")
    ax8.set_ylabel("serror_rate")
    ax8.tick_params(axis="x", rotation=15)
else:
    ax8.axis("off")
    ax8.text(0.5, 0.5, "serror_rate column not found", ha="center", va="center")

ax9 = fig.add_subplot(3, 3, 9)
ax9.axis("off")
ax9.set_xlim(0, 1)
ax9.set_ylim(0, 1)
ax9.add_patch(
    mpatches.FancyBboxPatch(
        (0.02, 0.02),
        0.96,
        0.96,
        boxstyle="round,pad=0.02",
        facecolor="#E3F2FD",
        edgecolor="#1565C0",
        linewidth=2,
    )
)
ax9.text(0.5, 0.93, "Model Summary", ha="center", va="top", fontsize=13, fontweight="bold", color="#1565C0")

summary = [
    ("Model", "Random Forest"),
    ("Estimators", f"{model.n_estimators} Trees"),
    ("Max Depth", f"{model.max_depth} Levels"),
    ("Train Samples", f"{len(X_tr):,}"),
    ("Val Samples", f"{len(X_val):,}"),
    ("Test Samples", f"{len(X_test):,}"),
    ("Val Accuracy", f"{val_acc * 100:.2f}%"),
    ("Test Accuracy", f"{test_acc * 100:.2f}%"),
    ("Val F1 Score", f"{val_f1 * 100:.2f}%"),
    ("Test F1 Score", f"{test_f1 * 100:.2f}%"),
    ("Classes", f"{len(model.classes_)} classes"),
    ("Features Used", f"{X_train.shape[1]}"),
]

for i, (key, val) in enumerate(summary):
    ypos = 0.85 - i * 0.065
    color = "#1B5E20" if ("Accuracy" in key or "F1" in key) else "#1A237E"
    ax9.text(0.08, ypos, f"{key}:", va="center", fontsize=9.2, fontweight="bold", color="#37474F")
    ax9.text(0.92, ypos, val, va="center", ha="right", fontsize=9.2, fontweight="bold", color=color)

plt.suptitle(
    "Network Intrusion Detection — Machine Learning Analysis\nCSA2518 ML Algorithms Lab",
    fontsize=16,
    fontweight="bold",
    y=0.98,
    color="#1A237E",
)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(OUTPUT_IMAGE, dpi=160, bbox_inches="tight", facecolor="#FAFAFA")
plt.close()

print(f"  Saved visualization: {OUTPUT_IMAGE.resolve()}")

print("\n[STEP 8] Sample Predictions (first 10 test records)")
print("   #   Actual       Predicted    Match")
print("  " + "-" * 40)

for i in range(10):
    actual = y_test.iloc[i]
    predicted = y_test_pred[i]
    match = "Yes" if actual == predicted else "No"
    print(f"  {i+1:<3} {actual:<12} {predicted:<12} {match}")

print_header("FINAL RESULTS SUMMARY")
print(f"Validation Accuracy : {val_acc * 100:.2f}%")
print(f"Test Accuracy       : {test_acc * 100:.2f}%")
print(f"Weighted F1 Score   : {test_f1 * 100:.2f}%")

print("\nPer-Class Performance")
print(f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("-" * 44)
for cls, p, r, f in zip(model.classes_, prec, rec, f1s):
    print(f"{cls:<12} {p:>10.4f} {r:>10.4f} {f:>10.4f}")

print("\nOutput saved to:")
print(f"  {OUTPUT_IMAGE.resolve()}")
print("=" * 65)
print("Project complete!")
print("=" * 65)