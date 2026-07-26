import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sns.set_style("whitegrid")

OUTPUT_DIR = r"C:\Users\awais\Downloads\Task1_Iris_Classification\Output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df1 = pd.read_csv(r"C:\Users\awais\Downloads\Task1_Iris_Classification\Iris.csv")
df1.drop(columns=["Id"], inplace=True)

feature_cols1 = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
target_names1 = sorted(df1["Species"].unique())

print("Dataset shape:", df1.shape)
print(df1.head())

print("Missing values:")
print(df1.isnull().sum())
print("Class balance:")
print(df1["Species"].value_counts())

g = sns.pairplot(df1, hue="Species", vars=feature_cols1, corner=True, palette="deep")
g.fig.suptitle("Iris Feature Pairplot", y=1.02)
g.savefig(os.path.join(OUTPUT_DIR, "pairplot.png"), dpi=150, bbox_inches="tight")
plt.close("all")

plt.figure(figsize=(6, 5))
sns.heatmap(df1[feature_cols1].corr(), annot=True, cmap="Reds", fmt=".2f",
            linewidths=0.5, linecolor="white", cbar_kws={"label": "Correlation"})
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=150)
plt.close()

le1 = LabelEncoder()
y1_encoded = le1.fit_transform(df1["Species"])

X1 = df1[feature_cols1]
y1 = y1_encoded

X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.2, random_state=42, stratify=y1
)

scaler = StandardScaler()
X1_train_s = scaler.fit_transform(X1_train)
X1_test_s = scaler.transform(X1_test)

models1 = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "SVM (RBF kernel)": SVC(kernel="rbf", probability=True),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

results1 = {}
best_name1, best_acc1, best_model1, best_preds1 = None, -1, None, None

for name, model in models1.items():
    model.fit(X1_train_s, y1_train)
    preds = model.predict(X1_test_s)
    acc = accuracy_score(y1_test, preds)
    results1[name] = acc
    print(f"=== {name} ===")
    print("Accuracy:", round(acc, 4))
    print(classification_report(y1_test, preds, target_names=le1.classes_))
    if acc > best_acc1:
        best_name1, best_acc1, best_model1, best_preds1 = name, acc, model, preds

print("Model comparison:", results1)
print(f"Best model: {best_name1} with accuracy {best_acc1:.4f}")

cm1 = confusion_matrix(y1_test, best_preds1)
plt.figure(figsize=(5, 4))
sns.heatmap(cm1, annot=True, fmt="d", cmap="Blues",
            xticklabels=le1.classes_, yticklabels=le1.classes_,
            linewidths=0.5, linecolor="white")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix — {best_name1} (acc={best_acc1:.2f})")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

rf1 = models1["Random Forest"]
importances1 = pd.Series(rf1.feature_importances_, index=feature_cols1).sort_values()
plt.figure(figsize=(6, 4))
importances1.plot(kind="barh", color="teal")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
plt.close()
