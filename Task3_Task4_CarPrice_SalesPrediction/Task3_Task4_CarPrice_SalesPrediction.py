import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_style("whitegrid")

TASK3_DIR = r"C:\Users\awais\Downloads\Task3_Task4_CarPrice_SalesPrediction\Task3 Output"
TASK4_DIR = r"C:\Users\awais\Downloads\Task3_Task4_CarPrice_SalesPrediction\Task4 Output"
os.makedirs(TASK3_DIR, exist_ok=True)
os.makedirs(TASK4_DIR, exist_ok=True)

df3 = pd.read_csv(r"C:\Users\awais\Downloads\car_data.csv")
print("Shape:", df3.shape)
print(df3.head())

print("Missing values:")
print(df3.isnull().sum())
print("Dtypes:")
print(df3.dtypes)

CURRENT_YEAR = 2020
df3["Car_Age"] = CURRENT_YEAR - df3["Year"]
df3.drop(columns=["Year", "Car_Name"], inplace=True)

plt.figure(figsize=(6, 4))
sns.histplot(df3["Selling_Price"], bins=25, kde=True, color="steelblue")
plt.title("Distribution of Selling Price (Lakh INR)")
plt.tight_layout()
plt.savefig(os.path.join(TASK3_DIR, "price_distribution.png"), dpi=150)
plt.close()

plt.figure(figsize=(6, 5))
sns.heatmap(df3.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(TASK3_DIR, "correlation_heatmap.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["Fuel_Type", "Seller_Type", "Transmission"]):
    sns.boxplot(data=df3, x=col, y="Selling_Price", ax=ax)
    ax.set_title(f"Selling Price by {col}")
plt.tight_layout()
plt.savefig(os.path.join(TASK3_DIR, "categorical_boxplots.png"), dpi=150)
plt.close()

df3_encoded = pd.get_dummies(df3, columns=["Fuel_Type", "Seller_Type", "Transmission"],
                              drop_first=True)

X3 = df3_encoded.drop(columns=["Selling_Price"])
y3 = df3_encoded["Selling_Price"]

X3_train, X3_test, y3_train, y3_test = train_test_split(
    X3, y3, test_size=0.2, random_state=42
)

models3 = {
    "Linear Regression": LinearRegression(),
    "Lasso Regression": Lasso(alpha=0.5),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=300, random_state=42),
}

results3 = []
best_name3, best_r2_3, best_model3, best_preds3 = None, -np.inf, None, None

for name, model in models3.items():
    model.fit(X3_train, y3_train)
    preds = model.predict(X3_test)
    mae = mean_absolute_error(y3_test, preds)
    rmse = np.sqrt(mean_squared_error(y3_test, preds))
    r2 = r2_score(y3_test, preds)
    results3.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
    print(f"=== {name} ===")
    print(f"MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2:.3f}")
    if r2 > best_r2_3:
        best_name3, best_r2_3, best_model3, best_preds3 = name, r2, model, preds

results3_df = pd.DataFrame(results3).sort_values("R2", ascending=False)
print("Model comparison:")
print(results3_df)
print(f"Best model: {best_name3} (R2={best_r2_3:.3f})")

plt.figure(figsize=(6, 6))
plt.scatter(y3_test, best_preds3, alpha=0.6, color="darkorange")
lims3 = [min(y3_test.min(), best_preds3.min()), max(y3_test.max(), best_preds3.max())]
plt.plot(lims3, lims3, "k--", label="Perfect Prediction")
plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title(f"Actual vs Predicted — {best_name3} (R2={best_r2_3:.2f})")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(TASK3_DIR, "actual_vs_predicted.png"), dpi=150)
plt.close()

rf3 = models3["Random Forest Regressor"]
importances3 = pd.Series(rf3.feature_importances_, index=X3.columns).sort_values()
plt.figure(figsize=(7, 5))
importances3.plot(kind="barh", color="seagreen")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig(os.path.join(TASK3_DIR, "feature_importance.png"), dpi=150)
plt.close()

# TASK 4

df4 = pd.read_csv(r"C:\Users\awais\Downloads\Advertising.csv", index_col=0)
print("Shape:", df4.shape)
print(df4.head())
print(df4.describe())

g4 = sns.pairplot(df4, x_vars=["TV", "Radio", "Newspaper"], y_vars="Sales",
                   height=4, kind="reg")
g4.fig.suptitle("Advertising Spend vs Sales", y=1.03)
g4.savefig(os.path.join(TASK4_DIR, "spend_vs_sales.png"), dpi=150, bbox_inches="tight")
plt.close("all")

plt.figure(figsize=(5, 4))
sns.heatmap(df4.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(TASK4_DIR, "correlation_heatmap.png"), dpi=150)
plt.close()

print("Correlation with Sales:")
print(df4.corr()["Sales"].sort_values(ascending=False))

X4 = df4[["TV", "Radio", "Newspaper"]]
y4 = df4["Sales"]

X4_train, X4_test, y4_train, y4_test = train_test_split(
    X4, y4, test_size=0.2, random_state=42
)

models4 = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=300, random_state=42),
}

results4 = []
best_name4, best_r2_4, best_model4, best_preds4 = None, -np.inf, None, None

for name, model in models4.items():
    model.fit(X4_train, y4_train)
    preds = model.predict(X4_test)
    mae = mean_absolute_error(y4_test, preds)
    rmse = np.sqrt(mean_squared_error(y4_test, preds))
    r2 = r2_score(y4_test, preds)
    results4.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
    print(f"=== {name} ===")
    print(f"MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2:.3f}")
    if r2 > best_r2_4:
        best_name4, best_r2_4, best_model4, best_preds4 = name, r2, model, preds

results4_df = pd.DataFrame(results4).sort_values("R2", ascending=False)
print("Model comparison:")
print(results4_df)
print(f"Best model: {best_name4} (R2={best_r2_4:.3f})")

lr4 = models4["Linear Regression"]
coef_df4 = pd.Series(lr4.coef_, index=X4.columns).sort_values(ascending=False)
print("Linear Regression coefficients (effect per unit ad spend):")
print(coef_df4)
print(f"Intercept: {lr4.intercept_:.3f}")

plt.figure(figsize=(6, 6))
plt.scatter(y4_test, best_preds4, alpha=0.7, color="crimson")
lims4 = [min(y4_test.min(), best_preds4.min()), max(y4_test.max(), best_preds4.max())]
plt.plot(lims4, lims4, "k--", label="Perfect Prediction")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title(f"Actual vs Predicted Sales — {best_name4} (R2={best_r2_4:.2f})")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(TASK4_DIR, "actual_vs_predicted.png"), dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
coef_df4.plot(kind="barh", color="purple")
plt.title("Linear Regression Coefficients by Channel")
plt.xlabel("Sales increase per unit ad spend")
plt.tight_layout()
plt.savefig(os.path.join(TASK4_DIR, "channel_impact.png"), dpi=150)
plt.close()
