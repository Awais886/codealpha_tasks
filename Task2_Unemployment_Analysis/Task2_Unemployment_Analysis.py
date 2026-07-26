import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

OUTPUT_DIR = r"C:\Users\awais\Downloads\Task2_Unemployment_Analysis\Output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df2 = pd.read_csv(r"C:\Users\awais\Downloads\Unemployment rate.csv")
df2.columns = [c.strip() for c in df2.columns]

df2.rename(columns={
    "Estimated Unemployment Rate (%)": "Unemployment_Rate",
    "Estimated Employed": "Employed",
    "Estimated Labour Participation Rate (%)": "Labour_Participation_Rate",
}, inplace=True)

for col in df2.select_dtypes(include="object").columns:
    df2[col] = df2[col].str.strip()

df2["Date"] = pd.to_datetime(df2["Date"], format="%d-%m-%Y")
df2["Month"] = df2["Date"].dt.month_name()
df2["Month_Num"] = df2["Date"].dt.month

zone_candidates = [c for c in df2.columns if c.startswith("Region") and c != "Region"]
zone_col = zone_candidates[0] if zone_candidates else None

print("Shape:", df2.shape)
print("States covered:", df2["Region"].nunique())
print("Date range:", df2["Date"].min(), "to", df2["Date"].max())
print(df2.head())

print("Missing values:")
print(df2.isnull().sum())
print("Summary statistics:")
print(df2["Unemployment_Rate"].describe())

monthly_national = df2.groupby("Date", as_index=False)["Unemployment_Rate"].mean()

plt.figure(figsize=(10, 5))
plt.plot(monthly_national["Date"], monthly_national["Unemployment_Rate"],
         marker="o", color="crimson", linewidth=2)
plt.axvspan(pd.Timestamp("2020-03-25"), pd.Timestamp("2020-05-31"),
            color="grey", alpha=0.25, label="National Covid-19 Lockdown")
plt.title("India: Average Monthly Unemployment Rate (2020)")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "national_trend_covid.png"), dpi=150)
plt.close()

pre_lockdown = df2[df2["Date"] < "2020-03-25"]["Unemployment_Rate"].mean()
during_lockdown = df2[(df2["Date"] >= "2020-03-25") & (df2["Date"] <= "2020-05-31")]["Unemployment_Rate"].mean()
post_lockdown = df2[df2["Date"] > "2020-05-31"]["Unemployment_Rate"].mean()

print(f"Avg unemployment BEFORE lockdown: {pre_lockdown:.2f}%")
print(f"Avg unemployment DURING lockdown: {during_lockdown:.2f}%")
print(f"Avg unemployment AFTER lockdown:  {post_lockdown:.2f}%")
print(f"Increase during lockdown vs before: {during_lockdown - pre_lockdown:+.2f} percentage points")

state_avg = df2.groupby("Region", as_index=False)["Unemployment_Rate"].mean().sort_values(
    "Unemployment_Rate", ascending=False
)

plt.figure(figsize=(8, 10))
sns.barplot(data=state_avg, y="Region", x="Unemployment_Rate", hue="Region",
            palette="rocket", legend=False)
plt.title("Average Unemployment Rate by State (2020)")
plt.xlabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "statewise_avg_unemployment.png"), dpi=150)
plt.close()

print("Top 5 states with highest average unemployment:")
print(state_avg.head())
print("Top 5 states with lowest average unemployment:")
print(state_avg.tail())

zone_trend = df2.groupby([zone_col, "Date"], as_index=False)["Unemployment_Rate"].mean()
plt.figure(figsize=(11, 6))
sns.lineplot(data=zone_trend, x="Date", y="Unemployment_Rate", hue=zone_col, marker="o")
plt.title("Unemployment Rate Trend by Zone")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "zone_trend.png"), dpi=150)
plt.close()

zone_avg = df2.groupby(zone_col, as_index=False)["Unemployment_Rate"].mean().sort_values(
    "Unemployment_Rate", ascending=False
)
print(f"Average unemployment by zone ({zone_col}):")
print(zone_avg)

plt.figure(figsize=(6, 5))
sns.scatterplot(data=df2, x="Labour_Participation_Rate", y="Unemployment_Rate",
                 hue=zone_col, alpha=0.7)
plt.title("Labour Participation Rate vs Unemployment Rate")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "participation_vs_unemployment.png"), dpi=150)
plt.close()

print("Correlation (Labour Participation vs Unemployment):",
      round(df2["Labour_Participation_Rate"].corr(df2["Unemployment_Rate"]), 3))

month_order = df2.sort_values("Date")["Month"].unique()
plt.figure(figsize=(10, 5))
sns.boxplot(data=df2, x="Month", y="Unemployment_Rate", order=month_order, hue="Month",
            palette="viridis", legend=False)
plt.title("Distribution of Unemployment Rate Across States, by Month")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "monthly_boxplot.png"), dpi=150)
plt.close()

plt.figure(figsize=(5, 4))
sns.heatmap(df2[["Unemployment_Rate", "Employed", "Labour_Participation_Rate"]].corr(),
            annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=150)
plt.close()
