# Workora Data Analytics Task 2 — Customer Churn Analysis
# Install: pip install pandas numpy matplotlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("zephyrlink_customers_nov2026.csv", parse_dates=["SignupDate", "ChurnDate"])
AS_OF = pd.Timestamp("2026-11-30")
df["TenureBand"] = pd.cut(df["TenureMonths"], [-1, 6, 12, 24, np.inf], labels=["0-6", "7-12", "13-24", "25+"])

# Data checks
expected = df["MonthlyChargeINR"] * df["TenureMonths"]
checks = {
    "duplicate CustomerID": df.CustomerID.duplicated().sum(),
    "churn/date status mismatches": ((df.Churned.eq("Yes") & df.ChurnDate.isna()) | (df.Churned.eq("No") & df.ChurnDate.notna())).sum(),
    "invalid churn dates": (df.ChurnDate.notna() & ((df.ChurnDate < df.SignupDate) | (df.ChurnDate > AS_OF))).sum(),
    "charges outside 5% tolerance": ((df.TotalChargesINR - expected).abs() > .05 * expected).sum(),
}
print(checks)

# Overall churn and monthly churn (Dec 2025–Nov 2026)
print("Overall churn:", df.Churned.eq("Yes").mean())
rows=[]
for start in pd.date_range("2025-12-01", "2026-11-01", freq="MS"):
    end = start + pd.offsets.MonthBegin(1)
    active_at_start = ((df.SignupDate < start) & (df.ChurnDate.isna() | (df.ChurnDate >= start))).sum()
    left = (df.ChurnDate.ge(start) & df.ChurnDate.lt(end))
    rows.append({"Month": start, "Active at start": active_at_start, "Left": int(left.sum()),
                 "Monthly churn rate": left.sum()/active_at_start,
                 "MRR lost": df.loc[left, "MonthlyChargeINR"].sum()})
monthly = pd.DataFrame(rows)
print(monthly.to_string(index=False))

# MRR, ARPU, CLV (60% gross margin)
active = df[df.Churned.eq("No")]
mrr = active.MonthlyChargeINR.sum()
arpu = mrr / len(active)
monthly_churn = monthly.Left.sum() / monthly["Active at start"].sum()
clv = arpu * .60 / monthly_churn
print({"MRR":mrr, "ARPU":arpu, "12-month weighted monthly churn":monthly_churn,
       "Expected lifetime months":1/monthly_churn, "CLV INR":clv, "12-month MRR lost":monthly["MRR lost"].sum()})

# Churn by group: report rate and group size
def churn_by(col):
    out = df.groupby(col).Churned.agg(Customers="size", Left=lambda s:s.eq("Yes").sum())
    out["Churn rate"] = out.Left/out.Customers
    return out.sort_values("Churn rate", ascending=False)
for col in ["ContractType", "TenureBand", "PaymentMethod"]:
    print("\n", col, "\n", churn_by(col))

# Charts: bar chart, box plot, heatmap and monthly line chart
for col in ["ContractType", "TenureBand", "PaymentMethod"]:
    t=churn_by(col).sort_values("Churn rate", ascending=False)
    ax=(t["Churn rate"]*100).plot(kind="bar", title=f"Churn rate by {col}")
    ax.set_ylabel("Churn rate (%)"); plt.tight_layout(); plt.show()

df.boxplot(column="TenureMonths", by="Churned"); plt.title("Tenure distribution: churned vs active"); plt.suptitle(""); plt.show()
heat=df.pivot_table(index="ContractType", columns="PaymentMethod", values="Churned", aggfunc=lambda s:s.eq("Yes").mean())
plt.imshow(heat*100, aspect="auto", cmap="YlOrRd"); plt.xticks(range(len(heat.columns)),heat.columns,rotation=20); plt.yticks(range(len(heat.index)),heat.index); plt.colorbar(label="Churn rate (%)"); plt.title("Churn by contract type and payment method"); plt.show()
monthly.plot(x="Month",y="Monthly churn rate",marker="o",title="Monthly churn rate"); plt.show()
