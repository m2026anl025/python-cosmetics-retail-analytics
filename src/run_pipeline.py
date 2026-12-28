"""End-to-end pipeline: clean -> insights -> features -> models -> outputs.

Usage (from the repository root):
    python src/run_pipeline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cleaning import clean_all, load_raw          # noqa: E402
from features import CUTOFF, build_customer_features  # noqa: E402
from modelling import train_models                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS, IMAGES = ROOT / "data", ROOT / "results", ROOT / "images"
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 150, "axes.titlesize": 12, "axes.labelsize": 10})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMAGES / name, bbox_inches="tight")
    plt.close(fig)
    print("chart:", name)


def main():
    RESULTS.mkdir(exist_ok=True)
    IMAGES.mkdir(exist_ok=True)
    raw = load_raw(DATA)
    clean, audit = clean_all(raw)
    audit.to_csv(RESULTS / "data_quality_audit.csv", index=False)

    customers, products = clean["customers"], clean["products"]
    orders, items, reviews = clean["orders"], clean["order_items"], clean["reviews"]
    delivered = orders.loc[orders["is_delivered"]]

    # ------------------------------------------------------------------- KPIs
    orders_per_customer = delivered.groupby("customer_id").size()
    repeat_customers = (orders_per_customer >= 2).sum()
    kpis = {
        "raw_customers": len(raw["customers"]),
        "customers_after_cleaning": len(customers),
        "products": len(products),
        "orders_after_cleaning": len(orders),
        "delivered_orders": len(delivered),
        "returned_orders": int(orders["is_returned"].sum()),
        "cancelled_orders": int((orders["order_status"] == "Cancelled").sum()),
        "delivered_revenue_inr": round(float(delivered["order_total"].sum()), 2),
        "avg_order_value_inr": round(float(delivered["order_total"].mean()), 2),
        "median_order_value_inr": round(float(delivered["order_total"].median()), 2),
        "customers_who_purchased": int(orders_per_customer.size),
        "repeat_customers": int(repeat_customers),
        "repeat_rate_pct": round(float(repeat_customers / orders_per_customer.size * 100), 2),
        "return_rate_pct": round(float(orders["is_returned"].mean() * 100), 2),
        "avg_rating": round(float(reviews["rating"].mean()), 3),
        "reviews": len(reviews),
        "order_date_min": str(orders["order_date"].min().date()),
        "order_date_max": str(orders["order_date"].max().date()),
    }
    pd.DataFrame([{"metric": k, "value": v} for k, v in kpis.items()]) \
        .to_csv(RESULTS / "kpi_summary.csv", index=False)

    # ------------------------------------------------------- category / brand
    lines = (items.merge(delivered[["order_id", "customer_id", "discount_pct"]], on="order_id")
                  .merge(products[["product_id", "category", "brand", "unit_cost"]],
                         on="product_id"))
    lines["net_line_value"] = lines["line_value"] * (1 - lines["discount_pct"] / 100)
    lines["line_cost"] = lines["quantity"] * lines["unit_cost"]

    category = lines.groupby("category").agg(
        units=("quantity", "sum"), orders=("order_id", "nunique"),
        gross_line_value_inr=("line_value", "sum"),
        net_line_value_inr=("net_line_value", "sum"),
        cost_inr=("line_cost", "sum")).reset_index()
    category["gross_margin_pct"] = ((category["net_line_value_inr"] - category["cost_inr"])
                                    / category["net_line_value_inr"] * 100).round(2)
    category["revenue_share_pct"] = (category["net_line_value_inr"]
                                     / category["net_line_value_inr"].sum() * 100).round(2)
    category = category.sort_values("net_line_value_inr", ascending=False)
    category.to_csv(RESULTS / "category_summary.csv", index=False)

    brand = lines.groupby("brand").agg(
        units=("quantity", "sum"), orders=("order_id", "nunique"),
        net_line_value_inr=("net_line_value", "sum")).reset_index() \
        .sort_values("net_line_value_inr", ascending=False)
    brand.to_csv(RESULTS / "brand_summary.csv", index=False)

    # ---------------------------------------------------- acquisition channel
    cust_orders = delivered.groupby("customer_id").agg(
        n_orders=("order_id", "count"), spend=("order_total", "sum")).reset_index()
    acq = customers[["customer_id", "acquisition_channel"]].merge(
        cust_orders, on="customer_id", how="left")
    acq["purchased"] = acq["n_orders"].notna()
    acq["repeat"] = acq["n_orders"] >= 2
    channel = acq.groupby("acquisition_channel").agg(
        customers=("customer_id", "count"), buyers=("purchased", "sum"),
        repeat_buyers=("repeat", "sum"), revenue_inr=("spend", "sum")).reset_index()
    channel["conversion_pct"] = (channel["buyers"] / channel["customers"] * 100).round(2)
    channel["repeat_rate_pct"] = (channel["repeat_buyers"] / channel["buyers"] * 100).round(2)
    channel["revenue_per_customer_inr"] = (channel["revenue_inr"] / channel["customers"]).round(2)
    channel = channel.sort_values("revenue_per_customer_inr", ascending=False)
    channel.to_csv(RESULTS / "acquisition_channel_summary.csv", index=False)

    order_channel = orders.groupby("order_channel").agg(
        orders=("order_id", "count"), delivered=("is_delivered", "sum"),
        return_rate_pct=("is_returned", lambda s: round(s.mean() * 100, 2)),
        delivered_revenue_inr=("order_total", lambda s: 0)).reset_index()
    rev = delivered.groupby("order_channel")["order_total"].sum()
    order_channel["delivered_revenue_inr"] = order_channel["order_channel"].map(rev).round(2)
    order_channel["avg_order_value_inr"] = (order_channel["delivered_revenue_inr"]
                                            / order_channel["delivered"]).round(2)
    order_channel.to_csv(RESULTS / "order_channel_summary.csv", index=False)

    # ------------------------------------------------------------- discounting
    first_orders = delivered.sort_values("order_date").groupby("customer_id").first().reset_index()
    later = delivered.groupby("customer_id").size().rename("total_orders")
    first_orders = first_orders.join(later, on="customer_id")
    first_orders["became_repeat"] = first_orders["total_orders"] >= 2
    first_orders["discount_band"] = pd.cut(
        first_orders["discount_pct"], bins=[-1, 0, 10, 20, 40],
        labels=["No discount", "1-10%", "11-20%", "21-40%"])
    discount = first_orders.groupby("discount_band", observed=True).agg(
        customers=("customer_id", "count"),
        repeat_rate_pct=("became_repeat", lambda s: round(s.mean() * 100, 2)),
        avg_first_order_inr=("order_total", lambda s: round(s.mean(), 2))).reset_index()
    discount.to_csv(RESULTS / "discount_vs_repeat.csv", index=False)

    # ----------------------------------------------------------------- returns
    returned_lines = items.merge(
        orders.loc[orders["is_returned"], ["order_id"]], on="order_id") \
        .merge(products[["product_id", "category"]], on="product_id")
    returns = returned_lines.groupby("category").agg(
        returned_lines=("order_item_id", "count")).reset_index()
    all_lines = lines.groupby("category").size().rename("delivered_lines").reset_index()
    returns = returns.merge(all_lines, on="category", how="right").fillna(0)
    returns["return_lines_per_100_delivered"] = (
        returns["returned_lines"] / returns["delivered_lines"] * 100).round(2)
    returns = returns.sort_values("return_lines_per_100_delivered", ascending=False)
    returns.to_csv(RESULTS / "returns_by_category.csv", index=False)
    reason = items["return_reason"].value_counts(dropna=True).rename_axis("return_reason") \
        .reset_index(name="lines")
    reason.to_csv(RESULTS / "return_reasons.csv", index=False)

    # ------------------------------------------------------------------- charts
    monthly = delivered.set_index("order_date").resample("ME").agg(
        revenue=("order_total", "sum"), orders=("order_id", "count")).reset_index()
    monthly = monthly.loc[monthly["order_date"] <= "2026-09-30"]
    fig, ax1 = plt.subplots(figsize=(10, 4.2))
    ax1.bar(monthly["order_date"], monthly["orders"], width=22, alpha=0.35, label="Delivered orders")
    ax1.set_ylabel("Delivered orders")
    ax2 = ax1.twinx()
    ax2.plot(monthly["order_date"], monthly["revenue"] / 1e5, color="#c0392b",
             marker="o", ms=3, label="Revenue (₹ lakh)")
    ax2.set_ylabel("Revenue (₹ lakh)")
    ax1.set_title("Monthly delivered orders and revenue")
    save(fig, "monthly_orders_revenue.png")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.barplot(data=category, x="net_line_value_inr", y="category", ax=ax)
    ax.set_xlabel("Net line value after discount (₹)")
    ax.set_ylabel("")
    ax.set_title("Revenue by product category (delivered orders)")
    for i, v in enumerate(category["revenue_share_pct"]):
        ax.text(category["net_line_value_inr"].iloc[i], i, f"  {v:.1f}%", va="center")
    save(fig, "category_revenue.png")

    fig, ax = plt.subplots(figsize=(9, 4.4))
    plot_ch = channel.sort_values("repeat_rate_pct")
    sns.barplot(data=plot_ch, x="repeat_rate_pct", y="acquisition_channel", ax=ax)
    ax.set_xlabel("Repeat buyers as % of buyers")
    ax.set_ylabel("")
    ax.set_title("Repeat-purchase rate by acquisition channel")
    save(fig, "repeat_rate_by_acquisition_channel.png")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.barplot(data=returns, x="return_lines_per_100_delivered", y="category", ax=ax)
    ax.set_xlabel("Returned lines per 100 delivered lines")
    ax.set_ylabel("")
    ax.set_title("Return intensity by category")
    save(fig, "returns_by_category.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sns.barplot(data=discount, x="discount_band", y="repeat_rate_pct", ax=ax)
    ax.set_xlabel("Discount on first delivered order")
    ax.set_ylabel("Became a repeat buyer (%)")
    ax.set_title("First-order discount vs becoming a repeat buyer")
    save(fig, "discount_vs_repeat.png")

    # ------------------------------------------------------- features + models
    features = build_customer_features(clean, cutoff=CUTOFF)
    features.to_csv(RESULTS / "customer_features.csv", index=False)
    comparison, importances, roc, info = train_models(features)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)
    importances.to_csv(RESULTS / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, (fpr, tpr) in roc.items():
        auc = comparison.loc[comparison["model"] == name, "roc_auc"].iloc[0]
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Predicting a purchase in the next 6 months — ROC curves")
    ax.legend(loc="lower right")
    save(fig, "roc_curves.png")

    top = importances.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=top, x="importance", y="source_feature", ax=ax)
    ax.set_xlabel("Random-forest importance (share)")
    ax.set_ylabel("")
    ax.set_title("What drives the repeat-purchase prediction")
    save(fig, "feature_importance.png")

    summary = {"kpis": kpis, "model_info": info,
               "models": comparison.to_dict("records"),
               "top_features": importances.head(8).to_dict("records"),
               "category": category.to_dict("records"),
               "channel": channel.to_dict("records"),
               "discount": discount.to_dict("records"),
               "returns": returns.to_dict("records"),
               "return_reasons": reason.to_dict("records"),
               "brand_top5": brand.head(5).to_dict("records"),
               "order_channel": order_channel.to_dict("records")}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
