"""Leak-safe customer features.

Features describe each customer using only activity on or before the cutoff
date. The target looks strictly after the cutoff: did the customer place at
least one delivered order in the following six months? Keeping the two
windows disjoint is what makes the model honest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CUTOFF = pd.Timestamp("2026-03-31")
TARGET_END = pd.Timestamp("2026-09-30")


def build_customer_features(clean: dict[str, pd.DataFrame],
                            cutoff: pd.Timestamp = CUTOFF,
                            target_end: pd.Timestamp = TARGET_END) -> pd.DataFrame:
    customers, orders = clean["customers"], clean["orders"]
    items, products, reviews = clean["order_items"], clean["products"], clean["reviews"]

    history = orders.loc[orders["order_date"] <= cutoff]
    delivered = history.loc[history["is_delivered"]]
    future = orders.loc[(orders["order_date"] > cutoff)
                        & (orders["order_date"] <= target_end)
                        & orders["is_delivered"]]

    # One row per customer who had signed up by the cutoff.
    base = customers.loc[customers["signup_date"] <= cutoff,
                         ["customer_id", "signup_date", "age", "gender", "city",
                          "skin_type", "acquisition_channel", "email_opt_in",
                          "is_loyalty_member"]].copy()
    base["tenure_days"] = (cutoff - base["signup_date"]).dt.days

    # RFM-style behaviour from delivered orders before the cutoff.
    rfm = delivered.groupby("customer_id").agg(
        n_orders=("order_id", "count"),
        total_spend=("order_total", "sum"),
        avg_order_value=("order_total", "mean"),
        last_order_date=("order_date", "max"),
        first_order_date=("order_date", "min"),
        avg_discount_pct=("discount_pct", "mean"),
        coupon_share=("coupon_code", lambda s: s.notna().mean()),
        n_channels=("order_channel", "nunique"),
    )
    rfm["recency_days"] = (cutoff - rfm["last_order_date"]).dt.days
    rfm["customer_lifetime_days"] = (rfm["last_order_date"] - rfm["first_order_date"]).dt.days
    rfm = rfm.drop(columns=["last_order_date", "first_order_date"])

    # Returns and cancellations across all pre-cutoff orders.
    outcomes = history.groupby("customer_id").agg(
        return_rate=("is_returned", "mean"),
        cancel_rate=("order_status", lambda s: (s == "Cancelled").mean()),
    )

    # Basket breadth: categories / brands bought before the cutoff.
    basket = (items.merge(delivered[["order_id", "customer_id"]], on="order_id")
                   .merge(products[["product_id", "category", "brand"]], on="product_id"))
    breadth = basket.groupby("customer_id").agg(
        n_categories=("category", "nunique"),
        n_brands=("brand", "nunique"),
        avg_basket_units=("quantity", "mean"),
    )

    # Review behaviour before the cutoff.
    past_reviews = reviews.loc[reviews["review_date"] <= cutoff]
    review_feats = past_reviews.groupby("customer_id").agg(
        n_reviews=("review_id", "count"),
        avg_rating_given=("rating", "mean"),
    )

    features = (base.set_index("customer_id")
                    .join(rfm).join(outcomes).join(breadth).join(review_feats)
                    .reset_index())

    count_cols = ["n_orders", "total_spend", "n_channels", "n_categories",
                  "n_brands", "n_reviews"]
    features[count_cols] = features[count_cols].fillna(0)
    features["has_purchased"] = (features["n_orders"] > 0).astype(int)
    features["is_repeat_buyer"] = (features["n_orders"] >= 2).astype(int)
    features["spend_per_month"] = features["total_spend"] / (features["tenure_days"] / 30.44).clip(lower=1)

    buyers = set(future["customer_id"])
    features["target_purchase_next_6m"] = features["customer_id"].isin(buyers).astype(int)
    return features
