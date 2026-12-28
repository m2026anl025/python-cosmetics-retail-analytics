# Data Dictionary: Online Beauty & Skincare Retailer (synthetic)

All data is synthetic. Brands, customers and products are fictional. Currency is INR.
Coverage: **2024-01-01 to 2026-09-30**. Treat the data as a raw extract: it has NOT been cleaned.

## Files and keys

| File | Grain | Key | Joins to |
|---|---|---|---|
| customers.csv | one row per customer | customer_id | orders, web_events, reviews |
| products.csv | one row per product | product_id | order_items, web_events, reviews |
| orders.csv | one row per order | order_id | order_items, web_events (purchase events) |
| order_items.csv | one row per product line in an order | order_item_id | orders, products |
| web_events.csv | one row per site/app event | event_id | customers (nullable), products, orders |
| reviews.csv | one row per product review | review_id | customers, products |

## customers.csv
| Column | Description |
|---|---|
| customer_id | Customer identifier (C#####). Internal test accounts start with T. |
| signup_date | Account creation date (text) |
| age | Age in years at extract |
| gender | Self-reported gender label |
| city | City of residence (free text) |
| skin_type | Self-reported: Oily, Dry, Combination, Sensitive, Normal |
| acquisition_channel | Where the customer first came from |
| email_opt_in | Whether marketing emails were accepted at signup |
| loyalty_join_date | Date the customer joined the loyalty programme; blank if never |

## products.csv
| Column | Description |
|---|---|
| product_id, product_name, brand | Product identifiers |
| category, sub_category | Skincare, Makeup, Fragrance, Body Care, Hair Care and their sub-types |
| mrp | List price in INR at launch (text in some rows) |
| unit_cost | Cost of goods per unit, INR |
| size | Pack size in ml (g for lipstick, kajal, mascara) |
| skin_type_target | Skin type the product is formulated for ("All" = any) |
| spf | SPF value, 0 if none |
| is_vegan, is_fragrance_free | Product attribute flags |
| launch_date, discontinued_date | Availability window; blank discontinued_date = still sold |

## orders.csv
| Column | Description |
|---|---|
| order_id, customer_id | Identifiers |
| order_date | Order timestamp (text) |
| order_status | Delivered, Returned or Cancelled |
| order_channel | App, Website, Marketplace, Store |
| payment_method | UPI, Credit Card, Debit Card, COD, Wallet |
| coupon_code | Coupon used, if any |
| discount_pct | Order-level discount percentage applied to all lines |
| shipping_fee | INR |
| order_total | Amount charged after discount, including shipping |

## order_items.csv
| Column | Description |
|---|---|
| order_item_id, order_id, product_id | Identifiers |
| quantity | Units ordered |
| unit_price | Price per unit at the time of order, before discount |
| return_reason | Populated only for returned orders |

## web_events.csv
Only App and Website orders have browsing history. Marketplace and Store orders do not.
| Column | Description |
|---|---|
| event_id, session_id | Identifiers |
| customer_id | Blank when the visitor was not logged in |
| event_ts | Event timestamp (text, UTC) |
| event_type | page_view, search, product_view, wishlist_add, add_to_cart, checkout_start, purchase |
| product_id | Product involved, if any |
| order_id | Set on purchase events |
| device, traffic_source | Context of the session |

## reviews.csv
| Column | Description |
|---|---|
| review_id, customer_id, product_id | Identifiers |
| rating | 1 to 5 stars |
| review_text | Free text, may be blank |
| review_date | Date review was posted (text) |
