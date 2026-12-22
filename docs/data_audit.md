# Data audit

Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0.

Raw shape: (4080, 21); duplicate rows: 80.

## Missing values

| column               |   missing |
|:---------------------|----------:|
| order_id             |         0 |
| customer_id          |         0 |
| order_date           |         0 |
| order_hour           |         0 |
| city                 |         0 |
| city_tier            |         0 |
| cuisine_category     |         0 |
| membership_level     |         0 |
| payment_mode         |         0 |
| weather              |         0 |
| items_count          |         0 |
| order_value_inr      |         0 |
| delivery_distance_km |         0 |
| promised_eta_min     |         0 |
| actual_delivery_min  |         0 |
| restaurant_rating    |       169 |
| customer_age         |       195 |
| customer_tenure_days |         0 |
| orders_last_90d      |         0 |
| avg_order_value_inr  |         0 |
| refund_requested     |         0 |

## Column data types

'+table(dtype_table)+'

## Numeric describe

'+table(audit['describe'].round(3).reset_index())+'

## Cleaning decisions

Exact duplicate rows were removed, retaining the first occurrence. `order_date` was parsed with `%d-%m-%Y`. Missing `restaurant_rating` values were imputed with the raw unique-order median 4.1, and missing `customer_age` values with median 41; medians are robust to skew and preserve rows. The `order_value_inr` IQR upper fence is INR 705 (Q3 + 1.5 × IQR), flagging 410 orders (about 10.25%). Only eight injected values are extreme INR 4,500–9,000 outliers; the wider IQR flag is not a reason to delete legitimate high-value orders. `is_high_value_order` marks values above that same IQR fence. `distance_band` uses fixed edges [0, 2, 5, 8, 11, 14.01] km and labels Very short, Short, Medium, Long, Very long. `membership_level_code` maps Basic=0, Silver=1, Gold=2; alphabetical integer encoding would invent an order unrelated to the business hierarchy. One-hot encoding is used for nominal categories. Feature statistics are computed on all rows by design, a known simplification noted in the assignment. After cleaning: 4,000 rows, unique `order_id`, zero missing cells. Raw generator files are immutable.

## Feature engineering outputs

`orders_features.csv` includes `order_month`, `order_dayofweek`, `is_weekend`, `delay_min`, `delay_ratio`, `value_per_item`, the manually binned `distance_band`, and ordinal `membership_level_code` (Basic=0, Silver=1, Gold=2). It one-hot encodes `city_tier`, `cuisine_category`, `payment_mode` and `weather`, while retaining `customer_id`, `order_id` and `refund_requested` for joins and the target. Scaling is deliberately not performed here; the modelling pipeline fits its scaler on training data only. Segment labels are one-hot encoded separately in Part B.
