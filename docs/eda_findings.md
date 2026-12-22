# Exploratory data analysis findings

## Numeric summary and IQR flags

| column               |   min |    Q1 |   median |    Q3 |   max |   IQR_lower |   IQR_upper |   IQR_outliers |   skew |
|:---------------------|------:|------:|---------:|------:|------:|------------:|------------:|---------------:|-------:|
| order_value_inr      |  95   | 245   |    311   | 429   |  8874 |       -31   |       705   |            410 | 12.594 |
| delivery_distance_km |   0.4 |   2.4 |      3.7 |   5.4 |    14 |        -2.1 |         9.9 |            105 |  1.065 |
| actual_delivery_min  |  13   |  39   |     49   |  59   |   290 |         9   |        89   |            105 |  2.599 |
| restaurant_rating    |   2.5 |   3.8 |      4.1 |   4.4 |     5 |         2.9 |         5.3 |             23 | -0.144 |

The most skewed variable is **order_value_inr** because the eight injected INR 4,500–9,000 order values create a long right tail. IQR counts are flags only; high-value observations remain in the data because they may represent legitimate orders.

## Correlation with refund request

| feature              |   correlation |
|:---------------------|--------------:|
| actual_delivery_min  |        0.3323 |
| restaurant_rating    |       -0.12   |
| order_hour           |        0.0784 |
| items_count          |        0.0503 |
| avg_order_value_inr  |        0.0366 |
| orders_last_90d      |       -0.0364 |
| is_high_value_order  |        0.022  |
| customer_tenure_days |       -0.0175 |
| delivery_distance_km |        0.0161 |
| promised_eta_min     |        0.0143 |
| customer_age         |       -0.0072 |
| order_value_inr      |        0.0032 |

Correlation is association, not causation.

## Refund rate by city_tier

| city_tier   |   mean |   count |   refund_rate_pct |
|:------------|-------:|--------:|------------------:|
| Metro       |  0.101 |    3183 |            10.053 |
| Tier-2      |  0.131 |     817 |            13.097 |

## Refund rate by payment_mode

| payment_mode     |   mean |   count |   refund_rate_pct |
|:-----------------|-------:|--------:|------------------:|
| Card             |  0.108 |     743 |            10.767 |
| Cash on Delivery |  0.121 |     694 |            12.104 |
| UPI              |  0.101 |    2157 |            10.06  |
| Wallet           |  0.113 |     406 |            11.33  |

## Refund rate by weather

| weather   |   mean |   count |   refund_rate_pct |
|:----------|-------:|--------:|------------------:|
| Clear     |  0.097 |    3230 |             9.721 |
| Rain      |  0.147 |     770 |            14.675 |

