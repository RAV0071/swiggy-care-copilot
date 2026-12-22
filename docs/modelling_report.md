# Refund-risk modelling report

## Customer segments

K-means used standardized customer tenure, order frequency and average order value. The order-level modelling table joins segment labels by `customer_id`; the nominal segment labels are one-hot encoded for modelling rather than treated as an ordered number. The selected K is 3 because it had the highest silhouette score among K=2..6; inertia decreases with larger K, while silhouette balances separation and cohesion.

### K selection

|   k |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |  1473.63  |       0.5337 |
|   3 |   465.906 |       0.7    |
|   4 |   362.448 |       0.5825 |
|   5 |   305.233 |       0.5777 |
|   6 |   260.351 |       0.4919 |

### Segment profiles

|   segment |   customers |   orders_mean |   aov_mean |   tenure_mean | business_name              |   order_level_refund_rate |
|----------:|------------:|--------------:|-----------:|--------------:|:---------------------------|--------------------------:|
|         0 |         366 |         2.221 |    325.948 |        60.986 | New / Occasional Customers |                     0.114 |
|         1 |         412 |        14.005 |    278.585 |       704.573 | Frequent Loyalists         |                     0.099 |
|         2 |         270 |         5.122 |    740.004 |       510.993 | High-Value Regulars        |                     0.128 |

## Split and baseline

{
  "train": 3200,
  "test": 800,
  "train_positive": 342,
  "test_positive": 85,
  "baseline_accuracy": 0.89375,
  "champion": "Logistic Regression",
  "threshold": 0.5
}

## Model comparison

| model               |   precision |   recall |     f1 |   roc_auc |   cv_auc_mean |   cv_auc_std |   train_auc |   overfit_gap |
|:--------------------|------------:|---------:|-------:|----------:|--------------:|-------------:|------------:|--------------:|
| Logistic Regression |      0.2448 |   0.6941 | 0.362  |    0.7956 |        0.7587 |       0.0363 |      0.7905 |        0.0317 |
| Random Forest       |      0.7273 |   0.1882 | 0.2991 |    0.7644 |        0.7289 |       0.0374 |      0.9999 |        0.2711 |
| XGBoost             |      0.2412 |   0.6471 | 0.3514 |    0.7799 |        0.7562 |       0.034  |      0.8447 |        0.0885 |
| Random Forest tuned |      0.2819 |   0.6235 | 0.3883 |    0.7803 |        0.7557 |       0.031  |      0.8591 |        0.1034 |
| XGBoost tuned       |      0.2428 |   0.6941 | 0.3598 |    0.7782 |        0.7552 |       0.0322 |      0.84   |        0.0848 |

Champion selected by mean 5-fold training CV ROC AUC: **Logistic Regression**.

Random Forest out-of-bag score: 0.9003.

## Tuning summary

`GridSearchCV` evaluated 15 Random Forest parameter combinations; best parameters: `{'model__max_depth': 5, 'model__min_samples_leaf': 2}` (training CV ROC AUC 0.7557). `RandomizedSearchCV` evaluated 17 XGBoost combinations; best parameters: `{'model__subsample': 0.9, 'model__n_estimators': 150, 'model__max_depth': 2, 'model__learning_rate': 0.05}` (training CV ROC AUC 0.7552).

## Champion confusion matrix at threshold 0.5

| index    |   predicted_0 |   predicted_1 |
|:---------|--------------:|--------------:|
| actual_0 |           533 |           182 |
| actual_1 |            26 |            59 |

## Cost-sensitive threshold table

False positive cost INR 15; false negative cost INR 120. Cheapest threshold: **0.5**. This threshold is selected using the held-out test set as explicitly requested, so its cost is not an unbiased final estimate.

|   threshold |   tn |   fp |   fn |   tp |   precision |   recall |   cost_inr |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-----------:|
|         0.2 |  144 |  571 |    4 |   81 |      0.1242 |   0.9529 |       9045 |
|         0.3 |  301 |  414 |    6 |   79 |      0.1602 |   0.9294 |       6930 |
|         0.4 |  436 |  279 |   20 |   65 |      0.189  |   0.7647 |       6585 |
|         0.5 |  533 |  182 |   26 |   59 |      0.2448 |   0.6941 |       5850 |

## L1/L2 regularization

| penalty   |   zero_coefficients |   nonzero_coefficients | zero_features                                                                                                 |
|:----------|--------------------:|-----------------------:|:--------------------------------------------------------------------------------------------------------------|
| l2        |                   0 |                     36 |                                                                                                               |
| l1        |                   5 |                     31 | actual_delivery_min,cuisine_category_North Indian,payment_mode_Cash on Delivery,payment_mode_Wallet,segment_2 |

## Random Forest impurity importance

| feature              |   impurity_importance |
|:---------------------|----------------------:|
| delay_ratio          |               0.12777 |
| delay_min            |               0.11545 |
| actual_delivery_min  |               0.08738 |
| restaurant_rating    |               0.06612 |
| value_per_item       |               0.06015 |
| customer_tenure_days |               0.05621 |
| order_value_inr      |               0.05236 |
| delivery_distance_km |               0.04811 |
| avg_order_value_inr  |               0.04672 |
| promised_eta_min     |               0.04517 |
| customer_age         |               0.04493 |
| order_hour           |               0.03928 |
| orders_last_90d      |               0.03516 |
| order_dayofweek      |               0.02793 |
| items_count          |               0.02462 |

## Permutation importance

| feature                       |   importance_mean |   importance_std |
|:------------------------------|------------------:|-----------------:|
| delay_min                     |           0.18899 |          0.01769 |
| restaurant_rating             |           0.04875 |          0.01372 |
| delay_ratio                   |           0.01672 |          0.00778 |
| avg_order_value_inr           |           0.01633 |          0.00431 |
| actual_delivery_min           |           0.01184 |          0.00827 |
| promised_eta_min              |           0.01177 |          0.00434 |
| membership_level_code         |           0.00623 |          0.00439 |
| cuisine_category_Chinese      |           0.00562 |          0.00152 |
| is_weekend                    |           0.00458 |          0.00424 |
| items_count                   |           0.00375 |          0.00218 |
| value_per_item                |           0.00154 |          0.00055 |
| cuisine_category_South Indian |           0.00146 |          0.00112 |
| weather_Clear                 |           0.00071 |          0.0016  |
| weather_Rain                  |           0.00071 |          0.0016  |
| segment_0                     |           0.00053 |          0.00062 |

## Fairness by city tier

| group   |   n |   positive_orders |   predicted_risky_share |   recall |   precision |
|:--------|----:|------------------:|------------------------:|---------:|------------:|
| Metro   | 635 |                65 |                  0.285  |   0.7077 |      0.2541 |
| Tier-2  | 165 |                20 |                  0.3636 |   0.65   |      0.2167 |

Absolute group gaps: `{"predicted_risky_share": 0.0785969935576235, "recall": 0.05769230769230771, "precision": 0.03747697974217312}`. We do not treat these gaps as acceptable evidence for production deployment: the data are synthetic and Tier-2 has few positive examples. Mitigate by applying the same policy threshold across groups, collecting more labelled Tier-2 outcomes, checking subgroup calibration, and having a human reviewer audit low-confidence or high-cost cases.

Small subgroup counts make estimates unstable. Monitor subgroup sample sizes and avoid interpreting small gaps as definitive evidence.
