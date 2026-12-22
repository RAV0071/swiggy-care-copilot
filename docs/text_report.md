# Ticket text classification report

## Cleaning examples

| ticket_text                                                                                                               | clean                                                      |
|:--------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------|
| CANNOT LOG IN, THE OTP NEVER ARRIVES ON MY PHONE, ALSO PLEASE SHARE THE REFUND REFERENCE. KINDLY RESOLVE order #ORD000263 | log otp arriv phone share refund refer kindli resolv order |
| the promo code field does not load and the screen goes blank                                                              | promo code field doe load screen goe blank                 |
| cannot log in, the otp never arrives on my phone, also they packed the wrong item and forgot the extra side. thanks       | log otp arriv phone pack wrong item forgot extra thank     |
| The app keeps freezing on the payment page!!!                                                                             | app keep freez payment page                                |
| Please share the refund reference, amount not received!!!                                                                 | share refund refer receiv                                  |

Cleaning lowercases text and removes URLs, mentions, hashtags, order references, punctuation and digits; it then removes English stop words and applies Porter stemming for the TF-IDF classifier.

## Manual TF-IDF calculation

Term `log` appears 1 times in this ticket (10 tokens): TF = 1/10 = 0.1. It appears in 20 of N=900 tickets: IDF = ln(900/20) = 3.806662. TF-IDF = 0.1 * 3.806662 = 0.380666.

## Vectorization sizes

Bag-of-Words shape: `(900, 170)`; zero cells: 96.1%. TF-IDF shape: `(900, 170)`; zero cells: 96.1%.

## Top five TF-IDF terms for one ticket

| term   |    score |
|:-------|---------:|
| phone  | 0.380216 |
| otp    | 0.380216 |
| share  | 0.376202 |
| refer  | 0.376202 |
| log    | 0.372385 |

## Class balance

| category              |   count |
|:----------------------|--------:|
| app_or_account        |     150 |
| refund_status         |     150 |
| late_delivery         |     150 |
| food_quality          |     150 |
| wrong_or_missing_item |     150 |
| payment_failure       |     150 |

## TF-IDF + logistic regression metrics

| class                 |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |      0.9032 |   0.9333 |     0.918  |   30      |
| food_quality          |      0.9333 |   0.9333 |     0.9333 |   30      |
| late_delivery         |      0.9    |   0.9    |     0.9    |   30      |
| payment_failure       |      0.9032 |   0.9333 |     0.918  |   30      |
| refund_status         |      0.9667 |   0.9667 |     0.9667 |   30      |
| wrong_or_missing_item |      1      |   0.9333 |     0.9655 |   30      |
| accuracy              |      0.9333 |   0.9333 |     0.9333 |    0.9333 |
| macro avg             |      0.9344 |   0.9333 |     0.9336 |  180      |
| weighted avg          |      0.9344 |   0.9333 |     0.9336 |  180      |

## Confusion matrix

| true_category         |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               28 |              0 |               0 |                 2 |               0 |                       0 |
| food_quality          |                1 |             28 |               1 |                 0 |               0 |                       0 |
| late_delivery         |                1 |              1 |              27 |                 0 |               1 |                       0 |
| payment_failure       |                1 |              1 |               0 |                28 |               0 |                       0 |
| refund_status         |                0 |              0 |               1 |                 0 |              29 |                       0 |
| wrong_or_missing_item |                0 |              0 |               1 |                 1 |               0 |                      28 |

## Misclassification analysis

| classifier                   | ticket_text                                                                                                                                       | true            | predicted      | likely_cause                                         |
|:-----------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------|:----------------|:---------------|:-----------------------------------------------------|
| TF-IDF + Logistic Regression | I have been waiting since 60 minutes beyond the promised time, also the food was cold and tasted stale when it arrived. kindly resolve!!!         | late_delivery   | food_quality   | Ambiguous wording or a distracting second complaint. |
| TF-IDF + Logistic Regression | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                | late_delivery   | app_or_account | Ambiguous wording or a distracting second complaint. |
| TF-IDF + Logistic Regression | refund shows processed but I have not received it in my bank, also I have been waiting since {m} minutes beyond the promised time. kindly resolve | refund_status   | late_delivery  | Ambiguous wording or a distracting second complaint. |
| TF-IDF + Logistic Regression | upi transaction stuck, the order shows unpaid but my bank charged me, also the biryani smelled bad and the rice was not fresh                     | payment_failure | food_quality   | Ambiguous wording or a distracting second complaint. |
| TF-IDF + Logistic Regression | order delayed by almost an hour, nobody is updating me, also cancelled my order last week and the money has not returned. please help             | late_delivery   | refund_status  | Ambiguous wording or a distracting second complaint. |

## Classifier comparison: per-class F1 and macro-F1

| category              |   tfidf_f1 |   embedding_f1 |
|:----------------------|-----------:|---------------:|
| app_or_account        |     0.918  |         0.9    |
| food_quality          |     0.9333 |         0.9333 |
| late_delivery         |     0.9    |         0.9032 |
| payment_failure       |     0.918  |         0.8966 |
| refund_status         |     0.9667 |         0.9492 |
| wrong_or_missing_item |     0.9655 |         0.9836 |
| macro avg             |     0.9336 |         0.9276 |

Per-class neural metrics and confusion matrix are in `docs/embedding_training.md`. The 100-epoch training loss is recorded there. The TF-IDF classifier is selected for routing because it achieved the higher test macro-F1 in this run and has a smaller, faster inference path.