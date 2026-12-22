# MiniLM + PyTorch classifier training

|   epoch |      loss |
|--------:|----------:|
|      10 | 1.63228   |
|      20 | 0.824018  |
|      30 | 0.23688   |
|      40 | 0.107416  |
|      50 | 0.0695171 |
|      60 | 0.0514124 |
|      70 | 0.0352825 |
|      80 | 0.033881  |
|      90 | 0.0297189 |
|     100 | 0.02144   |

## Test metrics

|                       |   precision |   recall |   f1-score |    support |
|:----------------------|------------:|---------:|-----------:|-----------:|
| app_or_account        |    0.9      | 0.9      |   0.9      |  30        |
| food_quality          |    0.933333 | 0.933333 |   0.933333 |  30        |
| late_delivery         |    0.875    | 0.933333 |   0.903226 |  30        |
| payment_failure       |    0.928571 | 0.866667 |   0.896552 |  30        |
| refund_status         |    0.965517 | 0.933333 |   0.949153 |  30        |
| wrong_or_missing_item |    0.967742 | 1        |   0.983607 |  30        |
| accuracy              |    0.927778 | 0.927778 |   0.927778 |   0.927778 |
| macro avg             |    0.928361 | 0.927778 |   0.927645 | 180        |
| weighted avg          |    0.928361 | 0.927778 |   0.927645 | 180        |

## Confusion matrix

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               27 |              0 |               1 |                 2 |               0 |                       0 |
| food_quality          |                1 |             28 |               1 |                 0 |               0 |                       0 |
| late_delivery         |                1 |              0 |              28 |                 0 |               1 |                       0 |
| payment_failure       |                1 |              2 |               1 |                26 |               0 |                       0 |
| refund_status         |                0 |              0 |               1 |                 0 |              28 |                       1 |
| wrong_or_missing_item |                0 |              0 |               0 |                 0 |               0 |                      30 |

Embedding source: `src.rag.embed`. It uses the public all-MiniLM-L6-v2 model when enabled and available; otherwise it uses a deterministic 384-dimensional offline hashing fallback. The actual source used is noted in the RAG report.

## Training configuration

Input vectors have 384 dimensions. The CPU network is Linear(384, 128) -> ReLU -> Dropout(0.25) -> Linear(128, 64) -> ReLU -> Linear(64, 6). It uses raw logits with `CrossEntropyLoss`, Adam at learning rate 0.001, batch size 256, 100 epochs and weight decay 0.0001; dropout and weight decay provide regularization. Evaluation uses `model.eval()` and `torch.no_grad()`. In this offline reference run, the 384-dimensional vectors came from the deterministic hashing fallback, not downloaded MiniLM weights; set `SWIGGY_USE_MINILM=1` and rerun the embedding pipeline for the actual all-MiniLM-L6-v2 requirement.
