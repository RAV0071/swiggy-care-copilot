# RAG evaluation report

Section chunker creates exactly 12 policy-ID chunks. Fixed-size chunker uses 200-character windows; boundaries can split a word or sentence. Section chunks: 12; fixed-size chunks: 14.

## Retrieval scores (12 in-scope labelled questions)

| chunker   |   hit_at_1_count |   hit_at_1_pct |   hit_at_3_count |   hit_at_3_pct |
|:----------|-----------------:|---------------:|-----------------:|---------------:|
| fixed     |                9 |             75 |               10 |         83.333 |
| keyword   |                6 |             50 |                7 |         58.333 |
| section   |               12 |            100 |               12 |        100     |

| chunker   | question                                                              | correct_policy   | top1   |   top1_score | hit_at_1   | hit_at_3   |
|:----------|:----------------------------------------------------------------------|:-----------------|:-------|-------------:|:-----------|:-----------|
| section   | My food reached after an hour, do I get anything for the wait?        | P01              | P01    |     0.453289 | True       | True       |
| section   | How long until the money is back in my bank account after cancelling? | P02              | P02    |     0.556032 | True       | True       |
| section   | They forgot to include my raita                                       | P03              | P03    |     0.274774 | True       | True       |
| section   | The biryani was stone cold and soggy when it arrived                  | P04              | P04    |     0.427008 | True       | True       |
| section   | Amount debited from my UPI but the order did not go through           | P05              | P05    |     0.613435 | True       | True       |
| section   | Can I pay by cash for a 3000 rupee order?                             | P06              | P06    |     0.23355  | True       | True       |
| section   | I changed my mind right after placing the order, any charge?          | P07              | P07    |     0.468487 | True       | True       |
| section   | Can I use two coupons together?                                       | P08              | P08    |     0.52656  | True       | True       |
| section   | I got a new SIM and need to update my registered number               | P09              | P09    |     0.539425 | True       | True       |
| section   | The app freezes whenever I open the cart                              | P10              | P10    |     0.670608 | True       | True       |
| section   | Do Gold members get free delivery on small orders?                    | P11              | P11    |     0.493197 | True       | True       |
| section   | Nobody solved my issue for three days, who do I talk to?              | P12              | P12    |     0.259437 | True       | True       |
| fixed     | My food reached after an hour, do I get anything for the wait?        | P01              | P05    |     0.49852  | False      | True       |
| fixed     | How long until the money is back in my bank account after cancelling? | P02              | P02    |     0.546718 | True       | True       |
| fixed     | They forgot to include my raita                                       | P03              | P03    |     0.274774 | True       | True       |
| fixed     | The biryani was stone cold and soggy when it arrived                  | P04              | P04    |     0.416667 | True       | True       |
| fixed     | Amount debited from my UPI but the order did not go through           | P05              | P05    |     0.45     | True       | True       |
| fixed     | Can I pay by cash for a 3000 rupee order?                             | P06              | P05    |     0.255841 | False      | False      |
| fixed     | I changed my mind right after placing the order, any charge?          | P07              | P07    |     0.387657 | True       | True       |
| fixed     | Can I use two coupons together?                                       | P08              | P08    |     0.514265 | True       | True       |
| fixed     | I got a new SIM and need to update my registered number               | P09              | P09    |     0.530732 | True       | True       |
| fixed     | The app freezes whenever I open the cart                              | P10              | P10    |     0.627646 | True       | True       |
| fixed     | Do Gold members get free delivery on small orders?                    | P11              | P11    |     0.457496 | True       | True       |
| fixed     | Nobody solved my issue for three days, who do I talk to?              | P12              | P11    |     0.278887 | False      | False      |
| keyword   | My food reached after an hour, do I get anything for the wait?        | P01              | P04    |     2        | False      | False      |
| keyword   | How long until the money is back in my bank account after cancelling? | P02              | P09    |     1        | False      | False      |
| keyword   | They forgot to include my raita                                       | P03              | P12    |     0        | False      | False      |
| keyword   | The biryani was stone cold and soggy when it arrived                  | P04              | P05    |     1        | False      | True       |
| keyword   | Amount debited from my UPI but the order did not go through           | P05              | P12    |     1        | False      | False      |
| keyword   | Can I pay by cash for a 3000 rupee order?                             | P06              | P06    |     3        | True       | True       |
| keyword   | I changed my mind right after placing the order, any charge?          | P07              | P07    |     3        | True       | True       |
| keyword   | Can I use two coupons together?                                       | P08              | P06    |     1        | False      | False      |
| keyword   | I got a new SIM and need to update my registered number               | P09              | P09    |     2        | True       | True       |
| keyword   | The app freezes whenever I open the cart                              | P10              | P10    |     1        | True       | True       |
| keyword   | Do Gold members get free delivery on small orders?                    | P11              | P11    |     5        | True       | True       |
| keyword   | Nobody solved my issue for three days, who do I talk to?              | P12              | P12    |     1        | True       | True       |

Three fixed-size chunk examples that begin in the middle of a word:

| chunk_id | text excerpt |
|---|---|
| fixed_006 | `livery is available only for orders up to 2000 INR...` |
| fixed_008 | `der can be cancelled free of charge...` |
| fixed_014 | `xecutive, who must respond within 24 hours...` |

These arbitrary character boundaries can cut a word or sentence in half. A partial token may lose its meaning, and a sentence split across chunks may separate a rule from its qualifying condition; section chunks preserve policy context better. Both embedding matrices have 384 columns. Chunks and vectors are persisted as plain JSON files; no vector database is used.

Cosine similarity is dot(a,b)/(||a|| ||b||). Maximum absolute difference from `sklearn.metrics.pairwise.cosine_similarity` in the check: 0.0 (tolerance 1e-6). Example pair similarity: 0.471405. `MIN_SCORE` is 0.15. all-MiniLM-L6-v2 is used when its model cache is available or `SWIGGY_USE_MINILM=1`; this environment used the deterministic 384-dimensional hashing fallback, so MiniLM-specific quality must be verified after enabling the model.

## Prompt builder and deterministic mock LLM

`build_prompt` creates the labelled Goal, Context, Constraint, Format and Examples sections. Retrieved policy chunks carry `[P01]` through `[P12]`; tool results use `[TOOL]` and memory context uses `[MEMORY]`. The deterministic `mock_llm` reads the first retrieved policy chunk, checks that the question is in scope, and ends policy answers with that chunk's policy ID. It never calls a network service or external LLM API. When evidence is insufficient or the question is out of scope, it returns exactly `No policy found for this question.`

## Out-of-scope refusal check

| question                                 | expected                           | answer                             |   top1_score |
|:-----------------------------------------|:-----------------------------------|:-----------------------------------|-------------:|
| What is the capital of Australia?        | No policy found for this question. | No policy found for this question. |       0.3416 |
| Recommend a good laptop under INR 60000. | No policy found for this question. | No policy found for this question. |       0.1992 |
| What is the boiling point of water?      | No policy found for this question. | No policy found for this question. |       0.4969 |

With `MIN_SCORE=0.15`, 0 of 12 in-scope section queries are rejected by the score floor. The three out-of-scope questions are all refused (3/3); their raw top-1 scores exceed the floor, so the mock LLM policy-scope check is also necessary and is not replaced by a similarity threshold alone.

## RAG versus fine-tuning

Retrieval is preferable for a care-policy handbook because policy thresholds and timelines can change frequently. Updating the handbook and rebuilding the index is faster and more auditable than retraining generator weights. Each retrieved passage retains a policy ID, so an answer can cite the source used. Retrieval also makes it possible to refuse when no relevant policy passage is found. Fine-tuning can memorize an outdated rule and may still produce a confident answer after the rule changes. A trained model is better suited to stable labelled prediction tasks in this project, such as refund-risk estimation (Part B) and ticket-category classification (Part C).
