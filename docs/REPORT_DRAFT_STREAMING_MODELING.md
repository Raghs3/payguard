# Report draft: modelling and streaming sections

Headings use the chapter numbers from the prescribed report format.

## 2.2 Related Tools and Technologies

**Apache Kafka** is a distributed, append-only event log. Producers write messages to topics, topics are split into partitions, and consumers read at their own pace using stored offsets. Messages remain available after they are read, so past traffic can be replayed. PayGuard uses Kafka to separate transaction arrival from model scoring.

**LightGBM** and **XGBoost** are gradient-boosted decision tree libraries suited to tabular data with many missing values. **MLflow** records experiment parameters, metrics and model versions.

## 3.3 Functional Requirements (streaming)

1. Publish transactions to a stream in time order, keeping the order of each card's transactions.
2. Score every streamed transaction using the deployed model.
3. Publish every score, and publish flagged transactions to a separate alert stream.
4. Move messages that cannot be scored to a dead-letter stream with the reason.
5. Do not discard or approve a transaction while the scoring service is unavailable.

## 4.2 Workflow / Process Flow

```text
Transactions -> Producer -> Kafka (raw topic) -> Consumer -> Scoring API -> Model
                                                    |
                                    scores / alerts / dead-letter topics
```

## 5.2 Dataset and Model Description

The IEEE-CIS Fraud Detection training data has 590,540 transactions with transaction and identity attributes. About 3.5% are fraud. Rows are split by time: models learn from older transactions and are tested on newer ones, which avoids leaking future information.

Seven models were compared with 5-fold time-series cross-validation using default settings.

| Model | PR-AUC | ROC-AUC | Precision at top 1% |
|---|---|---|---|
| LightGBM | 0.562 | 0.900 | 0.923 |
| HistGradientBoosting | 0.539 | 0.895 | 0.913 |
| XGBoost | 0.498 | 0.870 | 0.892 |
| Random forest | 0.450 | 0.866 | 0.849 |
| Logistic regression | 0.351 | 0.837 | 0.621 |
| Isolation forest | 0.178 | 0.778 | 0.306 |
| Dummy baseline | 0.037 | 0.500 | 0.044 |

LightGBM and XGBoost then received 12 random-search settings each. LightGBM reached a mean PR-AUC of 0.576 and XGBoost 0.566. The gap is smaller than the variation between folds (about 0.02), so accuracy is close to a tie. LightGBM was selected because it was also about 1.75 times faster to train.

## 5.4 Implementation of Project Modules: streaming ingestion

- **Broker:** Apache Kafka 4.1.1 in KRaft mode, one node, run with Docker Compose.
- **Topics:** raw transactions, scores, alerts, labels and dead-letter, each with 6 partitions.
- **Producer** (`src/ingestion/producer.py`): replays the newest 20% of transactions, keyed by the anonymised card field `card1`, with idempotent delivery. Fraud labels go to a separate topic.
- **Consumer** (`src/ingestion/consumer.py`): calls the `/predict` API for each message, publishes the outcome, and commits its position only after Kafka confirms the output (at-least-once processing).
- **Error handling:** bad messages go to the dead-letter topic. If the API is unavailable, the consumer retries with increasing delays, then stops without committing and is restarted.

## 5.6 Model Versioning and Experiment Tracking

Benchmark, tuning and final training runs are logged in MLflow. The final model is registered as `payguard-lightgbm`. The serving package stores the model together with the feature order and category mappings, so serving applies the same encoding as training.

## 6.2 Test Cases and Results (streaming)

| No. | Test case | Expected | Result |
|---|---|---|---|
| 1 | Stream 1,000 transactions | All scored | Pass |
| 2 | Compare streamed and offline probabilities | Equal within 1e-6 | Pass |
| 3 | Send invalid JSON | Dead-letter topic | Pass |
| 4 | Send a transaction with missing fields | Dead-letter topic with reason | Pass |
| 5 | Stop the API, send transactions, restart it | All scored after restart | Pass |
| 6 | Keep the API down past all retries | No commit, consumer restarts, no loss | Pass |
| 7 | Re-create the Kafka container | Topics and offsets retained | Pass |

Automated tests for the producer and consumer are in `tests/test_ingestion.py` and need no broker or private data.

## 6.3 and 7.3 Performance

**Model, newest 20% of data:**

| Model | PR-AUC | ROC-AUC | Precision at top 1% |
|---|---|---|---|
| Baseline XGBoost | 0.494 | 0.888 | 0.843 |
| Tuned LightGBM | 0.571 | 0.908 | 0.893 |

These figures are slightly optimistic: the tuning run used cross-validation over all the data, including this final 20%. The code now reserves the holdout before tuning, but tuning has not been rerun.

**Streaming, 1,000 transactions on one laptop with one consumer:** 16.6 transactions per second; API call latency p50 50.5 ms, p95 70.4 ms, p99 88.6 ms. This latency excludes queueing time in Kafka. At a decision threshold of 0.5, 15 transactions were flagged and all 15 were fraud, out of 59 frauds in the sample (25% recall). A lower threshold would catch more fraud with more false alarms.

## 7.4 Challenges and Solutions

| Challenge | Solution |
|---|---|
| Fraud is rare, so accuracy is misleading | Report PR-AUC and precision at top 1% |
| Random splits leak future information | Time-based splits |
| Serving could encode categories differently from training | Package the category mappings with the model; verified equal scores |
| API outage could lose transactions | Commit only after output is delivered; retry and restart |
| Re-creating the broker erased topics and stalled the consumer | Persistent volume for Kafka data |
| `localhost` resolved to IPv6 on Windows and connections failed | Advertise and connect to `127.0.0.1` |

## 8.2 Limitations and 8.3 Future Enhancements

The stream is a replay of historical data on a single broker without encryption or authentication, and uses plain JSON. Future work: Schema Registry, a replicated cluster, several parallel consumers, streaming features through Feast and Redis, and a managed Kafka service on AWS.

## 9 References

1. Apache Software Foundation, "Apache Kafka Documentation", https://kafka.apache.org/documentation/
2. G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", Advances in Neural Information Processing Systems, 2017.
3. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System", Proceedings of KDD, 2016.
4. IEEE Computational Intelligence Society, "IEEE-CIS Fraud Detection", Kaggle competition, 2019.
