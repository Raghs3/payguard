# Data

Raw and processed data are **not committed to git** (see `.gitignore`) — too large, and mostly public/redistributable data anyway. This file is the source of truth for getting the data locally.

## Dataset

- **IEEE-CIS Fraud Detection** — [Kaggle link](https://www.kaggle.com/c/ieee-fraud-detection/data)
- Download the competition files and place them under `data/raw/`.

## Setup

```bash
# from repo root, with Kaggle API configured
kaggle competitions download -c ieee-fraud-detection -p data/raw/
cd data/raw && unzip ieee-fraud-detection.zip
```

## Schema notes

PayGuard uses the two labelled files. The Kaggle test files have no labels.

| File | Rows | Columns |
|---|---|---|
| `train_transaction.csv` | 590,540 | 394 |
| `train_identity.csv` | 144,233 | 41 |

- **Join:** left join on `TransactionID`. Only 24.4% of transactions have an identity row.
- **Target:** `isFraud`. 20,663 transactions (3.5%) are fraud.
- **Time:** `TransactionDT` is an offset in seconds from an unstated reference, not a date. The data spans about 182 days. Splits are made in this order.
- **Model inputs:** the joined table has 434 columns; dropping `TransactionID`, `TransactionDT` and `isFraud` leaves the 431 features.
- **Column groups:** `TransactionAmt`, `ProductCD`, `card1`-`card6`, `addr1`-`addr2`, `dist1`-`dist2`, email domains, `C*` (counts), `D*` (time deltas), `M*` (match flags), `V*` (339 engineered features), `id_*` and device fields from the identity file. Most are anonymised.
- **Missing values:** common. About 45% of all cells in the joined table are empty, and 214 columns are more than half empty.
- **No customer or card ID:** streaming uses `card1` as a stand-in key.

## Processed data

`data/processed/` is reserved for feature-engineered datasets and is also gitignored. Nothing writes to it yet: the online features in `src/features/` are computed per transaction for Redis, and training reads the raw files directly.
