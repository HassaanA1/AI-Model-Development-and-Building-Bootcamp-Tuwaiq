# Data

| File | Rows | Description |
|---|---:|---|
| `customer_profiles.csv` | 420 | One row per customer (11 fields). Join key: `customer_id`. |
| `customer_transactions.csv` | 4,887 | Raw order-level transactions, June–October 2026 (13 fields). |

The datasets were provided by Tuwaiq Academy for the bootcamp challenge. `features.py` reads these
exact file names, so keep them unchanged.

> Cleaning (duplicates, conflicting IDs, invalid dates/amounts) is handled in code — the raw files are kept as-is.
