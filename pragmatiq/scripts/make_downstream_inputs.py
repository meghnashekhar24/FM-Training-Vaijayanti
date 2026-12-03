"""Build the inputs that notebooks/07_downstream_tasks_local.ipynb needs, from local data.

Reads
  10k_data/product_snapshot/     raw product snapshots (days_delinquent per product per day)
  out/data/events.parquet        intake output (only to find where the event history ends)
  embeddings.parquet             one 192-number vector per customer (from runs/smoke)

Writes to out/downstream/
  labels_train.parquet, labels_test.parquet          user_id, eval_ts, label
  embeddings_train.parquet, embeddings_test.parquet  user_id, embedding

Label: 1 if any of the customer's products reaches 90+ days past due in the 12 months
after the cut date, else 0. The cut date is the day after the last event, so the model
only ever sees history from before the cut (no leakage).

Train and test are a 50/50 split of customers (stratified on the label, seed 0), so no
customer is in both.

Run from the pragmatiq folder:  python scripts/make_downstream_inputs.py
"""

from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "10k_data"
EVENTS = ROOT / "out/data/events.parquet"
EMBEDDINGS = ROOT / "embeddings.parquet"
OUT = ROOT / "out/downstream"

DPD_DEFAULT = 90
WINDOW = pd.DateOffset(months=12)
TEST_SIZE = 0.5
SEED = 0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # cut date = midnight after the last event, so every event is before the cut
    last_event = pc.max(pq.read_table(EVENTS, columns=["ts"])["ts"]).as_py()
    cut = pd.Timestamp(last_event).normalize() + pd.Timedelta(days=1)
    window_end = cut + WINDOW

    snap = pds.dataset(str(RAW / "product_snapshot"), format="parquet").to_table(
        columns=["customer_id", "snapshot_date", "days_delinquent"]).to_pandas()
    snap["snapshot_date"] = pd.to_datetime(snap["snapshot_date"])
    if snap.snapshot_date.max() < window_end - pd.Timedelta(days=1):
        raise SystemExit(f"product_snapshot ends {snap.snapshot_date.max().date()}, "
                         f"before the label window ends {window_end.date()}")

    after = snap[(snap.snapshot_date >= cut) & (snap.snapshot_date < window_end)]
    defaulted = set(after.loc[after.days_delinquent >= DPD_DEFAULT, "customer_id"])

    emb = pd.read_parquet(EMBEDDINGS)
    labels = pd.DataFrame({"user_id": emb.user_id,
                           "eval_ts": cut,
                           "label": emb.user_id.isin(defaulted).astype("int64")})

    train_ids, test_ids = train_test_split(labels.user_id, test_size=TEST_SIZE,
                                           stratify=labels.label, random_state=SEED)
    for split, ids in (("train", train_ids), ("test", test_ids)):
        keep = set(ids)
        lab = labels[labels.user_id.isin(keep)].reset_index(drop=True)
        lab.to_parquet(OUT / f"labels_{split}.parquet", index=False)
        emb[emb.user_id.isin(keep)].reset_index(drop=True).to_parquet(
            OUT / f"embeddings_{split}.parquet", index=False)
        print(f"{split:5}: {len(lab):5,} customers, {int(lab.label.sum()):3} defaulters "
              f"({lab.label.mean():.2%})")

    print(f"cut date {cut.date()}, label window {cut.date()} to {window_end.date()}")
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
