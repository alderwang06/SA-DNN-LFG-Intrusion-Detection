# Verify that train/val/test splits in a sampled dataset CSV are mutually row-disjoint (no exact-duplicate row appears in more than one split).

import argparse
import sys
import pandas as pd

parser = argparse.ArgumentParser(
    description="Check that train/val/test splits in a sampled CSV don't share any exact-duplicate rows."
)
parser.add_argument(
    "--dataset",
    required=True,
    help="Path to a sampled/split CSV with a 'split' column"
)
parser.add_argument(
    "--exclude",
    default="",
    help="Comma-separated label/id columns to drop before hashing (e.g. 'label' or 'attack,category'), "
         "so the check compares features only, matching what the model actually trains on"
)
args = parser.parse_args()

data = pd.read_csv(args.dataset, low_memory=False)

if 'split' not in data.columns:
    raise ValueError(f"{args.dataset} has no 'split' column -- nothing to check")

print(f"Loaded {args.dataset}: {data.shape}")

exclude_cols = [c.strip() for c in args.exclude.split(',') if c.strip()]
missing = [c for c in exclude_cols if c not in data.columns]
if missing:
    raise ValueError(f"--exclude column(s) not found in {args.dataset}: {missing}")

if exclude_cols:
    print(f"Excluding from the comparison (feature-only check): {exclude_cols}")
else:
    print("No --exclude given -- comparing full rows (features + label). "
          "Pass --exclude to check features only.")

drop_cols = ['split'] + exclude_cols
splits = {name: df.drop(columns=drop_cols) for name, df in data.groupby('split')}
for name in ('train', 'val', 'test'):
    if name in splits:
        print(f"  {name}: {len(splits[name])} rows")
    else:
        print(f"  {name}: MISSING")

# Hash every row (all columns except 'split') so cross-split membership is a set lookup
keys = {name: pd.util.hash_pandas_object(df, index=False) for name, df in splits.items()}

print("\n=== Cross-split overlap (exact-duplicate rows) ===")
pairs = [('train', 'val'), ('train', 'test'), ('val', 'test')]
any_overlap = False

for a, b in pairs:
    if a not in keys or b not in keys:
        continue

    key_set_b = set(keys[b])
    overlap_mask = keys[a].isin(key_set_b)
    n_overlap = int(overlap_mask.sum())

    if n_overlap:
        any_overlap = True

    pct = n_overlap / len(keys[a]) * 100 if len(keys[a]) else 0.0
    print(f"{a} vs {b}: {n_overlap} / {len(keys[a])} {a} rows duplicate a {b} row ({pct:.4f}%)")

print("\n=== Within-split duplicate rows (informational -- train is expected to have some, from oversampling) ===")
for name, df in splits.items():
    dup_count = int(df.duplicated().sum())
    pct = dup_count / len(df) * 100 if len(df) else 0.0
    print(f"{name}: {dup_count} / {len(df)} duplicate rows ({pct:.4f}%)")

print()
if any_overlap:
    print("FAIL: train/val/test are NOT disjoint -- see cross-split overlap above.")
    sys.exit(1)
else:
    print("PASS: train/val/test share no exact-duplicate rows.")
