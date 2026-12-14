import argparse
import os
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

RANDOM = 42

parser = argparse.ArgumentParser(
    description="Check uniqueness/similarity of N-BaIoT label(s) before and after feature reduction."
)
parser.add_argument("--dataset", required=True, help="Path to the raw N-BaIoT dataset folder")
parser.add_argument("--device", default="1", help="Device ID(s), comma-separated (e.g. '1' or '1,2')")
parser.add_argument("--labels", default="gafgyt_tcp,gafgyt_udp",
                    help="Comma-separated labels to check (default: the two that collapsed)")
parser.add_argument("--target", type=int, default=50_000, help="Per-label reservoir cap (matches dataprep TARGET)")
parser.add_argument("--top-k", type=int, default=20, help="Number of RF-selected features (matches dataprep)")
parser.add_argument("--round-sig", type=int, default=6, help="Significant digits for the near-exact check")
args = parser.parse_args()

DEVICES = {d.strip() for d in args.device.split(',') if d.strip()}
CHECK_LABELS = [l.strip() for l in args.labels.split(',') if l.strip()]

CLASSES = [
    'benign',
    'gafgyt_combo', 'gafgyt_junk', 'gafgyt_scan', 'gafgyt_tcp', 'gafgyt_udp',
    'mirai_ack', 'mirai_scan', 'mirai_syn', 'mirai_udp', 'mirai_udpplain'
]
for label in CHECK_LABELS:
    if label not in CLASSES:
        raise ValueError(f"Unknown label {label!r}; must be one of {CLASSES}")

LABEL_PATTERN = re.compile(r'^(\d+)\.(.+)\.csv$')
KEY_COL = '_reservoir_key'


def parse_device_and_label(filename):
    match = LABEL_PATTERN.match(filename)
    if not match:
        return None, None
    return match.group(1), match.group(2).replace('.', '_')


print("Devices:", sorted(DEVICES), "| Labels checked:", CHECK_LABELS)

rng = np.random.default_rng(RANDOM)
reservoirs = {c: None for c in CLASSES}

for filename in sorted(os.listdir(args.dataset)):
    if not filename.endswith('.csv'):
        continue
    device_id, label = parse_device_and_label(filename)
    if device_id not in DEVICES or label not in CLASSES:
        continue

    filepath = os.path.join(args.dataset, filename)
    for chunk in pd.read_csv(filepath, chunksize=100_000, low_memory=False):
        chunk.columns = chunk.columns.str.strip()
        chunk['label'] = label
        chunk[KEY_COL] = rng.random(len(chunk))
        combined = chunk if reservoirs[label] is None else pd.concat(
            [reservoirs[label], chunk], ignore_index=True
        )
        if len(combined) > args.target:
            combined = combined.nlargest(args.target, KEY_COL)
        reservoirs[label] = combined

full_pool = pd.concat(
    [df.drop(columns=[KEY_COL]) for df in reservoirs.values() if df is not None],
    ignore_index=True,
)
full_pool = full_pool.replace([np.inf, -np.inf], np.nan).fillna(0)
feature_cols = [c for c in full_pool.columns if c != 'label']

# dedup #1 (full feature space), same as dataprep, before any split/feature-selection decision
full_pool = full_pool.drop_duplicates().sample(frac=1, random_state=RANDOM).reset_index(drop=True)

# provisional train/val/test split per label, same proportions as dataprep, so feature
# selection below is train-only, matching the real pipeline
full_pool['split'] = 'test'
for label, idx in full_pool.groupby('label').groups.items():
    n_train = int(round(len(idx) * 0.70))
    n_val = int(round(len(idx) * 0.15))
    full_pool.loc[idx[:n_train], 'split'] = 'train'
    full_pool.loc[idx[n_train:n_train + n_val], 'split'] = 'val'

train_rows = full_pool[full_pool['split'] == 'train']
rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM, n_jobs=-1)
rf.fit(train_rows[feature_cols], train_rows['label'])
importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
selected = importances.head(args.top_k).index.tolist()
print(f"\nSelected {len(selected)} features:", selected)


def round_sig(values, sig):
    with np.errstate(divide='ignore', invalid='ignore'):
        mag = np.floor(np.log10(np.abs(values)))
    mag[~np.isfinite(mag)] = 0
    factor = 10.0 ** (sig - 1 - mag)
    return np.round(values * factor) / factor


print("\n=== Per-label uniqueness, before vs. after reduction ===")
rounded_by_label = {}
values_by_label = {}
for label in CHECK_LABELS:
    sub = full_pool[full_pool['label'] == label]
    raw_pool = len(sub)
    unique_full = sub[feature_cols].drop_duplicates().shape[0]
    unique_reduced_exact = sub[selected].drop_duplicates().shape[0]

    values = sub[selected].to_numpy(dtype=float)
    values_by_label[label] = values
    rounded = pd.DataFrame(round_sig(values, args.round_sig), columns=selected)
    unique_reduced_rounded = rounded.drop_duplicates().shape[0]
    rounded_by_label[label] = rounded

    print(f"\n{label}:")
    print(f"  raw reservoir pool (pre-dedup, full {len(feature_cols)} features): {raw_pool}")
    print(f"  unique at full feature resolution (bit-exact):                     {unique_full}")
    print(f"  unique after reducing to {len(selected)} selected features (bit-exact): {unique_reduced_exact}")
    print(f"  unique after reduce + round to {args.round_sig} sig figs (raw units):  {unique_reduced_rounded}")

if len(CHECK_LABELS) > 1:
    print("\n=== Pairwise similarity (rounded, reduced feature space) ===")
    for i, a in enumerate(CHECK_LABELS):
        for b in CHECK_LABELS[i + 1:]:
            merged = pd.concat([
                rounded_by_label[a].assign(label=a),
                rounded_by_label[b].assign(label=b),
            ], ignore_index=True)
            group_cols = [c for c in merged.columns if c != 'label']
            g = merged.groupby(group_cols)['label'].agg(['nunique', 'count'])
            shared_groups = int((g['nunique'] > 1).sum())
            shared_rows = int(g.loc[g['nunique'] > 1, 'count'].sum())
            total_rows = len(merged)
            total_groups = len(g)
            print(f"\n{a} vs {b}:")
            print(f"  combined rows: {total_rows}, distinct rounded groups: {total_groups}")
            print(f"  groups containing BOTH labels: {shared_groups}")
            print(f"  rows in a group shared with the other label: {shared_rows} "
                  f"({100 * shared_rows / total_rows:.2f}% of combined rows)")

            # Per-attribute separation: for each selected feature, how far apart are the
            # two labels' typical (raw) values, relative to their own spread?
            # Cohen's d = (mean_a - mean_b) / pooled_std -- a scale-free effect size, same
            # units across every feature regardless of the feature's raw magnitude.
            # |d| < 0.2 negligible, 0.2-0.5 small, 0.5-0.8 medium, > 0.8 large (standard convention).
            Xa, Xb = values_by_label[a], values_by_label[b]
            mean_a, mean_b = Xa.mean(axis=0), Xb.mean(axis=0)
            std_a, std_b = Xa.std(axis=0), Xb.std(axis=0)
            pooled_std = np.sqrt((std_a ** 2 + std_b ** 2) / 2)
            pooled_std_safe = pooled_std.copy()
            pooled_std_safe[pooled_std_safe == 0] = np.nan  # both labels constant here -> d undefined, not 0
            cohens_d = (mean_a - mean_b) / pooled_std_safe

            # Robust counterpart (median / MAD instead of mean / std): outliers can inflate
            # std and shrink Cohen's d, making two groups look more similar than their bulk
            # actually is. MAD is scaled by 1.4826 so it's comparable to std under normality.
            median_a, median_b = np.median(Xa, axis=0), np.median(Xb, axis=0)
            mad_a = 1.4826 * np.median(np.abs(Xa - median_a), axis=0)
            mad_b = 1.4826 * np.median(np.abs(Xb - median_b), axis=0)
            pooled_mad = np.sqrt((mad_a ** 2 + mad_b ** 2) / 2)
            pooled_mad_safe = pooled_mad.copy()
            pooled_mad_safe[pooled_mad_safe == 0] = np.nan
            robust_d = (median_a - median_b) / pooled_mad_safe

            per_feature = pd.DataFrame({
                f'{a}_mean': mean_a, f'{a}_std': std_a,
                f'{b}_mean': mean_b, f'{b}_std': std_b,
                'cohens_d': cohens_d,
                f'{a}_median': median_a, f'{b}_median': median_b,
                'robust_d': robust_d,
                'abs_d': np.abs(cohens_d),
            }, index=selected).sort_values('abs_d', ascending=False).drop(columns='abs_d')

            print(f"\n  Per-attribute separation ({a} vs {b}, raw feature units, "
                  f"sorted by |Cohen's d| descending):")
            print(per_feature.to_string(float_format=lambda v: f"{v:.4g}"))
            n_negligible = int((np.abs(cohens_d) < 0.2).sum())
            n_nan = int(np.isnan(cohens_d).sum())
            print(f"\n  {n_negligible} / {len(selected)} features have |d| < 0.2 (negligible separation)"
                  + (f", {n_nan} undefined (constant on both labels)" if n_nan else ""))

            # If mean/std-based d and median/MAD-based d tell different stories, that's the
            # signature of outliers distorting the mean/std picture -- flag it explicitly
            # rather than silently trusting whichever number happens to be printed first.
            both_defined = ~(np.isnan(cohens_d) | np.isnan(robust_d))
            disagreement = both_defined & (np.abs(cohens_d) < 0.2) & (np.abs(robust_d) >= 0.2)
            n_disagree = int(disagreement.sum())
            if n_disagree:
                print(f"\n  WARNING: {n_disagree} feature(s) look negligible by mean/std (Cohen's d) "
                      f"but NOT by median/MAD (robust d) -- outliers are likely masking real "
                      f"separation on these: {[f for f, flag in zip(selected, disagreement) if flag]}")
            else:
                print(f"\n  Mean/std and median/MAD agree on which features separate {a} from {b} -- "
                      f"the near-zero separation is not an outlier artifact.")
