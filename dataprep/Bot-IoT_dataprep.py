import os
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

RANDOM = 42
TARGET = 30_000
TOP_K_FEATURES = 20  # correlation-based feature selection
REDUNDANCY_THRESHOLD = 0.95  # drop features this correlated with an already-kept feature
LABEL_COLS = ['attack', 'category']
CATEGORY_COLS = ['proto', 'state', 'flgs']

# Get Dataset path
parser = argparse.ArgumentParser()
parser.add_argument(
    "--dataset",
    required=True,
    help="Path to the raw Bot-IoT dataset folder"
)
parser.add_argument(
    "--output",
    default="data/Bot-IoT_sampled.csv",
    help="Path to write the sampled CSV"
)

args = parser.parse_args()
DATASET_FOLDER = args.dataset

DROP_COLS = [
    'pkSeqID', 'seq', 'subcategory', 'stime', 'ltime',
    'saddr', 'daddr', 'smac', 'dmac', 'soui', 'doui', 'sco', 'dco',
]
CLASSES = ['Reconnaissance', 'Normal', 'DoS_DDoS', 'Theft']
MERGE_CATEGORIES = {'DoS': 'DoS_DDoS', 'DDoS': 'DoS_DDoS'}
KEY_COL = '_reservoir_key'

rng = np.random.default_rng(RANDOM)


def parse_ports(series):
    s = series.astype(str).str.strip()
    is_hex = s.str.lower().str.startswith('0x')

    result = pd.to_numeric(s.where(~is_hex), errors='coerce')
    if is_hex.any():
        result.loc[is_hex] = s.loc[is_hex].apply(lambda v: int(v, 16))

    return result.astype('float64')

# keep uniform random sample per label
reservoirs = {c: None for c in CLASSES}
seen = {c: 0 for c in CLASSES}

for filename in sorted(os.listdir(DATASET_FOLDER)):
    if not filename.endswith('.csv'):
        continue

    filepath = os.path.join(DATASET_FOLDER, filename)
    print("Loading:", filename)

    for chunk in pd.read_csv(filepath, chunksize=100_000, low_memory=False):
        chunk.columns = chunk.columns.str.strip()
        chunk = chunk.drop(columns=DROP_COLS, errors='ignore')
        chunk['sport'] = parse_ports(chunk['sport'])
        chunk['dport'] = parse_ports(chunk['dport'])
        # remove NaN
        numeric_cols = chunk.select_dtypes(include=np.number).columns
        chunk[numeric_cols] = chunk[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

        chunk['category'] = chunk['category'].replace(MERGE_CATEGORIES)

        for category, class_data in chunk.groupby('category'):
            if category not in CLASSES:
                continue

            seen[category] += len(class_data)
            class_data = class_data.copy()
            class_data[KEY_COL] = rng.random(len(class_data))

            combined = class_data if reservoirs[category] is None else pd.concat(
                [reservoirs[category], class_data], ignore_index=True
            )
            if len(combined) > TARGET:
                combined = combined.nlargest(TARGET, KEY_COL)
            reservoirs[category] = combined

    print("Rows seen so far:", seen)

# oversample/undersample after split
SPLIT_RATIOS = {'train': 0.70, 'val': 0.15, 'test': 0.15}
TRAIN_TARGET = round(TARGET * SPLIT_RATIOS['train'])

raw_splits_by_category = {}
for category in CLASSES:
    if reservoirs[category] is None:
        print(f"Warning: no rows found for category {category}, skipping")
        continue

    pool = reservoirs[category].drop(columns=[KEY_COL])
    # drop exact duplicates
    pool = pool.drop_duplicates().reset_index(drop=True)
    pool = pool.sample(frac=1, random_state=RANDOM).reset_index(drop=True)

    n_train = int(round(len(pool) * SPLIT_RATIOS['train']))
    n_val = int(round(len(pool) * SPLIT_RATIOS['val']))
    raw_splits_by_category[category] = {
        'train': pool.iloc[:n_train],
        'val': pool.iloc[n_train:n_train + n_val],
        'test': pool.iloc[n_train + n_val:],
    }

# only training set is resampled to target samples
parts = {}
for split in SPLIT_RATIOS:
    split_df = pd.concat(
        [raw_splits_by_category[c][split].assign(category=c) for c in raw_splits_by_category],
        ignore_index=True,
    )

    if split == 'train':
        counts = split_df['category'].value_counts()
        resampled = []
        for c, group in split_df.groupby('category'):
            n = counts[c]
            if n != TRAIN_TARGET:
                action = 'undersampling' if n > TRAIN_TARGET else 'oversampling (with replacement)'
                print(f"train/{c}: {n} raw rows, {action} to {TRAIN_TARGET}")
                group = group.sample(n=TRAIN_TARGET, replace=n < TRAIN_TARGET, random_state=RANDOM)
            resampled.append(group)
        split_df = pd.concat(resampled, ignore_index=True)
    else:
        print(f"\n{split}: keeping real class distribution (no resampling)")
        print(split_df['category'].value_counts())

    parts[split] = split_df

data = pd.concat(
    [df.assign(split=split) for split, df in parts.items()],
    ignore_index=True,
)

print("\nSampled dataset:")
print(data.shape)
print(data.groupby('split')['category'].value_counts())

train_mask = data['split'] == 'train'

for col in CATEGORY_COLS:
    le = LabelEncoder()
    data[col] = data[col].astype(str)

    le.fit(data.loc[train_mask, col])
    train_classes = set(le.classes_)
    data[col] = data[col].apply(lambda x: x if x in train_classes else '__unseen__')

    if '__unseen__' not in le.classes_:
        le.classes_ = np.append(le.classes_, '__unseen__')

    data[col] = le.transform(data[col])

data = data.replace([np.inf, -np.inf], np.nan)
na_counts = data.isna().sum()
print("\nNaN counts before feature selection:")
print(na_counts[na_counts > 0])
data = data.fillna(0)

# Correlation-based Feature Selection (CFS)
def select_features_by_correlation(X, y, top_k, redundancy_threshold):
    constant_cols = X.columns[X.std() == 0]
    if len(constant_cols) > 0:
        print(f"Dropping {len(constant_cols)} zero-variance columns from CFS candidacy: {constant_cols.tolist()}")
        X = X.drop(columns=constant_cols)

    corr_matrix = X.corr().abs()

    y_onehot = pd.get_dummies(pd.Series(y, index=X.index))
    per_class_corr = pd.DataFrame({cls: X.corrwith(y_onehot[cls]) for cls in y_onehot.columns})
    target_corr = per_class_corr.abs().max(axis=1).fillna(0)
    ranked = target_corr.sort_values(ascending=False).index.tolist()

    selected = []
    for feature in ranked:
        if any(corr_matrix.loc[feature, kept] > redundancy_threshold for kept in selected):
            continue
        selected.append(feature)
        if len(selected) >= top_k:
            break

    return selected

train_features = data.loc[train_mask].drop(columns=LABEL_COLS + ['split'])
train_label_enc = LabelEncoder().fit_transform(data.loc[train_mask, 'category'])

selected_features = select_features_by_correlation(
    train_features, train_label_enc, TOP_K_FEATURES, REDUNDANCY_THRESHOLD
)
print(f"\nSelected {len(selected_features)} features via correlation-based selection:")
print(selected_features)

data = data[selected_features + LABEL_COLS + ['split']]

key = pd.util.hash_pandas_object(data[selected_features + ['category']], index=False)
in_train = key.isin(key[data['split'] == 'train'])
in_val = key.isin(key[data['split'] == 'val'])
leaked = ((data['split'] == 'val') & in_train) | ((data['split'] == 'test') & (in_train | in_val))
print("\nVal/test rows dropped as duplicates of an earlier split:")
print(data[leaked].groupby('split')['category'].value_counts())
data = data[~leaked]

output_dir = os.path.dirname(args.output)
if output_dir:
    os.makedirs(output_dir, exist_ok=True)

data.to_csv(args.output, index=False)
print(f"\nSaved sampled dataset to {args.output}")
