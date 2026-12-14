# 1-nearest-neighbor for N-BaIoT.

import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix

import baselines

parser = argparse.ArgumentParser(
    description="Run a 1-NN classifier on N-BaIoT as a memorization control for the RF baseline."
)
parser.add_argument(
    "--dataset",
    required=True,
    help="Path to the sampled/split N-BaIoT CSV (output of N-BaIoT_dataprep.py)"
)
args = parser.parse_args()

data = pd.read_csv(args.dataset, low_memory=False)

print("\nLoaded dataset:")
print(data.shape)
print(data['label'].value_counts())

train_data = data[data['split'] == 'train'].drop(columns=['split'])
test_data = data[data['split'] == 'test'].drop(columns=['split'])

for split_name, split_df in [('train', train_data), ('test', test_data)]:
    if len(split_df) == 0:
        raise ValueError(f"'{split_name}' split has 0 rows -- check {args.dataset}")

train_features = train_data.drop(columns=['label'])
test_features = test_data.drop(columns=['label'])
train_label = train_data['label']
test_label = test_data['label']

numeric = train_features.columns  # already RF-selected in N-BaIoT_dataprep.py

scaler = StandardScaler()
train_features[numeric] = scaler.fit_transform(train_features[numeric])
test_features[numeric] = scaler.transform(test_features[numeric])

print(f'Train: {train_features.shape}  Test: {test_features.shape}')

label_encoder = LabelEncoder()
label_encoder.fit(train_label)
train_label_enc = label_encoder.transform(train_label)
test_label_enc = label_encoder.transform(test_label)

# Same leak diagnostic as N-BaIoT_model.py, so "seen in train" vs "not in train"
# accuracy is directly comparable to the RF numbers already reported.
train_keys = set(map(tuple, np.round(train_features.values, 6)))
test_rows = np.round(test_features.values, 6)
in_train = np.array([tuple(r) in train_keys for r in test_rows])
print("\nunique test rows:", len(set(map(tuple, test_rows))), "of", len(test_rows))
print("test rows exactly in train:", in_train.mean())

print("\nFitting 1-NN...")
nn = KNeighborsClassifier(n_neighbors=1, n_jobs=-1)
nn.fit(train_features.values, train_label_enc)
y_pred = nn.predict(test_features.values)

overall_metrics = baselines.compute_classification_metrics(test_label_enc, y_pred)
print("\n1-NN overall:")
for k, v in overall_metrics.items():
    print(f"  {k}: {v:.6f}")

print("\n1-NN acc, rows seen in train:    ", (y_pred[in_train] == test_label_enc[in_train]).mean())
print("1-NN acc, rows not in train:    ", (y_pred[~in_train] == test_label_enc[~in_train]).mean())

print("\n1-NN classification report:")
print(classification_report(
    test_label_enc, y_pred, labels=range(len(label_encoder.classes_)),
    target_names=label_encoder.classes_, zero_division=0,
))
print(confusion_matrix(test_label_enc, y_pred))

# Per-label accuracy split by seen/not-seen-in-train, so a class that's only "easy"
# because of near-twins (e.g. gafgyt_tcp/udp) shows up even if the overall number looks fine.
print("\nPer-label accuracy, rows NOT seen in train (the only numbers immune to memorization):")
mask = ~in_train
per_label = pd.DataFrame({
    'label': label_encoder.inverse_transform(test_label_enc[mask]),
    'correct': (y_pred[mask] == test_label_enc[mask]),
})
summary = per_label.groupby('label')['correct'].agg(['mean', 'count']).rename(columns={'mean': 'accuracy'})
print(summary.reindex(label_encoder.classes_))
