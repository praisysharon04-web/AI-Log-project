import pandas as pd
import re

# Load data
log_df = pd.read_csv("data/HDFS_100k.log_structured.csv")
label_df = pd.read_csv("data/HDFS.anomaly_label.csv")

# Extract BlockId from Content using regex
def extract_block_id(text):
    match = re.search(r'(blk_-?\d+)', str(text))
    if match:
        return match.group(1)
    return None

log_df["BlockId"] = log_df["Content"].apply(extract_block_id)

# Drop rows without BlockId
log_df = log_df.dropna(subset=["BlockId"])

print("After extracting BlockId:")
print(log_df[["Content", "BlockId"]].head())


# Merge with labels
merged_df = log_df.merge(label_df, on="BlockId")

print("\nMerged Data:")
print(merged_df[["BlockId", "EventId", "Label"]].head())


# Group logs into sequences
grouped = merged_df.groupby("BlockId")["EventId"].apply(list)

# Convert to DataFrame
sequence_df = grouped.reset_index()

# Add label for each sequence
label_map = label_df.set_index("BlockId")["Label"]
sequence_df["Label"] = sequence_df["BlockId"].map(label_map)

print("\nSequence Data:")
print(sequence_df.head())

print("\nExample sequence:")
print(sequence_df.iloc[0])



# Convert EventId sequences to numbers

# Get all unique EventIds
all_events = set()
for seq in sequence_df["EventId"]:
    all_events.update(seq)

# Create mapping
event_to_num = {event: idx for idx, event in enumerate(all_events)}

print("\nEvent Mapping Sample:")
print(list(event_to_num.items())[:10])

# Convert sequences
sequence_df["EventSeq"] = sequence_df["EventId"].apply(
    lambda seq: [event_to_num[e] for e in seq]
)

print("\nNumeric Sequence Example:")
print(sequence_df["EventSeq"].iloc[0])

from tensorflow.keras.preprocessing.sequence import pad_sequences

# Get sequences
X_seq = sequence_df["EventSeq"].tolist()

# Convert labels to numbers
y = sequence_df["Label"].map({"Normal": 0, "Anomaly": 1}).values

# Pad sequences
X_padded = pad_sequences(X_seq, maxlen=20, padding='post')

print("\nLSTM Input Shape:", X_padded.shape)
print("Example padded sequence:")
print(X_padded[0])

import numpy as np

# Number of unique events
num_events = len(event_to_num)

# Create feature vectors
def create_feature_vector(seq):
    vec = np.zeros(num_events)
    for e in seq:
        vec[e] += 1
    return vec

X_features = np.array([create_feature_vector(seq) for seq in sequence_df["EventSeq"]])

print("\nFeature vector shape:", X_features.shape)
print("Example feature vector:")
print(X_features[0])


from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report

# Train Isolation Forest
model = IsolationForest(contamination=0.1, random_state=42)
model.fit(X_features)

# Predict
preds = model.predict(X_features)

# Convert predictions:
# -1 → anomaly → 1
#  1 → normal → 0
preds = [1 if p == -1 else 0 for p in preds]

# Actual labels
y_true = y

print("\nModel Evaluation:")
print(classification_report(y_true, preds))

print("\nSample Detected Anomalies:")

count = 0
for i in range(len(preds)):
    if preds[i] == 1:
        print("Sequence:", sequence_df["EventId"].iloc[i])
        print("Actual Label:", y_true[i])
        print("---")
        count += 1
    if count == 5:
        break


# Get anomaly scores
scores = model.decision_function(X_features)

# Define severity
def get_severity(score):
    if score < -0.1:
        return "High"
    elif score < 0:
        return "Medium"
    else:
        return "Low"

severity = [get_severity(s) for s in scores]

# Cost mapping
cost_map = {
    "Low": 5000,
    "Medium": 50000,
    "High": 200000
}

costs = [cost_map[s] for s in severity]

print("\nCost Analysis for first 5:")
for i in range(5):
    print("Severity:", severity[i], "| Cost:", costs[i])

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
import numpy as np

# Autoencoder model
input_dim = X_features.shape[1]

input_layer = Input(shape=(input_dim,))
encoded = Dense(16, activation="relu")(input_layer)
encoded = Dense(8, activation="relu")(encoded)

decoded = Dense(16, activation="relu")(encoded)
decoded = Dense(input_dim, activation="linear")(decoded)

autoencoder = Model(inputs=input_layer, outputs=decoded)

autoencoder.compile(optimizer="adam", loss="mse")

# Train only on NORMAL data
X_train = X_features[y == 0]

autoencoder.fit(X_train, X_train,
                epochs=10,
                batch_size=32,
                shuffle=True,
                verbose=1)

# Reconstruction
reconstructions = autoencoder.predict(X_features)

# Error (how bad reconstruction is)
mse = np.mean(np.power(X_features - reconstructions, 2), axis=1)

# Threshold (top 5% as anomalies)
threshold = np.percentile(mse, 95)

print("\nThreshold:", threshold)

# Predictions
ae_preds = [1 if e > threshold else 0 for e in mse]

print("\nAutoencoder Evaluation:")
print(classification_report(y, ae_preds))


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding

# LSTM model
model_lstm = Sequential()

model_lstm.add(Embedding(input_dim=50, output_dim=16, input_length=20))
model_lstm.add(LSTM(32))
model_lstm.add(Dense(1, activation='sigmoid'))

model_lstm.compile(optimizer='adam',
                   loss='binary_crossentropy',
                   metrics=['accuracy'])

# Train
model_lstm.fit(X_padded, y,
               epochs=5,
               batch_size=32,
               validation_split=0.2)

# Predictions
lstm_preds = model_lstm.predict(X_padded)
lstm_preds = [1 if p > 0.5 else 0 for p in lstm_preds]

print("\nLSTM Evaluation:")
print(classification_report(y, lstm_preds))


# Save results for dashboard
results_df = pd.DataFrame({
    "BlockId": sequence_df["BlockId"],
    "Sequence": sequence_df["EventId"],
    "Actual": y,
    "Predicted": lstm_preds,
    "Severity": severity,
    "Cost": costs
})

results_df.to_csv("results.csv", index=False)

print("\nSaved results.csv")


from sklearn.metrics import accuracy_score, precision_score, recall_score

metrics_df = pd.DataFrame({
    "Model": ["Isolation Forest", "Autoencoder", "LSTM"],
    "Accuracy": [
        accuracy_score(y_true, preds),
        accuracy_score(y, ae_preds),
        accuracy_score(y, lstm_preds)
    ],
    "Precision": [
        precision_score(y_true, preds, zero_division=0),
        precision_score(y, ae_preds, zero_division=0),
        precision_score(y, lstm_preds, zero_division=0)
    ],
    "Recall": [
        recall_score(y_true, preds, zero_division=0),
        recall_score(y, ae_preds, zero_division=0),
        recall_score(y, lstm_preds, zero_division=0)
    ]
})
metrics_df.to_csv("metrics.csv", index=False)
print("\nSaved metrics.csv")