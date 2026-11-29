import torch
import time
import torchmetrics
from torch.utils.data import Dataset, DataLoader, random_split
from Model import SeqCNN, vocab_from_file, tokenize, MAX_SEQ_LEN, DROPOUT_PROB
import pandas as pd

NUM_CLASSES = 6
EPOCHS = 20
LEARNING_RATE = 0.001
BATCH_SIZE = 32

vocab_dict = vocab_from_file("vocab.txt")  # Load vocab IDs
model = SeqCNN(vocab_size=len(vocab_dict), num_classes=NUM_CLASSES)
model.to("mps")

# --- Preprocessing ---
df = pd.read_csv("Dataset.csv")  # Columns: file_name, name, sequence, function

# One-hot encode the 'function' column into new 'label' column
function_dummies = pd.get_dummies(df["function"], dtype="int")
df["label"] = function_dummies.values.tolist()

# Map label names to their index
label_names = function_dummies.columns.tolist()
label_map = {name: i for i, name in enumerate(label_names)}
print(label_map)

# Generate class weights to balance the dataset
label_sums = torch.tensor(function_dummies.sum(axis=0).values, dtype=torch.float32)
label_weights = (len(df) / label_sums)
label_weights = torch.sqrt(label_weights)
weights_list = label_weights.tolist()

print("\n--- Label Weights ---")
for index, weight in enumerate(weights_list):
    print(f"{label_names[index]}: {weight:.2f}")


# --- PyTorch Dataset ---
class LocalizationDataset(Dataset):
    def __init__(self, dataframe, sequence_col, label_col):
        self.sequences = dataframe[sequence_col].tolist()
        self.labels = dataframe[label_col].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        label = self.labels[idx]
        return sequence, label


# Split dataset into training and validation sets
full_dataset = LocalizationDataset(df, "sequence", "label")
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

generator = torch.Generator().manual_seed(42)
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

print(f"\nFull dataset size: {len(full_dataset)}")
print(f"Training set size: {train_size}")
print(f"Validation set size: {val_size}")


# Define collate function that generates integer ids for each AA string
def collate_fn_with_ids(batch):
    if batch is None:
        return
    sequences, labels = zip(*batch)

    ids_batch = []
    for seq in sequences:
        ids = tokenize(seq, vocab_dict, max_len=MAX_SEQ_LEN)
        ids_batch.append(ids)

    ids_batch = torch.tensor(ids_batch, dtype=torch.int)
    label_batch = torch.tensor(labels, dtype=torch.float32)

    return ids_batch, label_batch


# Create Data Loaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn_with_ids, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn_with_ids, drop_last=True)


# --- Training ---
criterion = torch.nn.BCEWithLogitsLoss(pos_weight=label_weights).to("mps")
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

val_accuracy = torchmetrics.Accuracy(task="multilabel", num_labels=NUM_CLASSES, average="none").to("mps")
val_precision = torchmetrics.Precision(task="multilabel", num_labels=NUM_CLASSES, average="none").to("mps")
val_recall = torchmetrics.Recall(task="multilabel", num_labels=NUM_CLASSES, average="none").to("mps")
val_f1 = torchmetrics.F1Score(task="multilabel", num_labels=NUM_CLASSES, average="none").to("mps")

print(f"\n---Starting Training---")
curr_epoch = 1
for epoch in range(EPOCHS):

    model.train()
    step = 0
    steps_per_epoch = int(train_size / BATCH_SIZE)
    print(f"\nEpoch {curr_epoch}...")
    for input_ids, labels in train_loader:
        start_time = time.perf_counter()
        input_ids, labels = input_ids.to("mps"), labels.to("mps")
        optimizer.zero_grad()

        outputs = model(input_ids)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        step += 1
        print(f"\rStep: {step}/{steps_per_epoch} (Loss: {loss.item():.2f})", end="", flush=True)
        elapsed_time = time.perf_counter() - start_time

    # Validation
    model.eval()
    test_loss = 0
    val_accuracy.reset()
    val_precision.reset()
    val_recall.reset()
    val_f1.reset()

    step = 0
    steps_per_epoch = int(val_size / BATCH_SIZE)
    print("\nValidating...")
    with torch.no_grad():
        for input_ids, labels in val_loader:
            input_ids, labels = input_ids.to("mps"), labels.to("mps")
            outputs = model(input_ids)
            loss = criterion(outputs, labels)

            step += 1
            test_loss += loss.item()
            val_accuracy.update(outputs, labels)
            val_precision.update(outputs, labels)
            val_recall.update(outputs, labels)
            val_f1.update(outputs, labels)

    avg_val_loss = test_loss / (val_size / BATCH_SIZE)
    accuracy = val_accuracy.compute().tolist()
    precision = val_precision.compute().tolist()
    recall = val_recall.compute().tolist()
    f1_score = val_f1.compute().tolist()

    curr_epoch += 1
    print(f"Average Validation Loss: {avg_val_loss:.2f}")
    for index, label in enumerate(label_map):
        print(f"{label} | Accuracy {accuracy[index]:.2f}, Precision: {precision[index]:.2f}, Recall: {recall[index]:.2f}, F1:{f1_score[index]:.2f}")

print("\nTraining finished!")

# Write validation results to file
with open("validation.txt", "w") as file:
    print(f"Epochs: {EPOCHS}", file=file)
    print(f"Dropout: {DROPOUT_PROB}", file=file)
    print(f"Batch Size: {BATCH_SIZE}", file=file)
    print(f"Label Indexes: {label_map}", file=file)
    print("\n---Label Weights---\n", file=file)
    for index, weight in enumerate(weights_list):
        print(f"{label_names[index]}: {weight:.2f}", file=file)

    print("\n--- Validation Results---\n", file=file)
    print(f"Average Validation Loss: {avg_val_loss:.2f}\n", file=file)
    for index, label in enumerate(label_map):
        print(f"{label} | Accuracy {accuracy[index]:.2f}, Precision: {precision[index]:.2f}, Recall: {recall[index]:.2f}, F1: {f1_score[index]:.2f}", file=file)

# Save Weights
torch.save(model.state_dict(), 'Prot-FNC.pt')
