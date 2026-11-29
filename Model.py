import torch
import torch.nn as nn
import re

MAX_SEQ_LEN = 512
EMBEDDING_DIMS = 4
PADDING_ID = 0
FILTER_COUNT = 32
DROPOUT_PROB = 0.5


# --- Custom Layers ---
class BSCtoBC1S(nn.Module):  # Reshape embeddings for input to Conv2D
    def forward(self, x):
        # [Batch, MAX_SEQ_LEN, EMBEDDING_DIM] -> [Batch, EMBEDDING_DIM, 1, MAX_SEQ_LEN}
        return x.permute(0, 2, 1).unsqueeze(2)


class Conv2DBlock(nn.Module):  # Parallel Convolutions
    def __init__(self, emb_dim, filter_count):
        super().__init__()

        # Search for motifs within 5-, 9-, 15-, and 25- length k-mers
        self.conv5 = nn.Conv2d(emb_dim, filter_count, kernel_size=(1, 5), padding="same")
        self.conv9 = nn.Conv2d(emb_dim, filter_count, kernel_size=(1, 9), padding="same")
        self.conv15 = nn.Conv2d(emb_dim, filter_count, kernel_size=(1, 15), padding="same")
        self.conv25 = nn.Conv2d(emb_dim, filter_count, kernel_size=(1, 25), padding="same")
        self.dropout = nn.Dropout(DROPOUT_PROB)

    def forward(self, x):

        # 2D Convolution along the length -> [Batch, FILTER_COUNT, 1, MAX_SEQ_LEN]
        c5 = nn.functional.relu(self.conv5(x))
        c9 = nn.functional.relu(self.conv9(x))
        c15 = nn.functional.relu(self.conv15(x))
        c25 = nn.functional.relu(self.conv25(x))

        # Sum along the length -> (Batch, FILTER_COUNT, 1, 1)
        p5 = torch.sum(c5, dim=3, keepdim=True)
        p9 = torch.sum(c9, dim=3, keepdim=True)
        p15 = torch.sum(c15, dim=3, keepdim=True)
        p25 = torch.sum(c25, dim=3, keepdim=True)

        # Concatenate along the feature dimension -> [Batch, FILTER_COUNT * 4, 1, 1]
        concat = torch.cat([p5, p9, p15, p25], dim=1)
        concat = self.dropout(concat)

        return concat


# --- Full Model ---
class SeqCNN(nn.Module):
    def __init__(self, vocab_size, num_classes):
        super().__init__()

        self.model = nn.Sequential(
            # Input: (Batch, MAX_SEQ_LEN)
            nn.Embedding(num_embeddings=vocab_size, embedding_dim=EMBEDDING_DIMS, padding_idx=PADDING_ID),
            BSCtoBC1S(),
            Conv2DBlock(emb_dim=EMBEDDING_DIMS, filter_count=FILTER_COUNT),
            nn.Flatten(),
            nn.Linear((FILTER_COUNT * 4), (FILTER_COUNT * 2)),
            nn.ReLU(),
            nn.Linear((FILTER_COUNT * 2), FILTER_COUNT),
            nn.ReLU(),
            nn.Linear(FILTER_COUNT, num_classes)
            # Output: (Batch, num_classes)
        )

    def forward(self, x):
        return self.model(x)


# --- Helper Functions ---
def vocab_from_file(txt_file):
    word_to_id = {}
    try:
        with open(txt_file, "r", encoding="utf-8") as f:
            for index, line in enumerate(f):
                word = line.strip()   # Remove whitespace/newlines
                if word:
                    word_to_id[word] = index + 1

        return word_to_id

    except FileNotFoundError:
        print(f"Error: The file '{txt_file}' was not found.")
        return {}


def tokenize(text, vocab_dict, max_len):
    clean_text = text.upper()  # Uppercase
    clean_text = "".join(clean_text.split())  # Remove all whitespaces
    clean_text = re.sub(r"\d", "", clean_text)  # Replace numeric chars with "X"

    clean_text = clean_text.replace("U", "X")  # Replace rare AAs with "X"
    clean_text = clean_text.replace("Z", "X")
    clean_text = clean_text.replace("O", "X")
    clean_text = clean_text.replace("B", "X")

    mapped_values = [vocab_dict.get(char, vocab_dict["X"]) for char in clean_text]

    if len(mapped_values) > max_len:
        mapped_values = mapped_values[:max_len]  # Truncate

    elif len(mapped_values) < max_len:
        padding_needed = max_len - len(mapped_values)
        mapped_values.extend([0] * padding_needed)  # Pad with zeros

    return mapped_values


# --- Test ---
vocab = vocab_from_file("vocab.txt")
print(f"Vocab: {vocab}")
input_ids = torch.randint(1, len(vocab), (1, MAX_SEQ_LEN))
print(f"Input Shape: {input_ids.shape}")
model = SeqCNN(vocab_size=len(vocab), num_classes=10)
output = model(input_ids)
