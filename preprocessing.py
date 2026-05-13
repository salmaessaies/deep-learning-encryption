import pandas as pd
import numpy as np
import re

MAX_LEN = 100
KEY_DIM = 64
RANDOM_SEED = 42

ALPHABET = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;:'\"()-_@#$/")
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
EOS_TOKEN = "<EOS>"

np.random.seed(RANDOM_SEED)

# ============================
# Load dataset
# ============================
data = pd.read_csv(
    "dataset/spam_augmented.csv",
    encoding="latin-1",
    on_bad_lines="skip"
)
data = data[["v1", "v2"]]
data.columns = ["label", "message"]

# ============================
# Clean text
# ============================
def clean_text(text):
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    text = re.sub(r"[^a-zA-Z0-9\s\.,!\?;:'\"()\-_@#$/]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

data["message"] = data["message"].apply(clean_text)
data = data[data["message"].str.len() > 0].reset_index(drop=True)

# ============================
# Vocabulary
# ============================
itos = [PAD_TOKEN, UNK_TOKEN, EOS_TOKEN] + ALPHABET
stoi = {ch: idx for idx, ch in enumerate(itos)}

VOCAB_SIZE = len(itos)

# ============================
# Encode / Decode
# ============================
def encode_message(text, max_len=MAX_LEN):
    text = clean_text(text)

    # Keep one place for EOS
    ids = [stoi.get(ch, stoi[UNK_TOKEN]) for ch in text[:max_len - 1]]

    # Add EOS token
    ids.append(stoi[EOS_TOKEN])

    # Pad to max_len
    while len(ids) < max_len:
        ids.append(stoi[PAD_TOKEN])

    return ids

def decode_ids(ids):
    chars = []
    for idx in ids:
        idx = int(idx)

        if idx == stoi[PAD_TOKEN]:
            continue

        if idx == stoi[EOS_TOKEN]:
            break

        if idx == stoi[UNK_TOKEN]:
            chars.append("?")
        else:
            chars.append(itos[idx])

    return "".join(chars)

# ============================
# Build dataset
# ============================
X = np.array([encode_message(msg) for msg in data["message"]], dtype=np.int32)
keys = np.random.randint(0, 2, size=(len(X), KEY_DIM)).astype(np.float32)
labels = data["label"].values

# ============================
# Debug preview
# ============================
if __name__ == "__main__":
    print("Dataset size:", len(X))
    print("Vocabulary size:", VOCAB_SIZE)
    print("Max length:", MAX_LEN)
    print("Key dimension:", KEY_DIM)
    print("Example encoded:", X[0])
    print("Example decoded:", decode_ids(X[0]))
    print("Example key:", keys[0][:10], "...")