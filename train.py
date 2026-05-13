import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from preprocessing import X, keys, MAX_LEN, KEY_DIM, VOCAB_SIZE, decode_ids
from models.alice import build_alice
from models.bob import build_bob
from models.eve import build_eve

# ============================
# Configuration
BATCH_SIZE = 8
PRETRAIN_AB_EPOCHS = 10
PRETRAIN_EVE_EPOCHS = 3
ADV_EPOCHS = 12

LEARNING_RATE = 0.001
LAMBDA_ADV = 0.4
CIPHER_DIM = 48
SEED = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

# ============================
# Train / Test split
# ============================
X_train, X_test, key_train, key_test = train_test_split(
    X, keys, test_size=0.2, random_state=SEED
)

train_ds = (
    tf.data.Dataset.from_tensor_slices((X_train, key_train))
    .shuffle(2048)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

test_ds = (
    tf.data.Dataset.from_tensor_slices((X_test, key_test))
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# ============================
# Models
# ============================
alice = build_alice(MAX_LEN, VOCAB_SIZE, key_dim=KEY_DIM, cipher_dim=CIPHER_DIM)
bob = build_bob(MAX_LEN, VOCAB_SIZE, key_dim=KEY_DIM, cipher_dim=CIPHER_DIM)
eve = build_eve(MAX_LEN, VOCAB_SIZE, cipher_dim=CIPHER_DIM)

ab_optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
eve_optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

# ============================
# Loss / Accuracy
# ============================
def masked_sparse_ce(y_true, y_pred):
    loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
    mask = tf.cast(tf.not_equal(y_true, 0), tf.float32)  # ignore PAD token
    loss = loss * mask
    return tf.reduce_sum(loss) / (tf.reduce_sum(mask) + 1e-8)

def masked_token_accuracy(y_true, y_pred):
    pred_ids = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
    mask = tf.cast(tf.not_equal(y_true, 0), tf.float32)
    correct = tf.cast(tf.equal(y_true, pred_ids), tf.float32) * mask
    return tf.reduce_sum(correct) / (tf.reduce_sum(mask) + 1e-8)

# ============================
# Phase 1: Pretrain Alice + Bob
# ============================
@tf.function
def pretrain_ab_step(messages, key_batch):
    with tf.GradientTape() as tape:
        cipher = alice([messages, key_batch], training=True)
        bob_pred = bob([cipher, key_batch], training=True)

        bob_loss = masked_sparse_ce(messages, bob_pred)
        bob_acc = masked_token_accuracy(messages, bob_pred)

    ab_vars = alice.trainable_variables + bob.trainable_variables
    grads = tape.gradient(bob_loss, ab_vars)
    ab_optimizer.apply_gradients(zip(grads, ab_vars))

    return bob_loss, bob_acc

# ============================
# Phase 2: Pretrain Eve
# ============================
@tf.function
def pretrain_eve_step(messages, key_batch):
    with tf.GradientTape() as tape:
        cipher = alice([messages, key_batch], training=False)
        eve_pred = eve(cipher, training=True)

        eve_loss = masked_sparse_ce(messages, eve_pred)
        eve_acc = masked_token_accuracy(messages, eve_pred)

    grads = tape.gradient(eve_loss, eve.trainable_variables)
    eve_optimizer.apply_gradients(zip(grads, eve.trainable_variables))

    return eve_loss, eve_acc

# ============================
# Phase 3: Adversarial training
# ============================
@tf.function
def adv_train_step(messages, key_batch):
    # ---- Train Eve ----
    with tf.GradientTape() as tape_eve:
        cipher = alice([messages, key_batch], training=False)
        eve_pred = eve(cipher, training=True)

        eve_loss = masked_sparse_ce(messages, eve_pred)
        eve_acc = masked_token_accuracy(messages, eve_pred)

    eve_grads = tape_eve.gradient(eve_loss, eve.trainable_variables)
    eve_optimizer.apply_gradients(zip(eve_grads, eve.trainable_variables))

    # ---- Train Alice + Bob against Eve ----
    with tf.GradientTape() as tape_ab:
        cipher = alice([messages, key_batch], training=True)
        bob_pred = bob([cipher, key_batch], training=True)
        eve_pred_frozen = eve(cipher, training=False)

        bob_loss = masked_sparse_ce(messages, bob_pred)
        eve_loss_frozen = masked_sparse_ce(messages, eve_pred_frozen)

        total_ab_loss = bob_loss - LAMBDA_ADV * eve_loss_frozen

        bob_acc = masked_token_accuracy(messages, bob_pred)
        eve_acc_frozen = masked_token_accuracy(messages, eve_pred_frozen)

    ab_vars = alice.trainable_variables + bob.trainable_variables
    ab_grads = tape_ab.gradient(total_ab_loss, ab_vars)
    ab_optimizer.apply_gradients(zip(ab_grads, ab_vars))

    return bob_loss, eve_loss_frozen, bob_acc, eve_acc_frozen

# ============================
# Evaluation
# ============================
def evaluate(dataset):
    bob_losses, eve_losses = [], []
    bob_accs, eve_accs = [], []

    for messages, key_batch in dataset:
        cipher = alice([messages, key_batch], training=False)
        bob_pred = bob([cipher, key_batch], training=False)
        eve_pred = eve(cipher, training=False)

        bob_loss = masked_sparse_ce(messages, bob_pred).numpy()
        eve_loss = masked_sparse_ce(messages, eve_pred).numpy()
        bob_acc = masked_token_accuracy(messages, bob_pred).numpy()
        eve_acc = masked_token_accuracy(messages, eve_pred).numpy()

        bob_losses.append(bob_loss)
        eve_losses.append(eve_loss)
        bob_accs.append(bob_acc)
        eve_accs.append(eve_acc)

    return {
        "bob_loss": float(np.mean(bob_losses)),
        "eve_loss": float(np.mean(eve_losses)),
        "bob_acc": float(np.mean(bob_accs)),
        "eve_acc": float(np.mean(eve_accs)),
    }

# ============================
# History
# ============================
history = {
    "train_bob_acc": [],
    "train_eve_acc": [],
    "val_bob_acc": [],
    "val_eve_acc": [],
    "train_bob_loss": [],
    "train_eve_loss": [],
    "val_bob_loss": [],
    "val_eve_loss": [],
}

# ============================
# Phase 1
# ============================
print("=== Phase 1: Pretraining Alice + Bob ===")
for epoch in range(1, PRETRAIN_AB_EPOCHS + 1):
    bob_losses, bob_accs = [], []

    for messages, key_batch in train_ds:
        bob_loss, bob_acc = pretrain_ab_step(messages, key_batch)
        bob_losses.append(bob_loss.numpy())
        bob_accs.append(bob_acc.numpy())

    val_metrics = evaluate(test_ds)

    print(
        f"[Pretrain AB] Epoch {epoch}/{PRETRAIN_AB_EPOCHS} | "
        f"Train Bob Loss: {np.mean(bob_losses):.4f} | "
        f"Train Bob Acc: {np.mean(bob_accs):.4f} | "
        f"Val Bob Acc: {val_metrics['bob_acc']:.4f}"
    )

# ============================
# Phase 2
# ============================
print("\n=== Phase 2: Pretraining Eve ===")
for epoch in range(1, PRETRAIN_EVE_EPOCHS + 1):
    eve_losses, eve_accs = [], []

    for messages, key_batch in train_ds:
        eve_loss, eve_acc = pretrain_eve_step(messages, key_batch)
        eve_losses.append(eve_loss.numpy())
        eve_accs.append(eve_acc.numpy())

    val_metrics = evaluate(test_ds)

    print(
        f"[Pretrain Eve] Epoch {epoch}/{PRETRAIN_EVE_EPOCHS} | "
        f"Train Eve Loss: {np.mean(eve_losses):.4f} | "
        f"Train Eve Acc: {np.mean(eve_accs):.4f} | "
        f"Val Eve Acc: {val_metrics['eve_acc']:.4f}"
    )

# ============================
# Phase 3
# ============================
print("\n=== Phase 3: Adversarial Training ===")
for epoch in range(1, ADV_EPOCHS + 1):
    bob_losses, eve_losses = [], []
    bob_accs, eve_accs = [], []

    for messages, key_batch in train_ds:
        bob_loss, eve_loss, bob_acc, eve_acc = adv_train_step(messages, key_batch)

        bob_losses.append(bob_loss.numpy())
        eve_losses.append(eve_loss.numpy())
        bob_accs.append(bob_acc.numpy())
        eve_accs.append(eve_acc.numpy())

    val_metrics = evaluate(test_ds)

    history["train_bob_loss"].append(float(np.mean(bob_losses)))
    history["train_eve_loss"].append(float(np.mean(eve_losses)))
    history["train_bob_acc"].append(float(np.mean(bob_accs)))
    history["train_eve_acc"].append(float(np.mean(eve_accs)))
    history["val_bob_loss"].append(val_metrics["bob_loss"])
    history["val_eve_loss"].append(val_metrics["eve_loss"])
    history["val_bob_acc"].append(val_metrics["bob_acc"])
    history["val_eve_acc"].append(val_metrics["eve_acc"])

    print(
        f"[ADV] Epoch {epoch}/{ADV_EPOCHS} | "
        f"Train Bob Loss: {np.mean(bob_losses):.4f} | "
        f"Train Eve Loss: {np.mean(eve_losses):.4f} | "
        f"Train Bob Acc: {np.mean(bob_accs):.4f} | "
        f"Train Eve Acc: {np.mean(eve_accs):.4f} | "
        f"Val Bob Acc: {val_metrics['bob_acc']:.4f} | "
        f"Val Eve Acc: {val_metrics['eve_acc']:.4f}"
    )

# ============================
# Final evaluation
# ============================
final_metrics = evaluate(test_ds)

print("\n=== Final Test Metrics ===")
print(f"Bob Loss: {final_metrics['bob_loss']:.4f}")
print(f"Eve Loss: {final_metrics['eve_loss']:.4f}")
print(f"Bob Token Accuracy: {final_metrics['bob_acc']:.4f}")
print(f"Eve Token Accuracy: {final_metrics['eve_acc']:.4f}")

def decode_prediction(pred_probs):
    pred_ids = np.argmax(pred_probs, axis=-1)
    return decode_ids(pred_ids)

sample_count = 5
cipher_test = alice.predict([X_test[:sample_count], key_test[:sample_count]], verbose=0)
bob_pred_test = bob.predict([cipher_test, key_test[:sample_count]], verbose=0)
eve_pred_test = eve.predict(cipher_test, verbose=0)

for i in range(sample_count):
    print("\n" + "=" * 60)
    print(f"Example {i+1}")
    print("Original :", decode_ids(X_test[i]))
    print("Bob      :", decode_prediction(bob_pred_test[i]))
    print("Eve      :", decode_prediction(eve_pred_test[i]))
    print("=" * 60)

# ============================
# Save models
# ============================
alice.save("alice_model.keras")
bob.save("bob_model.keras")
eve.save("eve_model.keras")

# ============================
# Plot accuracy
# ============================
plt.figure(figsize=(8, 5))
plt.plot(history["train_bob_acc"], label="Train Bob Accuracy")
plt.plot(history["train_eve_acc"], label="Train Eve Accuracy")
plt.plot(history["val_bob_acc"], label="Val Bob Accuracy")
plt.plot(history["val_eve_acc"], label="Val Eve Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Token Accuracy")
plt.title("Bob vs Eve Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("accuracy_curves.png")
plt.show()

# ============================
# Plot loss
# ============================
plt.figure(figsize=(8, 5))
plt.plot(history["train_bob_loss"], label="Train Bob Loss")
plt.plot(history["train_eve_loss"], label="Train Eve Loss")
plt.plot(history["val_bob_loss"], label="Val Bob Loss")
plt.plot(history["val_eve_loss"], label="Val Eve Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Bob vs Eve Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("loss_curves.png")
plt.show()
