import numpy as np
from tensorflow.keras.models import load_model
from preprocessing import encode_message, decode_ids, KEY_DIM

# Charger les modèles
alice = load_model("alice_model.keras")
bob = load_model("bob_model.keras")
eve = load_model("eve_model.keras")

def decode_prediction(pred_probs):
    pred_ids = np.argmax(pred_probs, axis=-1)
    return decode_ids(pred_ids)

print("🔐 Neural Encryption System")
print("Tape un message (ou 'exit' pour quitter)\n")

while True:
    text = input("👉 Enter message: ")

    if text.lower() == "exit":
        break

    # Encoder message
    msg = np.array([encode_message(text)], dtype=np.int32)

    # Générer clé
    key = np.random.randint(0, 2, size=(1, KEY_DIM)).astype(np.float32)

    # 🔐 Alice (chiffrement)
    cipher = alice.predict([msg, key], verbose=0)

    # 🔓 Bob (décryptage)
    bob_pred = bob.predict([cipher, key], verbose=0)

    # 🚫 Eve (attaque)
    eve_pred = eve.predict(cipher, verbose=0)

    print("\n" + "=" * 60)

    # Message original
    print("📩 Original Message :")
    print(text)

    # Chiffrement Alice (afficher un extrait)
    print("\n🔐 Alice Cipher (Encrypted) :")
    print(cipher[0][0][:10])   # 10 premières valeurs

    # Bob
    print("\n🔓 Bob Decrypted :")
    print(decode_prediction(bob_pred[0]))

    # Eve
    print("\n🚫 Eve Attempt :")
    print(decode_prediction(eve_pred[0]))

    print("=" * 60 + "\n")