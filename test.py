import numpy as np
from tensorflow.keras.models import load_model
from preprocessing import encode_message, decode_ids, KEY_DIM

alice = load_model("alice_model.keras")
bob = load_model("bob_model.keras")
eve = load_model("eve_model.keras")

def decode_prediction(pred_probs):
    pred_ids = np.argmax(pred_probs, axis=-1)
    return decode_ids(pred_ids)

test_messages = [
    "meeting moved to 3 pm in room 204 please send the final report before friday",
    "helloworld",
    "your verification code is 483921",
    "the package will arrive tomorrow at 10 am",
    "confidential project discussion starts at 2 pm",
    "employee access approved for zone b",
    "the exam will begin at 9 o clock",
    "call me when you arrive at the station"
]

for text in test_messages:
    msg = np.array([encode_message(text)], dtype=np.int32)
    key = np.random.randint(0, 2, size=(1, KEY_DIM)).astype(np.float32)

    cipher = alice.predict([msg, key], verbose=0)
    bob_pred = bob.predict([cipher, key], verbose=0)
    eve_pred = eve.predict(cipher, verbose=0)

    print("\n" + "=" * 70)
    print("Original :", decode_ids(msg[0]))
    print("Bob      :", decode_prediction(bob_pred[0]))
    print("Eve      :", decode_prediction(eve_pred[0]))
    print("=" * 70)