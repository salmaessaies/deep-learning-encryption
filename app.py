from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model

from preprocessing import encode_message, decode_ids, KEY_DIM

app = Flask(__name__)

alice = load_model("alice_model.keras")
bob = load_model("bob_model.keras")
eve = load_model("eve_model.keras")


def decode_prediction(pred_probs):
    pred_ids = np.argmax(pred_probs, axis=-1)
    return decode_ids(pred_ids)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        original = request.form["message"]

        msg = np.array([encode_message(original)], dtype=np.int32)
        key = np.random.randint(0, 2, size=(1, KEY_DIM)).astype(np.float32)

        cipher = alice.predict([msg, key], verbose=0)
        bob_pred = bob.predict([cipher, key], verbose=0)
        eve_pred = eve.predict(cipher, verbose=0)

        bob_output = decode_prediction(bob_pred[0])
        eve_output = decode_prediction(eve_pred[0])

        result = {
            "original": original,
            "cipher": np.array2string(cipher[0][0][:12], precision=4),
            "bob": bob_output,
            "eve": eve_output,
            "key": "".join(map(str, key[0][:16].astype(int)))
        }

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)