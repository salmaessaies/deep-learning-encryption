from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Concatenate, RepeatVector,
    Bidirectional, LSTM, TimeDistributed
)

def build_bob(max_len, vocab_size, key_dim=64, cipher_dim=48):
    cipher_input = Input(shape=(max_len, cipher_dim), dtype="float32", name="cipher_input")
    key_input = Input(shape=(key_dim,), dtype="float32", name="key_input")

    key_repeated = RepeatVector(max_len, name="key_repeat")(key_input)

    x = Concatenate(axis=-1)([cipher_input, key_repeated])

    # Stronger decoder for Bob
    x = Bidirectional(LSTM(128, return_sequences=True))(x)
    x = Bidirectional(LSTM(128, return_sequences=True))(x)

    output = TimeDistributed(
        Dense(vocab_size, activation="softmax"),
        name="bob_output"
    )(x)

    model = Model([cipher_input, key_input], output, name="Bob")
    return model