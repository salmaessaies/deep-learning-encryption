from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Bidirectional, LSTM, TimeDistributed

def build_eve(max_len, vocab_size, cipher_dim=48):
    cipher_input = Input(shape=(max_len, cipher_dim), dtype="float32", name="cipher_input")

    # Eve stays smaller than Bob on purpose
    x = Bidirectional(LSTM(32, return_sequences=True))(cipher_input)
    x = Bidirectional(LSTM(32, return_sequences=True))(x)

    output = TimeDistributed(
        Dense(vocab_size, activation="softmax"),
        name="eve_output"
    )(x)

    model = Model(cipher_input, output, name="Eve")
    return model