from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Dense, Concatenate,
    RepeatVector, Bidirectional, LSTM,
    TimeDistributed, GaussianNoise
)

def build_alice(max_len, vocab_size, key_dim=64, emb_dim=32, cipher_dim=48):
    message_input = Input(shape=(max_len,), dtype="int32", name="message_input")
    key_input = Input(shape=(key_dim,), dtype="float32", name="key_input")

    # Message embedding
    msg_emb = Embedding(
        input_dim=vocab_size,
        output_dim=emb_dim,
        name="msg_embedding"
    )(message_input)

    # Repeat key
    key_repeated = RepeatVector(max_len, name="key_repeat")(key_input)

    # Concatenate
    x = Concatenate(axis=-1)([msg_emb, key_repeated])

    # LSTM encoder
    x = Bidirectional(LSTM(64, return_sequences=True))(x)

    # Cipher
    x = TimeDistributed(
        Dense(cipher_dim, activation="tanh"),
        name="cipher_seq"
    )(x)

    x = GaussianNoise(0.005)(x)

    model = Model([message_input, key_input], x, name="Alice")
    return model