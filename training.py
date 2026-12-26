"""Train the model with the candles saved by iq.py and measure it with candles that it never saw."""

import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import LSTM, BatchNormalization, Dense, Dropout, Input
from tensorflow.keras.models import Sequential

from features import make_sequences

CANDLE_SECONDS = 60
LEARNING_RATE = 0.001
EPOCHS = 40
BATCH_SIZE = 256
PAYOUT = 0.86


def load(path):
    """Model inputs, and how much the price moved in the next candle, which is the one that is bet on."""
    candles = pd.read_csv(path, index_col='from')
    x, times = make_sequences(candles)
    close = candles['close']
    move = close.reindex(times + CANDLE_SECONDS).to_numpy() - close.reindex(times).to_numpy()
    known = ~np.isnan(move)
    return x[known], move[known]


def balanced(x, move):
    """As many calls as puts. The candles that end where they started are not used."""
    calls, puts = np.flatnonzero(move > 0), np.flatnonzero(move < 0)
    size = min(len(calls), len(puts))
    rng = np.random.default_rng(0)
    chosen = np.concatenate([rng.choice(calls, size, replace=False), rng.choice(puts, size, replace=False)])
    rng.shuffle(chosen)
    return x[chosen], (move[chosen] > 0).astype(int)


def build_model(shape):
    model = Sequential([
        Input(shape),
        LSTM(128, return_sequences=True), Dropout(0.2), BatchNormalization(),
        LSTM(128, return_sequences=True), Dropout(0.1), BatchNormalization(),
        LSTM(128), Dropout(0.2), BatchNormalization(),
        Dense(32, activation='relu'), Dropout(0.2),
        Dense(2, activation='softmax'),  # put, call
    ])
    model.compile(loss='sparse_categorical_crossentropy', metrics=['accuracy'],
                  optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE))
    return model


def report(probabilities, move):
    """Hits of the bets and profit for each $1. A tie gives the money back."""
    print(f'Break-even with a payout of {PAYOUT}: {1 / (1 + PAYOUT):.1%} of hits')
    for confidence in (0.5, 0.52, 0.55, 0.6):
        used = (probabilities.max(axis=1) > confidence) & (move != 0)
        bets = used.sum()
        if bets < 30:
            print(f'  confidence > {confidence}: only {bets} bets')
            continue
        hits = ((probabilities.argmax(axis=1) == 1) == (move > 0))[used].mean()
        margin = 1.96 * np.sqrt(hits * (1 - hits) / bets)
        print(f'  confidence > {confidence}: {bets} bets, {hits:.1%} of hits (+-{margin:.1%}), '
              f'{hits * PAYOUT - (1 - hits):+.3f} for each $1')


def main(active):
    x, move = load(f'data/{active}.csv')
    # In order of time: the model must not learn from what comes after the candles that measure it
    first, second = int(len(x) * 0.8), int(len(x) * 0.9)
    train_x, train_y = balanced(x[:first], move[:first])
    validation_x, validation_y = balanced(x[first:second], move[first:second])
    print(f'train: {len(train_x)}, validation: {len(validation_x)}, test: {len(x) - second}')

    path = f'models/{active}.keras'
    model = build_model(train_x.shape[1:])
    model.fit(train_x, train_y, batch_size=BATCH_SIZE, epochs=EPOCHS, verbose=2,
              validation_data=(validation_x, validation_y),
              callbacks=[ModelCheckpoint(path, monitor='val_accuracy', mode='max', save_best_only=True),
                         EarlyStopping(monitor='val_loss', patience=6)])

    best = tf.keras.models.load_model(path)
    print(f'{path}, with the last 10% of the candles:')
    report(best.predict(x[second:], batch_size=4096, verbose=0), move[second:])


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'EURUSD-OTC')
