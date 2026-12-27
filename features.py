"""What the model sees. Training and trading use this same code, so they can not differ."""

import numpy as np

SEQ_LEN = 5  # how long of a preceding sequence to collect for the RNN
SCALE_WINDOW = 250  # each value is scaled to the range of its last candles
HISTORY = 600  # candles needed to compute the features of the last one


def add_indicators(df):
    df = df.copy()
    df['MA_20'] = df['close'].rolling(window=20).mean()
    df['MA_50'] = df['close'].rolling(window=50).mean()

    low = df['min'].rolling(window=14).min()
    high = df['max'].rolling(window=14).max()
    df['%K'] = 100 * (df['close'] - low) / (high - low)  # stochastic oscillator
    df['%D'] = df['%K'].rolling(window=3).mean()

    df['EMA_20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['close'].ewm(span=50, adjust=False).mean()

    period = 14
    change = df['close'].diff()
    gain = change.clip(lower=0).ewm(com=period - 1, min_periods=period).mean()
    loss = -change.clip(upper=0).ewm(com=period - 1, min_periods=period).mean()
    df['rsi'] = 100 - 100 / (1 + gain / loss)

    return df.drop(columns=['open', 'min', 'max'])


def make_sequences(df):
    """The model input of every candle that has enough history, and the start times of those candles."""
    df = add_indicators(df).replace([np.inf, -np.inf], np.nan).ffill()
    low = df.rolling(SCALE_WINDOW).min()
    high = df.rolling(SCALE_WINDOW).max()
    # a column that does not change, such as the volume of the OTC market, says nothing: 0
    scaled = ((df - low) / (high - low).replace(0, np.nan)).where(low.isna() | (high != low), 0).dropna()
    if len(scaled) < SEQ_LEN:
        raise ValueError('Not enough candles')
    windows = np.lib.stride_tricks.sliding_window_view(scaled.to_numpy('float32'), SEQ_LEN, axis=0)
    return windows.transpose(0, 2, 1), scaled.index[SEQ_LEN - 1:].to_numpy()
