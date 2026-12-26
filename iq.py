"""Access to IQ Option: the session, the candles and the orders."""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from iqoptionapi.stable_api import IQ_Option

CANDLE_SECONDS = 60
PAIRS = ['EURUSD', 'GBPUSD', 'EURJPY', 'AUDUSD']


def login():
    """Open the only session of the program. The library reconnects it by itself."""
    try:
        iq = IQ_Option(os.environ['IQ_USERNAME'], os.environ['IQ_PASSWORD'])
    except KeyError as error:
        sys.exit(f'Set the environment variable {error}')
    connected, reason = iq.connect()
    if not connected:
        sys.exit(f'Could not connect: {reason}')
    iq.update_ACTIVES_OPCODE()  # without it some names are the OTC version
    iq.change_balance('PRACTICE')  # or REAL
    return iq


def companions(active):
    """The other pairs, from the same market (real or OTC) as the active."""
    suffix = '-OTC' if active.endswith('-OTC') else ''
    return [pair + suffix for pair in PAIRS if pair + suffix != active]


def get_candles(iq, active, count, end):
    """The last `count` candles that were already closed at `end`, indexed by their start time."""
    candles = {}
    while len(candles) < count:
        page = iq.get_candles(active, CANDLE_SECONDS, min(1000, count - len(candles) + 1), end)
        page = [candle for candle in page if candle['to'] <= end]
        if not page:
            break  # there is no older history
        candles.update((candle['from'], candle) for candle in page)
        end = min(candle['from'] for candle in page)
    return pd.DataFrame.from_dict(candles, orient='index').sort_index().tail(count)


def get_market_data(iq, active, count):
    """Candles of the active, joined by time with the close and volume of the other pairs."""
    end = iq.get_server_timestamp() // CANDLE_SECONDS * CANDLE_SECONDS
    others = companions(active)
    with ThreadPoolExecutor(1 + len(others)) as executor:
        frames = list(executor.map(lambda name: get_candles(iq, name, count, end), [active, *others]))
    data = frames[0][['open', 'close', 'min', 'max', 'volume']]
    for name, frame in zip(others, frames[1:], strict=True):
        data = data.join(frame[['close', 'volume']].add_suffix(f'_{name}'), how='inner')
    return data.astype(float)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download the candles used for training')
    parser.add_argument('active', nargs='?', default='EURUSD-OTC')
    parser.add_argument('count', nargs='?', type=int, default=86400, help='1 minute candles, 86400 are 60 days')
    args = parser.parse_args()
    session = login()
    try:
        market_data = get_market_data(session, args.active, args.count)
    finally:
        session.close()
    os.makedirs('data', exist_ok=True)
    market_data.to_csv(f'data/{args.active}.csv', index_label='from')
    print(f'data/{args.active}.csv: {len(market_data)} candles')
