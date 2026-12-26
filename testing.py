"""Trade with the trained model: one bet at a time, always for the same amount."""

import argparse
import datetime
import os
import sys
import time

import tensorflow as tf
from iqoptionapi.exceptions import IQOptionError, OrderStatusUnknownError

from features import HISTORY, make_sequences
from iq import CANDLE_SECONDS, get_market_data, login

# IQ Option takes about a second to give the final price of a candle that has just closed
SETTLE_SECONDS = 1.2


def wait_next_candle(iq):
    """Sleep until a candle closes, with the clock of the server. Returns the start of that candle."""
    now = iq.get_server_timestamp()
    close = (now // CANDLE_SECONDS + 1) * CANDLE_SECONDS
    time.sleep(close - now + SETTLE_SECONDS)
    return int(close - CANDLE_SECONDS)


def predict(iq, model, active, candle):
    """'call' or 'put' for the next candle, and the confidence. None if the last candle is missing."""
    x, times = make_sequences(get_market_data(iq, active, HISTORY))
    if times[-1] != candle:
        return None, 0.0
    put, call = model(x[-1:], training=False).numpy()[0]
    return ('call', call) if call > put else ('put', put)


def bet(iq, active, amount, side):
    """Bet for one minute and wait for the result. Returns the profit, or None if there was no bet."""
    try:
        opened, order = iq.buy(amount, active, side, 1)
    except OrderStatusUnknownError as error:
        # It may be open. It is never repeated, and it counts as lost for the limit
        print(f'Not confirmed, counted as lost: {error}')
        return -amount
    if not opened:
        print(f'Rejected: {order}')
        return None
    try:
        return iq.check_win_v3(order, 1)
    except IQOptionError as error:
        print(f'Order {order} is open but its result is unknown, counted as lost: {error}')
        return -amount


def trade(iq, model, active, amount, max_loss):
    day, profit, won, lost = None, 0.0, 0, 0
    while True:
        candle = wait_next_candle(iq)
        today = datetime.datetime.fromtimestamp(candle, datetime.timezone.utc).date()
        if today != day:
            day, profit = today, 0.0
        if profit - amount < -max_loss:
            print(f'Daily loss limit reached: {profit:+.2f}')
            return
        try:
            side, confidence = predict(iq, model, active, candle)
            if side is None:
                print('The last candle did not arrive, no bet')
                continue
            result = bet(iq, active, amount, side)
        except IQOptionError as error:
            print(f'No bet: {type(error).__name__}: {error}')
            continue
        if result is None:
            continue
        profit += result
        won += result > 0
        lost += result < 0
        print(f'{datetime.datetime.now():%H:%M:%S} {side.upper()} {confidence:.0%} -> {result:+.2f} | '
              f'today {profit:+.2f} | won {won}, lost {lost}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('active', nargs='?', default='EURUSD-OTC')
    parser.add_argument('amount', nargs='?', type=float, default=1, help='money of every bet')
    parser.add_argument('--max-loss', type=float, default=10, help='stop when the day would lose more than this')
    args = parser.parse_args()

    path = f'models/{args.active}.keras'
    if not os.path.exists(path):
        sys.exit(f'There is no model for {args.active}. Train it first, see the README')
    trained = tf.keras.models.load_model(path)
    session = login()
    print(f'{args.active}, ${args.amount:g} per bet, balance {session.get_balance_mode()} {session.get_balance()}')
    try:
        trade(session, trained, args.active, args.amount, args.max_loss)
    except KeyboardInterrupt:
        print('Stopped')
    finally:
        session.close()
