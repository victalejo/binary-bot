# V2 TO BE SCHEDULED

[![author](https://img.shields.io/badge/author-ItamarRocha-black.svg)](https://github.com/ItamarRocha) 
[![author](https://img.shields.io/badge/author-joallace-blue.svg)](https://github.com/joallace) 
[![author](https://img.shields.io/badge/author-jpvt-red.svg)](https://github.com/jpvt) 
[![](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/release/python-365/)

# binary-bot

![result](imgs/mac_forex.jpg)

Project of AI class at UFPB
This Project is under development. Any doubts or suggestion can be done in the Issues tab or by email.

## Contents
- [Motivation](#Motivation)
- [Setup](#Setup)
- [Data](#Data)
- [Getting_started](#Getting_started)

## Motivation

The purpose of this Artificial Intelligence project is to predict the result of the chosen binary option in the future

## Setup
Just open the directory cloned path in terminal and run
```shell
$ pip install -r requirements.txt
```

Your username and password go in environment variables. Never write them in the code:
```shell
$ export IQ_USERNAME='you@example.com'
$ read -rs IQ_PASSWORD && export IQ_PASSWORD
```

## Data

The data was gathered from the site IQ option API with the functions already mentioned in the code (iq.py).
IQ Option gives about two months of 1 minute candles.

`EURUSD` is the real market, closed on weekends, and `EURUSD-OTC` is the one that IQ Option generates. They are
different assets: train and trade with the same one.

## Getting_started

Any alterations or improvements done in the code can be comunicated by email or in the issues tab.

### How to Run
```shell
$ python iq.py EURUSD-OTC          # download the candles to data/
$ python training.py EURUSD-OTC    # train, and measure with candles that the model never saw
$ python testing.py EURUSD-OTC 1   # trade, $1 per bet
```

`training.py` only needs `features.py` and the file in `data/`, so it can run in another machine with a GPU. Copy
`models/EURUSD-OTC.keras` back when it finishes. With a payout of 86% the model needs more than 53.8% of hits just to
not lose money: do not trade if it does not reach that.

`testing.py` uses the PRACTICE balance, makes one bet at a time, always for the same amount, and stops when the day would
lose more than `--max-loss` (10 by default).

![results](imgs/result_binary.png)
## License

[![License](http://img.shields.io/:license-mit-blue.svg?style=flat-square)](http://badges.mit-license.org)

- **[MIT license](http://opensource.org/licenses/mit-license.php)**
