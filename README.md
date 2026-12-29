# Connect 4

**Play it here: [corentindetilly.fr/connect4](https://www.corentindetilly.fr/connect4/)**

A Connect 4 game against an AI, which grew out of my agent for Kaggle's [ConnectX](https://www.kaggle.com/competitions/connectx/overview) competition.

## About this repository

The game has had two versions:

- **The original, in this repository**: a Python app built with Streamlit. The AI looks a limited number of moves ahead and estimates the positions it reaches. It is no longer the version online.
- **The current one, on [my site](https://www.corentindetilly.fr/connect4/)**: a rewrite around a perfect solver, in Rust compiled to WebAssembly, that runs in the browser. Its code is not in this repository; the page explains how it works.

## How the original works

- **Bitboards**: each player's pieces are stored in one integer, so checking for four in a row takes a few bit shifts.
- **Minimax with alpha-beta pruning**: the search deepens one move at a time until its time budget is spent, trying the centre columns first and remembering the positions it has met in a transposition table.
- **Heuristic evaluation**: positions at the end of the search are scored by counting the open lines of two and three pieces, with a bonus for the centre column.
- **Two engines**: the search is written in Rust (`rust_engine/`, called from Python through PyO3), with a Python version in `App.py` used when the Rust module is not installed.

## Run it locally

With Python 3.10 or later, on Linux x86-64:

```bash
pip install -r requirements.txt
streamlit run App.py
```

`requirements.txt` installs the Rust engine from the wheel in `wheels/`, built for Linux x86-64 only. On another system, install Streamlit alone (`pip install streamlit`) to play against the Python engine, or build the Rust one with `pip install ./rust_engine` (needs a Rust toolchain).
