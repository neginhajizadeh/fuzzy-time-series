"""Project 1: Fuzzy Time Series forecasting (FOFTS and HOFTS) of Austrian electricity load.

Same model as before, but written as ONE top-to-bottom script: every step of the
pipeline sits right after the step that feeds it.  ferrifuzz.fts is NOT used.

Run:  pip install "ferrifuzz[plot]" pandas
      python main.py
"""

import os
import pandas as pd

orders = [1, 2, 3, 4, 5, 10,
          15]  # considering 10 and 15 to examine the longer history impact on prediction accuracy
partitions = [5, 7, 10, 15, 20, 30]  # number of fuzzy sets
os.makedirs('results', exist_ok=True)

for resolution, time_period in (('hourly', 24), ('daily', 7)):
    print(f'\n-----* {resolution} *-----')

    # step 1: loading the data -----------------------------------------
    train_df = pd.read_csv(f'dataset/austria_load_{resolution}_train.csv', parse_dates=['datetime'])
    # parse_dates: converting the 'datetime' column to an actual date
    test_df = pd.read_csv(f'dataset/austria_load_{resolution}_test.csv', parse_dates=['datetime'])
    # extraction of the power consumption column
    train, test = train_df.load_mw.to_numpy(), test_df.load_mw.to_numpy()
