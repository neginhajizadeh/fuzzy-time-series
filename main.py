"""Project 1: Fuzzy Time Series forecasting (FOFTS and HOFTS) of Austrian electricity load.

Same model as before, but written as ONE top-to-bottom script: every step of the
pipeline sits right after the step that feeds it.  ferrifuzz.fts is NOT used.

Run:  pip install "ferrifuzz[plot]" pandas
      python main.py
"""
import math
import os
import ferrifuzz as ff
import pandas as pd

orders = [1, 2, 3, 4, 5, 10,
          15]  # considering 10 and 15 to examine the longer history impact on prediction accuracy
partitions = [5, 7, 10, 15, 20, 30]  # number of fuzzy sets
os.makedirs('results', exist_ok=True)

for resolution, time_period in (('hourly', 24), ('daily', 7)):
    print(f'\n------* {resolution} *------')

    # step 1: loading the data ------------------------------------------------------------------
    train_df = pd.read_csv(f'dataset/austria_load_{resolution}_train.csv', parse_dates=['datetime'])
    # parse_dates: converting the 'datetime' column to an actual date
    test_df = pd.read_csv(f'dataset/austria_load_{resolution}_test.csv', parse_dates=['datetime'])
    # extraction of the power consumption column
    train, test = train_df.load_mw.to_numpy(), test_df.load_mw.to_numpy()

    # step 2: creating various combinations of the model and testing them (list experiments) ----
    cut = int((train_df.datetime < "2018-01-01").sum())
    jobs = []

    for method in ('weighted', 'chen'):
        """
        weighted method: the frequency of occurrence of consequents influences the calculation of the prediction.
        chen method: each distinct consequent is assigned an equal weight.
        
        example: A1->A2, A1->A3, A1->A2, A1->A2
        weighted method: P = [ 3(A2) + 1(A3) ] / 4
        chen method: P = [ A2 + A3 ] / 2
        """
        for k in orders:
            for n in partitions:
                jobs.append(('test', method, k, n, train, test))

    for k in orders:
        for n in partitions:
            jobs.append(('validation', 'weighted', k, n, train[:cut], test[cut:]))

    # step 3: the whole FTS pipeline (one per experiment) ---------------------------------------
    #         fuzzy sets -> fuzzify -> rules -> forecast -> metrics
    rows = []
    best = {'RMSE': float('inf')}

    for stage, method, k, n, fit, target in jobs:
        # A) universe of discourse and n triangular sets
        low = math.floor(fit.min() / 100) * 100
        high = math.ceil(fit.max() / 100) * 100
        variable = ff.Variable("load", low, high).automf([f"A{i + 1}" for i in range(n)])
        centers = [variable[name].center() for name in variable.get_terms()]