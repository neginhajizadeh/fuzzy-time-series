"""Project 1: Fuzzy Time Series forecasting (FOFTS and HOFTS) of Austrian electricity load.

Same model as before, but written as ONE top-to-bottom script: every step of the
pipeline sits right after the step that feeds it.  ferrifuzz.fts is NOT used.

Run:  pip install "ferrifuzz[plot]" pandas
      python main.py
"""
import math
import os
from collections import Counter

import ferrifuzz as ff
import numpy as np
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
        variable = ff.Variable('load', low, high).automf([f'A{i + 1}' for i in range(n)])
        centers = [variable[name].center() for name in variable.get_terms()]

        # B) fuzzification (each value gets its highest membership set)
        values = np.clip(np.concatenate([fit, target]), low, high)  # out of U -> edge set
        degrees = np.array([variable[name](values) for name in variable.get_terms()])
        labels = degrees.argmax(axis=0).tolist()  # a tie goes to the lower set

        # C) setting FLR rules
        rules = {}
        for i in range(1, k + 1):
            for j in range(i, len(fit)):
                # selecting several previous states
                rules.setdefault(tuple(labels[j - i:j]), Counter())[labels[j]] += 1

        # D) forecasting
        predictions, used = [], []
        for i in range(len(fit), len(labels)):
            window = labels[i - k, i]
            for j in range(k, 0, -1):
                consequents = rules.get(tuple(window[-j:]))
                if consequents:
                    weights = {c: (cnt if method == 'weighted' else 1) for c, cnt in consequents.items()}
                    predictions.append(sum(centers[c] * w for c, w in weights.items()) / sum(weights.values()))
                    used.append(j)
                    break
                else:  # even order 1 was never seen
                    predictions.append(centers[window[-1]])
                    used.append(0)
        predictions, used = np.array(predictions), np.array(used)

        # E) metrics for this experiment
        r_power_2 = 1 - np.sum((target - predictions) ** 2) / np.sum((target - target.mean()) ** 2)
        rmse = ff.metrics.rmse(target, predictions)
        rows.append({'stage': stage,
                     'method': method,
                     'k': k,
                     'n': n,
                     'R2': r_power_2,
                     'RMSE': rmse,
                     'MAE': ff.metrics.mae(target, predictions),
                     'MAPE': ff.metrics.mape(target, predictions),
                     'fallbacks': int((used < k).sum()),
                     'last_resort': int((used == 0).sum())})

        # keep the full model only if it is the best test-set one so far (rules can be big)
        if stage == 'test' and method == 'weighted' and rmse < best['RMSE']:
            best = {'RMSE': rmse, 'k': k,
                    'n': n,
                    'variable': variable,
                    'rules': rules,
                    'predictions': predictions,
                    'used': used}

    results = pd.DataFrame(rows)
    grid = results[results.stage == 'test'].drop(columns='stage')
    grid.to_csv(f'results/grid_{resolution}.csv', index=False)

    # step 4: selecting the best model ---------------------------------------------------------
    k, n = best['k'], best['n']
    variable, rules, pred, used = best['variable'], best['rules'], best['predictions'], best['used']
    best_row = grid[(grid.method == 'weighted') & (grid.k == k) & (grid.n == n)].iloc[0]
    print(f'Best: k={k}, n={n}  ' + '  '.join(f'{m}={best_row[m]:.4f}' for m in ('R2', 'RMSE', 'MAE', 'MAPE')))
    print(f'Fallback used {int(best_row.fallbacks)} of {len(test)} times')

    everything = np.concatenate([train, test])
    for name, lag in (('previous value', 1), (f'value {time_period} steps ago', time_period)):
        base = everything[len(train) - lag:-lag]
        r2 = 1 - np.sum((test - base) ** 2) / np.sum((test - test.mean()) ** 2)
        print(f'Baseline ({name}): R2={r2:.3f}  RMSE={ff.metrics.rmse(test, base):.3f}  '
              f'MAE={ff.metrics.mae(test, base):.3f}  MAPE={ff.metrics.mape(test, base):.3f}')