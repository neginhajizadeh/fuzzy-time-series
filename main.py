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
from matplotlib import pyplot as plt

orders = [1, 2, 3, 4, 5, 10,
          15]  # considering 10 and 15 to examine the longer history impact on prediction accuracy
partitions = [5, 7, 10, 15, 20, 30]  # number of fuzzy sets
os.makedirs('results', exist_ok=True)

for resolution, time_period in (('hourly', 24), ('daily', 7)):
    print(f'\n------* {resolution} *------')

    # step 1: loading the data -----------------------------------------------------------------------------------------
    train_df = pd.read_csv(f'dataset/austria_load_{resolution}_train.csv', parse_dates=['datetime'])
    # parse_dates: converting the 'datetime' column to an actual date
    test_df = pd.read_csv(f'dataset/austria_load_{resolution}_test.csv', parse_dates=['datetime'])
    # extraction of the power consumption column
    train, test = train_df.load_mw.to_numpy(), test_df.load_mw.to_numpy()

    # step 2: creating various combinations of the model and testing them (list experiments) ---------------------------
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
            jobs.append(('validation', 'weighted', k, n, train[:cut], train[cut:]))

    # step 3: the whole FTS pipeline (one per experiment) --------------------------------------------------------------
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
            window = labels[i - k:i]
            for j in range(k, 0, -1):
                consequents = rules.get(tuple(window[-j:]))
                if consequents:
                    weights = {c: (cnt if method == 'weighted' else 1) for c, cnt in consequents.items()}
                    predictions.append(sum(centers[c] * w for c, w in weights.items()) / sum(weights.values()))
                    used.append(j)
                    break
            else:
                # only if no rule was found at any order
                predictions.append(centers[window[-1]])
                used.append(0)

        predictions, used = np.array(predictions), np.array(used)
        assert len(predictions) == len(target)

        # E) metrics for this experiment
        r_power_2 = 1 - np.sum((target - predictions) ** 2) / np.sum((target - target.mean()) ** 2)
        rmse = ff.metrics.rmse(target, predictions)
        rows.append({'stage': stage,
                     'method': method,
                     'k': k,
                     'n': n,
                     'R^2': r_power_2,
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

    # step 4: selecting the best model ---------------------------------------------------------------------------------
    k, n = best['k'], best['n']
    variable, rules, pred, used = best['variable'], best['rules'], best['predictions'], best['used']
    best_row = grid[(grid.method == 'weighted') & (grid.k == k) & (grid.n == n)].iloc[0]
    print(f'best: k={k}, n={n}  ' + '  '.join(f'{m}={best_row[m]:.4f}' for m in ('R^2', 'RMSE', 'MAE', 'MAPE')))
    print(f'fallback used {int(best_row.fallbacks)} of {len(test)} times')

    everything = np.concatenate([train, test])
    for name, lag in (('previous value', 1), (f'value {time_period} steps ago', time_period)):
        base = everything[len(train) - lag:-lag]
        r_power_2 = 1 - np.sum((test - base) ** 2) / np.sum((test - test.mean()) ** 2)
        print(f'baseline ({name}): R^2={r_power_2:.3f}  RMSE={ff.metrics.rmse(test, base):.3f}  '
              f'MAE={ff.metrics.mae(test, base):.3f}  MAPE={ff.metrics.mape(test, base):.3f}')

    # step 5:
    val = results[results.stage == 'validation'].sort_values('RMSE').iloc[0]
    vk, vn = int(val.k), int(val.n)
    chosen = grid[(grid.method == 'weighted') & (grid.k == vk) & (grid.n == vn)].iloc[0]
    print(f'chosen on 2018 validation: k={vk}, n={vn} -> test '
          + '  '.join(f'{m}={chosen[m]:.3f}' for m in ('R^2', 'RMSE', 'MAE', 'MAPE')))

    # step 6:
    full = [(a, c) for a, c in rules.items() if len(a) == k]
    full.sort(key=lambda item: -sum(item[1].values()))  # most frequent first
    with open(f'results/rules_{resolution}.txt', 'w') as f:
        for antecedent, consequents in full:
            total = sum(consequents.values())
            conditions = [(f'P_t_minus_{k - i}', f'A{a + 1}') for i, a in enumerate(antecedent)]
            for c, count in consequents.most_common():
                rule = ff.Rule(conditions, ('P_t', f'A{c + 1}'), weight=round(count / total, 3))
                f.write(f'{rule}    # seen {count} of {total}\n')

    pd.DataFrame({'datetime': test_df.datetime,
                  'actual': test,
                  'predicted': pred,
                  'order_used': used}).to_csv(f'results/predictions_{resolution}.csv', index=False)

    # step 7:
    # A) membership functions of the best model
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ff.plot.plot_variable(variable, ax=ax, n=2000, legend=len(variable) <= 10)
    ax.set_xlabel('load (MW)')
    if len(variable) > 10:  # too many sets for a legend
        for i, name in enumerate(variable.get_terms()):
            if i % 3 == 0:
                ax.text(variable[name].center(), 1.02, name, ha='center', fontsize=8)
        ax.set_ylim(0, 1.12)
    fig.tight_layout()
    fig.savefig(f'results/mf_{resolution}.png', dpi=150)
    plt.close(fig)

    # B) actual vs predicted
    plots = [(slice(None), f'{resolution}: test set (k={k}, n={n})', f'results/forecast_{resolution}.png')]
    if resolution == 'hourly':
        plots.append((slice(24 * 13, 24 * 27), 'hourly: 14-27 January 2019',
                      'results/forecast_hourly_zoom.png'))
    for window, title, path in plots:
        fig, ax = plt.subplots(figsize=(10, 3.8))
        ax.plot(test_df.datetime[window], test[window], label='actual', lw=1)
        ax.plot(test_df.datetime[window], pred[window], label='predicted', lw=1)
        ax.set_title(title)
        ax.set_ylabel('MW')
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    # C) error over the (k, n) grid
    table = grid[grid.method == 'weighted'].pivot(index='k', columns='n', values='RMSE')
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    image = a.imshow(table, cmap='viridis_r', aspect='auto')
    a.set_xticks(range(len(table.columns)), table.columns)
    a.set_yticks(range(len(table.index)), table.index)
    a.set_xlabel('partitions n')
    a.set_ylabel('order k')
    a.set_title(f'{resolution}: test RMSE (MW)')
    for row in range(table.shape[0]):
        for col in range(table.shape[1]):
            a.text(col, row, f'{table.iat[row, col]:.0f}', ha='center', va='center',
                   fontsize=8, bbox=dict(fc='white', alpha=.7, lw=0))
    fig.colorbar(image, ax=a)
    for k_ in table.index:
        b.plot(table.columns, table.loc[k_], marker='o', ms=3, label=f'k={k_}')
    b.set_xlabel('partitions n')
    b.set_ylabel('RMSE (MW)')
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'results/params_{resolution}.png', dpi=150)
    plt.close(fig)
