# Print Table 1 (clean and noisy test accuracy, mean +- std over seeds) from the json files written by train_batch.py.
import argparse, glob, json, os
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--runs', default='./runs')
a = p.parse_args()

acc = {}  # (act, method, K) -> list of (clean, noisy)
for f in sorted(glob.glob(os.path.join(a.runs, '*_K*.json'))):
    d = json.load(open(f))
    for r in d.get('results', []):
        acc.setdefault((r['act'], r['method'], r['K']), []).append((r['clean'], r['noisy']))

Ks = sorted({k for _, _, k in acc})
print('act      method ' + ''.join(f'| K={k} test       noisy        ' for k in Ks))
for act in ('relu', 'sigmoid', 'tanh'):
    for mth in ('base', 'jacf', 'lip', 'jacq'):
        cells = []
        for k in Ks:
            v = np.array(acc.get((act, mth, k), []), dtype=float) * 100
            cells.append(f'| {v[:, 0].mean():5.2f}+-{v[:, 0].std():4.2f} {v[:, 1].mean():5.2f}+-{v[:, 1].std():4.2f} ' if len(v)
                         else '| ' + '-' * 27 + ' ')
        if any(c.strip('| -') for c in cells):
            print(f'{act:8s} {mth:6s} ' + ''.join(cells))
