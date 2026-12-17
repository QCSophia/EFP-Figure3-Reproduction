"""Figure 3(g) | QCD, d <= 3. Run from the complete project root."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression

# 1. Keep nonconstant graph columns up to degree three.
graphs = json.loads(Path('configs/graphs.json').read_text())
degree = np.array([g['d'] for g in graphs])
cols = np.flatnonzero((degree > 0) & (degree <= 3))

# 2. One jet per row. Predict the ratio directly, not two fitted quantities.
X = np.concatenate([np.load(p, mmap_mode='r')[:, cols]
                    for p in sorted(Path('features/qcd').glob('[0-9]*.npy'))])
ratios = []
for p in sorted(Path('data/qcd').glob('[0-9]*.npz')):
    with np.load(p) as jets:
        t1, t2 = jets['tau1'], jets['tau2']
        ratios.append(np.divide(t2, t1, out=np.full_like(t1, np.nan), where=t1 > 0))
y = np.concatenate(ratios)

# 3. Use exactly the original split. Index both arrays with the same rows.
with np.load('data/qcd/split.npz') as split:
    train, test = split['train'], split['test']
train = train[np.isfinite(y[train])]
test = test[np.isfinite(y[test])]
X_train, y_train = X[train], y[train]
X_test, y_test = X[test], y[test]

# 4. Fit on training rows only; use the learned weights on unseen jets.
model = LinearRegression(fit_intercept=True).fit(X_train, y_train)
pred = model.predict(X_test)
first = model.intercept_ + X_test[0] @ model.coef_

# 5. Evaluate paired predictions. The histogram uses ALL valid test rows.
lo, hi = np.quantile(pred, [0.05, 0.95])
keep = (pred >= lo) & (pred <= hi)
r_full = np.corrcoef(y_test, pred)[0, 1]
r_trim = np.corrcoef(y_test[keep], pred[keep])[0, 1]
edges = np.array(json.loads(Path('configs/bins.json').read_text())['g'])
counts = np.histogram(pred, bins=edges)[0]
density = counts / len(pred) / np.diff(edges)

print('train, test:', X_train.shape, X_test.shape)
print('b, x0, w0, x0*w0:', model.intercept_, X_test[0,0], model.coef_[0], X_test[0,0]*model.coef_[0])
print('truth, manual, predict, residual:', y_test[0], first, pred[0], pred[0]-y_test[0])
print('r_full, r_trim, n_trim:', r_full, r_trim, keep.sum())
print('highest bin, density:', density.argmax(), density.max())
