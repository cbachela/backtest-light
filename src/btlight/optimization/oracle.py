"""Hindsight oracle: the thesis allocation problem solved with realized returns.

Same objective and constraints as PortfolioLayer.loss: long-only, fully invested,
capped weights; gamma times diagonal variance risk; cost/2 times L1 turnover.
Realized returns replace the forecast mean, so a model's regret on a date is its
decision loss minus the oracle's.
"""

import cvxpy as cp
import numpy as np
import scipy.sparse as sp


def oracle_weights(returns, risk, ids, risk_aversion=5.0, cost=0.0, cap=0.1, horizon="full"):
    """Oracle weights and one-way turnover per date.

    returns, risk, ids: one array per date with realized returns, per-asset volatility
    (risk term = sum((risk * w)**2)) and asset IDs of that date's universe.
    "greedy" solves one date at a time from its own previous holdings; "full" plans
    all dates jointly, so it can trade ahead to save later costs.
    Starts from cash; assets that leave the universe are sold, as in the backtest.
    """
    if horizon not in {"full", "greedy"}:
        raise ValueError("horizon must be full or greedy")
    # keep[t] maps yesterday's weights onto today's assets; gone[t] sums sold exits.
    keep, gone = [None], [None]
    for t in range(1, len(ids)):
        position = {a: i for i, a in enumerate(ids[t - 1])}
        pairs = [(j, position[a]) for j, a in enumerate(ids[t]) if a in position]
        rows, cols = zip(*pairs) if pairs else ((), ())
        keep.append(sp.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                  shape=(len(ids[t]), len(ids[t - 1]))))
        gone.append((~np.isin(ids[t - 1], ids[t])).astype(float))

    def date_problem(t, w, previous):
        # previous: yesterday's weights (variable or array), None on the first date.
        aligned = 0 if previous is None else keep[t] @ previous
        exited = 0 if previous is None else gone[t] @ previous
        trade = cp.norm1(w - aligned) + exited
        objective = (-returns[t] @ w
                     + risk_aversion * cp.sum_squares(cp.multiply(risk[t], w))
                     + cost / 2 * trade)
        return objective, [w >= 0, cp.sum(w) == 1, w <= cap]

    def solve(objective, constraints):
        problem = cp.Problem(cp.Minimize(objective), constraints)
        problem.solve(solver=cp.CLARABEL)
        if problem.status != cp.OPTIMAL:
            raise RuntimeError(f"oracle solve failed: {problem.status}")

    if horizon == "full":
        w = [cp.Variable(len(r)) for r in returns]
        objective, constraints = 0, []
        for t in range(len(returns)):
            term, cons = date_problem(t, w[t], w[t - 1] if t else None)
            objective, constraints = objective + term, constraints + cons
        solve(objective, constraints)
        weights = [v.value for v in w]
    else:
        weights = []
        for t in range(len(returns)):
            v = cp.Variable(len(returns[t]))
            solve(*date_problem(t, v, weights[-1] if t else None))
            weights.append(v.value)

    turnover = [np.abs(weights[0]).sum() / 2]  # first date buys from cash
    for t in range(1, len(weights)):
        trade = np.abs(weights[t] - keep[t] @ weights[t - 1]).sum() + gone[t] @ weights[t - 1]
        turnover.append(trade / 2)
    return weights, turnover
