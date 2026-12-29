"""Numerical checks for A Factor Graph of Conjectures, Paper IX.
Run with Python 3 and NumPy: python IX_Conjecture_Graph_Checks.py
Only synthetic examples are used. The order of columns is A, T, C, P.
"""
from itertools import combinations, product
import numpy as np


def incidence(n, edges):
    """One row per observed pair. Each endpoint contributes a positive one."""
    rows = np.zeros((len(edges), n))
    for i, (a, b) in enumerate(edges):
        rows[i, [a, b]] = 1
    return rows


def bipartite_components(n, edges):
    """Count components accepting two colours, including isolated vertices."""
    adj = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    colours = {}
    count = 0
    for root in range(n):
        if root in colours:
            continue
        colours[root] = 1
        stack = [root]
        valid = True
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in colours:
                    colours[v] = -colours[u]
                    stack.append(v)
                elif colours[v] == colours[u]:
                    valid = False
        count += int(valid)
    return count


def check_graphs():
    tested = 0
    for n in range(2, 6):
        pairs = list(combinations(range(n), 2))
        for bits in product([0, 1], repeat=len(pairs)):
            edges = [e for e, keep in zip(pairs, bits) if keep]
            x = incidence(n, edges)
            nullity = n - np.linalg.matrix_rank(x.T @ x)
            if nullity != bipartite_components(n, edges):
                raise AssertionError((n, edges))
            tested += 1
    print('Verified graphs:', tested)


def station_example():
    tasks = ['AT', 'TC', 'CP', 'PA', 'AC', 'TP']
    x = incidence(4, [tuple('ATCP'.index(c) for c in pair) for pair in tasks])
    for n, rank in [(4, 3), (5, 4), (6, 4)]:
        gram = x[:n].T @ x[:n]
        np.testing.assert_equal(np.linalg.matrix_rank(gram), rank)
        print(tasks[:n], 'rank', rank, 'eigenvalues', np.linalg.eigvalsh(gram)[::-1])
    for learner in [[.80, .50, .60, .40], [.64, .625, .48, .50]]:
        scores = np.exp(x @ np.log(learner))
        np.testing.assert_allclose(scores[:4], [.40, .30, .24, .32])
        a, b, c, d, e, held_out = scores
        A = np.sqrt(a * e / b)
        C = e / A
        np.testing.assert_allclose([A, a / A, C, c / C], learner)
        np.testing.assert_allclose([a*c/e, b*d/e], [held_out, held_out])
        print('Predicted scores:', dict(zip(tasks, scores)))


if __name__ == '__main__':
    station_example()
    check_graphs()
