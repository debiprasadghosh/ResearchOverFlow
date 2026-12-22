"""Reproduce Tables 3.1, 11.1 and 23.1 of The Waveletlet Brain.
Run with Python 3 and mpmath (python -m pip install mpmath).
All inputs are synthetic. No external files or network requests are needed.
"""
from itertools import combinations, product
import mpmath as mp


def ambiguous(n, edges):
    """An unsigned square incidence matrix is singular iff a component is bipartite."""
    neighbours = [[] for _ in range(n)]
    for a, b in edges:
        neighbours[a].append(b)
        neighbours[b].append(a)
    colour = [0] * n
    for root in range(n):
        if colour[root]:
            continue
        colour[root] = 1
        stack = [root]
        odd_cycle = False
        while stack:
            a = stack.pop()
            for b in neighbours[a]:
                if not colour[b]:
                    colour[b] = -colour[a]
                    stack.append(b)
                elif colour[b] == colour[a]:
                    odd_cycle = True
        if not odd_cycle:
            return True
    return False


def dictionaries():
    print("Table 3.1 | slots, dictionaries, singular, percent")
    for n, expected in enumerate([3, 90, 2475, 70665], 4):
        total = count = 0
        for edges in combinations(combinations(range(n), 2), n):
            total += 1
            count += ambiguous(n, edges)
        assert count == expected
        print(n, total, count, f"{100 * count / total:.2f}")


def sigma(gap, delta):
    times = [0, delta, 2 * delta, gap, gap + delta]
    gram = mp.matrix([[mp.exp(-mp.mpf(x-y)**2 / 4) for x in times] for y in times])
    return mp.sqrt(mp.eigsy(gram, eigvals_only=True)[0])


def clusters():
    print("Table 11.1 | centre gap, minimum singular value, local exponent, scaled minimum")
    with mp.workdps(60):
        d = mp.mpf(1) / 2048
        for gap in map(mp.mpf, ["2", "0.5", "0.125"]):
            value = sigma(gap, d)
            exponent = mp.log(sigma(gap, 2*d) / value, 2)
            print(gap, *(mp.nstr(x, 10) for x in (value, exponent, value / d**2)))


def late_queries():
    print("Table 23.1 | group sizes, hits, percent")
    for sizes, expected in [((1, 1), 1280), ((3, 5), 1456), ((1,)*4, 1536),
                            ((3, 3, 1, 1), 1664), ((1,)*8, 2048)]:
        hits = 0
        for history in product((0, 1), repeat=8):
            answer = [0] * 8  # fixed guess for keys outside the named subset
            start = 0
            for size in sizes:
                stop = start + size
                majority = int(2 * sum(history[start:stop]) > size)
                answer[start:stop] = [majority] * size
                start = stop
            hits += sum(a == b for a, b in zip(history, answer))
        assert hits == expected
        print(sizes, hits, f"{100 * hits / 2048:.2f}")


if __name__ == "__main__":
    dictionaries()
    clusters()
    late_queries()
