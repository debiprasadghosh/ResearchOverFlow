"""Share, Test, Differentiate. Python 3.10+. Run directly for all checks.
A mask uses bit i for context i. An operation is (mask, cost, ticks).
Query mask means yes. Action mask means acceptable. Indices are zero based.
"""
from functools import cache
from itertools import product
from fractions import Fraction

def solve(weights, actions, queries, deadline):
    """Return (optimal expected cost or None, reachable policy DAG).
    Root key = ((1<<len(weights))-1, deadline). A node is ('act', index)
    or ('ask', index, yes_key, no_key). None denotes infeasibility.
    """
    weights, actions, queries = tuple(weights), tuple(actions), tuple(queries)
    n = len(weights)
    full = (1 << n) - 1
    if not n or any(type(w) != int or w <= 0 for w in weights):
        raise ValueError("Supply positive integer weights")
    if type(deadline) != int or deadline < 0:
        raise ValueError("Invalid deadline")
    for mask, cost, ticks in actions + queries:
        if any(type(v) != int for v in (mask, cost, ticks)) or not (
            0 <= mask <= full and cost >= 0 and ticks >= 0):
            raise ValueError("Invalid operation")
    if any(t == 0 for _, _, t in queries):
        raise ValueError("Each query takes at least one tick")
    decisions = {}

    @cache
    def mass(s):
        return sum(w for i, w in enumerate(weights) if s & (1 << i))

    @cache
    def visit(s, b):
        m = mass(s)
        best, move = None, None
        for j, (cover, cost, t) in enumerate(actions):
            if t <= b and (s & cover) == s:
                if best is None or m*cost < best:
                    best, move = m*cost, ("act", j)
        for j, (yes, cost, t) in enumerate(queries):
            if best == 0:
                break
            u, v = s & yes, s & ~yes
            if t > b or not u or not v or (best is not None and m*cost >= best):
                continue
            left, right = (u, b-t), (v, b-t)
            x = visit(*left)
            if x is None:
                continue
            y = visit(*right)
            if y is None:
                continue
            value = m*cost + x + y
            if best is None or value < best:
                best, move = value, ("ask", j, left, right)
        if move is not None:
            decisions[s, b] = move
        return best

    root = (full, deadline)
    z = visit(*root)
    policy = {}
    if z is not None:
        todo = [root]
        while todo:
            key = todo.pop()
            if key not in policy:
                policy[key] = decisions[key]
                todo.extend(policy[key][2:])
    visit.cache_clear()
    mass.cache_clear()
    return (None if z is None else Fraction(z, sum(weights))), policy

def execute(policy, n, deadline, answer):
    """At runtime answer(j) obtains a Boolean from test j. Return action index."""
    key = ((1 << n)-1, deadline)
    while True:
        node = policy[key]
        if node[0] == "act":
            return node[1]
        reply = answer(node[1])
        if type(reply) is not bool:
            raise ValueError("Expected a Boolean reply")
        key = node[2] if reply else node[3]

def verify(weights, actions, queries, deadline, policy):
    total = 0
    for i, w in enumerate(weights):
        calls = []
        def answer(j):
            calls.append(j)
            return bool(queries[j][0] & (1 << i))
        a = execute(policy, len(weights), deadline, answer)
        cover, fee, ticks = actions[a]
        assert cover & (1 << i)
        assert ticks + sum(queries[j][2] for j in calls) <= deadline
        total += w*(fee + sum(queries[j][1] for j in calls))
    return Fraction(total, sum(weights))

def brute(weights, actions, queries, deadline):
    """Independent small-instance oracle. Generate all unrepeated-query trees,
    even uninformative tests. Yield lists of per-case charges at leaves."""
    def trees(cases, remaining, time):
        if not cases:
            yield []
            return
        for cover, c, t in actions:
            if t <= time and all((cover >> i) & 1 for i in cases):
                yield [(i, c) for i in cases]
        for j in remaining:
            mask, c, t = queries[j]
            if t > time:
                continue
            a = [i for i in cases if (mask >> i) & 1]
            b = [i for i in cases if i not in a]
            for x in trees(a, remaining-{j}, time-t):
                for y in trees(b, remaining-{j}, time-t):
                    yield [(i, z+c) for i, z in x+y]
    vals = (sum(weights[i]*c for i,c in tree)
            for tree in trees(list(range(len(weights))), set(range(len(queries))), deadline))
    v = min(vals, default=None)
    return None if v is None else Fraction(v, sum(weights))

def checks():
    examples = [
        ("station", [1]*3, [(3,0,0),(5,0,0),(6,0,0)], [(3,1,1)], 1, 1),
        ("shortcut", [1]*4, [(3,0,0),(12,0,0),(15,5,0)],
         [(5,1,1),(3,2,1)], 1, 2),
        ("selective", [6,2,1,1], [(3,0,0),(4,0,0),(8,0,0)],
         [(3,1,1),(4,1,1)], 2, Fraction(6,5)),
        ("parity", [1]*4, [(9,0,0),(6,0,0)], [(3,1,1),(5,1,1)], 2, 2),
        ("too late", [1]*4, [(9,0,0),(6,0,0)], [(3,1,1),(5,1,1)], 1, None)]
    for name, w, a, q, d, expected in examples:
        x, policy = solve(w,a,q,d)
        assert x == expected == brute(w,a,q,d)
        if x is not None:
            assert verify(w,a,q,d,policy) == x
        print(name, x, policy)
    count = feasible = improved = rescued = 0
    for regions in product(range(1,8), repeat=3):
        for subset, d, mode in product(range(8),range(3),range(2)):
            w = (1,1,1) if mode == 0 else (4,2,1)
            a = [(r,i*mode,i//2*mode) for i,r in enumerate(regions)]
            q = [(1<<i,1+i*mode,1) for i in range(3) if subset & (1<<i)]
            x, policy = solve(w,a,q,d)
            assert x == brute(w,a,q,d)
            count += 1
            if x is not None:
                assert verify(w,a,q,d,policy) == x
                feasible += 1
                no_test = min((c for r,c,t in a if r == 7 and t <= d),default=None)
                improved += int(no_test is None or x < no_test)
                rescued += int(no_test is None)
            else:
                assert not policy
    print("instances",count,"feasible",feasible,"newly feasible",rescued,"cheaper",improved-rescued)

if __name__ == "__main__":
    checks()
