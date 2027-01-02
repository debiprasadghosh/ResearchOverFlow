"""JEBRA039. Python 3.10+, assertions enabled. Standard library only."""
from collections import Counter
from itertools import product
from math import comb
from fractions import Fraction as F

def fixed(rule):
    return frozenset(i for i,output in enumerate(rule) if output==i)

def main():
    for n in range(2,7):
        counts=Counter(len(fixed(t)) for t in product(range(n),repeat=n))
        assert all(counts[k]==comb(n,k)*(n-1)**(n-k) for k in range(n+1))
        print(n,sorted(counts.items()))
    labels=range(4)
    rules=list(product(labels,repeat=4))
    observed=Counter()
    for t in rules:
        for baseline in labels:
            accurate=[r for r in labels if t[r]==r]
            case='preserves' if baseline in accurate else 'changes' if accurate else 'impossible'
            observed[case]+=1
    assert observed=={'preserves':256,'changes':444,'impossible':324}
    print('Paired with silent baseline:',observed)
    pairs=Counter()
    for t,u in product(rules,repeat=2):
        a,b=fixed(t),fixed(u)
        same=any(t[r]==u[r]==r for r in labels)
        assert same==bool(a&b)
        if same:pairs['common']+=1
        elif a and b:
            pairs['disjoint']+=1
            coins=(min(a),min(b))
            assert all(F(sum(v[r]==r for r in coins),2)==F(1,2) for v in (t,u))
        else:pairs['at least one impossible']+=1
    assert pairs['common']==4**8-15**4==14911
    assert pairs['disjoint']==175**2-14911==15714
    print('Two possible rules:',pairs)
    # Same observable public rule and different silent commands.
    copy=(0,1,2,3)
    assert all(copy[r]==r for r in labels)
    assert fixed((1,2,3,0))==set()
    print('All checks passed.')
if __name__=='__main__':main()
