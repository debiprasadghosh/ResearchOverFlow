"""JEBRA026. Exact enumeration. Python 3.10+ standard library. Keep assertions enabled."""
from itertools import product,combinations
from collections import Counter,defaultdict
from math import prod

def records(n,p):
    return [x for x in product((-1,1),repeat=n) if prod(x)==p]
def labels(x):
    return tuple(a*b for a,b in zip(x,x[1:]+x[:1]))
def conflict(x,y):
    return any(a==b and x[(i+1)%len(x)]!=y[(i+1)%len(x)]
               for i,(a,b) in enumerate(zip(x,y)))
def score(R,code,side):
    # Uniform records and reader indices. Best decoder at each information set.
    groups=defaultdict(Counter)
    for x,c in zip(R,code):
        for i in range(len(x)):
            groups[c,i,x[i] if side else None][x[(i+1)%len(x)]]+=1
    return sum(max(row.values()) for row in groups.values())
def optimum(R,k,side):
    return max(score(R,code,side) for code in product(range(k),repeat=len(R)))
def main():
    for n in range(3,9):
        pos,neg=records(n,1),records(n,-1)
        assert set(map(labels,product((-1,1),repeat=n)))==set(pos)
        for k in range(n):
            for subset in combinations(range(n),k):
                def project(R):
                    return Counter(tuple(x[i] for i in subset) for x in R)
                assert project(pos)==project(neg)
        for R in (pos,neg):
            enc={x:min(x,tuple(-a for a in x)) if n%2==0 else x for x in R}
            for x,y in combinations(R,2):
                assert conflict(x,y)==(enc[x]!=enc[y])
            assert len(set(enc.values()))==2**(n-1-(n%2==0))
        print('n, class size, messages with own sign, bits:',n,len(pos),len(set(enc.values())),n-1-(n%2==0))
    for p in (-1,1):
        R=records(3,p)
        for side,expected in [(False,[6,9,10,12]),(True,[6,10,11,12])]:
            found=[optimum(R,k,side) for k in range(1,5)]
            assert found==expected
            print('product, private sign, correct out of 12:',p,side,found)
        for x in R:
            for j in range(3):
                assert prod(x[:j]+x[j+1:])==p*x[j]
    # Each triad is compatible in one context and incompatible in the other.
    crossed=Counter()
    for x in product((-1,1),repeat=3):
        for rule in (-1,1):
            crossed[x,prod(x)!=rule]+=1
    assert len(crossed)==16 and set(crossed.values())=={1}
    print('All assertions passed.')
if __name__=='__main__':main()
