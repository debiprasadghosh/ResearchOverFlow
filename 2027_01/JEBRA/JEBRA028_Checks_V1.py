"""JEBRA028. Exact deterministic codebook search, Python 3.10+, no packages."""
from itertools import product, combinations, permutations
from fractions import Fraction as F
states = tuple(product((0,1), repeat=2))
def distance(x,y):
    return sum(a!=b for a,b in zip(x,y))
def loss(book,p):
    return sum(w*min(distance(x,y) for y in book) for x,w in zip(states,p))/2
# Enumerate all common scalar orders, both directions and five cuts per output.
def threshold_min(p):
    best=1
    count=0
    for order in permutations(states):
        for i,j in product(range(5),repeat=2):
            for a,b in states:
                score=sum(p[states.index(x)]*distance(x,((k>=i)^a,(k>=j)^b)) for k,x in enumerate(order))
                best=min(best,score/2)
                count+=1
    assert count==2400
    return best
def code_min(k,p):
    return min(loss(book,p) for book in combinations(states,k))
if __name__=='__main__':
    for n in (0,1,5,10,25):
        e=F(n,100)
        p=((1-e)/3,)*3+(e,)
        results=[code_min(1,p),code_min(2,p),threshold_min(p),code_min(4,p)]
        assert results[1:]==[(e+(1-e)/3)/2,e/2,0]
        print('P(11)',e,'constant, one bit, two thresholds, two bits',*results)
    # Arbitrary scalar decoding recovers both flags exactly.
    for c,i in states:
        assert divmod(2*c+i,2)==(c,i)
    # Independent noisy decisions with common per-duty error rate q.
    for q in [F(k,100) for k in range(51)]:
        for x in states:
            expected=sum(q**distance(x,y)*(1-q)**(2-distance(x,y))*distance(x,y)/2 for y in states)
            assert expected==q
    print("All checks passed.")
