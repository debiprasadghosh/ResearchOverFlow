"""Exact one-bit retention experiment for C24. Python 3, standard library only."""
from itertools import product
from math import exp, isclose

def accuracy(p, q):
    """p[c] is probability of keeping the context-favoured field, q is query reliability."""
    total = 0
    for a,b,c,j,k in product(range(2),repeat=5):
        query = q if j == c else 1-q
        keep = p[c] if k == c else 1-p[c]
        total += query*keep*int((a,b)[k] == (a,b)[j])/8
    return total

def train(q, steps=40, rate=4):
    # Separate logits, exact expectation of the one-step policy gradient.
    logits=[0.,0.]
    for _ in range(steps):
        for c,x in enumerate(logits):
            p=1/(1+exp(-x))
            logits[c]+=rate*0.5*p*(1-p)*(q-0.5)
    return [1/(1+exp(-x)) for x in logits]

def code_ceiling(q):
    # Best decoder for every deterministic 1-bit encoder for context A.
    # Symmetry gives the same optimum for B. Neither query nor raw record is
    # available to the encoder after the retention decision.
    states=list(product(range(2),repeat=2))
    def score(code):
        return sum(w*max(sum(m==z and s[j]==v for m,s in zip(code,states))
                         for v in (0,1))/4
                   for j,w in enumerate((q,1-q)) for z in (0,1))
    return max(map(score, product(range(2),repeat=4)))

if __name__=='__main__':
    q=.8
    learned=train(q)
    print('context-conditional keep probabilities',learned)
    for label,p in [('always A',[1,0]),('trained',learned),('script',[1,1])]:
        print(label,*(round(accuracy(p,r),6) for r in (q,1-q,.5)))
    for r in (.2,.5,.8,1):
        assert isclose(code_ceiling(r),.5+.5*max(r,1-r))
    assert isclose(accuracy([1,0],q),.75)
    assert isclose(accuracy(learned,q),.6+.3*learned[0])
    assert .75 < accuracy(learned,q) < code_ceiling(q)
    print('Exact one-bit ceilings checked.')
