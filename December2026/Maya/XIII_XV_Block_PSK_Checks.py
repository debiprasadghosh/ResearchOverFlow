"""Papers XIII-XV. Python 3.10+, standard library only. No external data."""
from fractions import Fraction as F
from itertools import combinations, product
from math import prod
from random import Random
from statistics import mean
from heapq import heappush, heappop
from itertools import count

def actions(n,k):
    return [frozenset(x) for x in combinations(range(1,n+1),k)]

def expected_gain(n, protect, payoff, probability):
    total=0
    for bits in product((0,1),repeat=n):
        s=frozenset(i+1 for i,x in enumerate(bits) if x)
        total+=probability(bits)*(payoff(s|protect)-payoff(s))
    return total

def paper13():
    def v(s):return int({1,2}<=s)+F(3,5)*len(s&{3,4})
    for i in range(101):
        q=F(i,100)
        def probability(b):return (q if b[0]==b[1] else 1-q)/8
        for b in actions(4,1)+actions(4,2):
            result=expected_gain(4,b,v,probability)
            m=len(b&{1,2})
            correct=[0,(1-q)/2,1-q/2][m]+(len(b)-m)*F(3,10)
            assert result==correct
    print('XIII: 1,010 exact comparisons passed')

def paper14():
    for sign in (1,-1):
        def v(s):
            return len(s&{1,2,3})+F(11,10)*len(s&{4,5,6})+sign*F(1,2)*(1+prod(1 if j in s else -1 for j in [1,2,3]))
        for n in range(6):
            for b in actions(6,n):
                assert all(v(b|{j})>=v(b) for j in range(1,7))
        for k in (1,2,3):
            scores={}
            for b in actions(6,k):
                g=expected_gain(6,b,v,lambda bits:F(1,64))
                m=len(b&{1,2,3})
                assert g==F(m,2)+F(11,20)*(k-m)+sign*F(1,2)*int(m==3)
                scores[b]=g
            if k==3:
                best=max(scores,key=scores.get)
                print('XIV: sign',sign,'winner',sorted(best),'gain',scores[best])
                assert best==({1,2,3} if sign==1 else {4,5,6})

def solve(w,terms,k):
    """Best-first splitting. A term is (frozenset of required indices, bonus)."""
    assert all(b>=0 for t,b in terms)
    todo=[]; serial=count(); tested=0; best=-1; winner=None
    def value(s):return sum(w[j-1] for j in s)+sum(b for t,b in terms if t<=s)
    def add(yes,no):
        nonlocal best,winner,tested
        need=k-len(yes)
        avail=[j for j in range(1,len(w)+1) if j not in yes|no]
        if need<0 or need>len(avail):return
        avail.sort(key=lambda j:(-w[j-1],j))
        trial=yes|frozenset(avail[:need])
        valid=[(t,b) for t,b in terms if not t&no and len(t-yes)<=need]
        bound=sum(w[j-1] for j in trial)+sum(b for t,b in valid)
        if bound<=best:return
        score=value(trial);tested+=1
        if score>best:best,winner=score,trial
        if bound<=best:return
        pivot=min(max(((t,b) for t,b in valid if not t<=trial),key=lambda x:x[1])[0]-yes)
        heappush(todo,(-bound,next(serial),yes,no,pivot))
    add(frozenset(),frozenset())
    while todo:
        neg,_,yes,no,j=heappop(todo)
        if -neg<=best:break
        add(yes|{j},no);add(yes,no|{j})
    return best,winner,tested

def paper15():
    w=[8,7,1,1,6,6,1,0]
    result=solve(w,[(frozenset({3,5}),10)],4)
    assert result[:2]==(32,{1,2,3,5})
    print('XV: example',result)
    rng=Random(29);candidates=actions(12,4)
    for m in (0,4,12,32):
        calls=[]
        for _ in range(100):
            w=[rng.randint(0,10) for j in range(12)]
            terms=[(frozenset(rng.sample(range(1,13),rng.choice([2,3]))),rng.randint(1,10)) for j in range(m)]
            score,_,cost=solve(w,terms,4)
            oracle=max(sum(w[j-1] for j in s)+sum(b for t,b in terms if t<=s) for s in candidates)
            assert score==oracle
            calls.append(cost)
        print('XV: terms, mean and max full candidate scores',m,mean(calls),max(calls))
if __name__=='__main__':
    paper13();paper14();paper15()

def check_haar():
    # Use the squared inequality with exact integer arithmetic.
    rng=Random(30)
    for _ in range(100):
        w=sorted([rng.randint(-10,10) for _ in range(16)],reverse=True)
        n=len(w);total=sum(w)
        for k in range(n+1):
            assert (n*sum(w[:k])-k*total)**2 <= k*(n-k)*(n*sum(x*x for x in w)-total**2)
    print('XV: 1,700 Haar bounds passed')

if __name__=='__main__':
    check_haar()
