"""B28. Python 3 + NumPy. Exact rational game calculations and float Haar tests."""
from fractions import Fraction as Q
from itertools import combinations
from collections import defaultdict
from math import comb
import random
import numpy as np
F=frozenset

class Ledger:
    """Store contracted dividends, including those involving future factors."""
    def __init__(self, game, active):
        self.W=set(active);self.P=defaultdict(Q);self.B=Q(0)
        self.D={};self.index=defaultdict(set)
        for e,c in game.items():self.change(F(e),Q(c))
    def distribute(self,e,c):
        if e<=self.W:
            for i in e:self.P[i]+=c/len(e)
    def change(self,e,c):
        if not e:self.B+=c;return
        self.distribute(e,c)
        v=self.D.get(e,0)+c
        if v:
            self.D[e]=v
            for i in e:self.index[i].add(e)
        elif e in self.D:
            del self.D[e]
            for i in e:self.index[i].remove(e)
    def consolidate(self,k):
        assert k in self.W
        affected=list(self.index[k])
        for e in affected:
            c=self.D[e]
            self.change(e,-c);self.change(e-{k},c)
        self.W.remove(k)
        assert self.P.pop(k,0)==0
        return len(affected)
    def admit(self,j):
        assert j not in self.W
        self.W.add(j)
        for e in self.index[j]:self.distribute(e,self.D[e])
        return len(self.index[j])

def check(L,g,B):
    # Independent reference: raw coalition scores, no contracted terms.
    W=sorted(L.W);n=len(W)
    def v(S):return sum(c for e,c in g.items() if e<=S)
    assert L.B==v(B)
    scores={F(s):v(B|set(s)) for k in range(n+1) for s in combinations(W,k)}
    for i in W:
        exact=sum(Q(scores[s|{i}]-y,n*comb(n-1,len(s))) for s,y in scores.items() if i not in s)
        assert exact==L.P[i]
    assert L.B+sum(L.P.values())==v(B|set(W))

def transform(x):
    a=x.copy();layers=[]
    while len(a)>1:
        layers.append((a[::2]-a[1::2])/np.sqrt(2))
        a=(a[::2]+a[1::2])/np.sqrt(2)
    return layers+[a]
def replace(layers,i,delta):
    for d in layers[:-1]:
        delta/=np.sqrt(2)
        d[i//2]+=delta if i%2==0 else -delta
        i//=2
    layers[-1][0]+=delta
def main():
    g={F(k):v for k,v in dict(A=2,B=4,K=3,AK=6,BK=-2,ABK=6,AJ=4,KJ=8,AKJ=6,J=1,BJ=-4).items()}
    L=Ledger(g,'ABK');check(L,g,set());print('start',L.B,dict(L.P))
    L.consolidate('K');check(L,g,{'K'});print('transfer',L.B,dict(L.P))
    L.admit('J');check(L,g,{'K'});print('admit',L.B,dict(L.P))
    D=Ledger(g,'ABJ');check(D,g,set());print('delete instead',D.B,dict(D.P))
    rng=random.Random(28);cost=[];states=0
    for _ in range(10):
        game={}
        for r in range(1,5):
            for edge in combinations(range(18),r):
                if rng.random() < .055:game[F(edge)]=rng.choice([-5,-2,-1,1,3,6])
        L=Ledger(game,range(6));b=set();check(L,game,b);states+=1
        for k in range(12):
            a=L.consolidate(k);b.add(k);check(L,game,b);states+=1
            c=L.admit(k+6);check(L,game,b);states+=1
            cost.append((a+c,len(game)))
    print('verified states',states,'mean indexed visits, raw terms',np.mean(cost,axis=0))
    r=np.random.default_rng(28);x=r.normal(size=4096);l=transform(x);err=0
    for i in r.integers(0,len(x),size=128):
        y=r.normal();replace(l,int(i),y-x[i]);x[i]=y
        err=max(err,max(np.max(abs(a-b)) for a,b in zip(l,transform(x))))
    assert err<1e-12
    print('Haar max absolute error',err)
if __name__=='__main__':
    main()
