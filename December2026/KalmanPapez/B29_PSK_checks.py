"""B29 PSK. Deterministic examples only. Python 3 + NumPy."""
from fractions import Fraction as F
from itertools import permutations, combinations
from math import factorial
import numpy as np
from numpy.testing import assert_allclose as close

def game(m,r):
    # A measures X, m channels measure Y. r is later effective noise for X.
    names='ABCD'[:m+1]
    p=F(1) if r is None else r/(1+r)
    def value(S):
        k=len(set(S)-{'A'})
        return ('A' in S)*p*p/(p+F(1,4))+F(k,k+1)
    phi=dict.fromkeys(names,F(0))
    for order in permutations(names):
        s=set()
        for i in order:
            old=value(s);s.add(i)
            phi[i]+=(value(s)-old)/factorial(len(names))
    bz={}
    for i in names:
        others=set(names)-{i}
        bz[i]=sum(value(set(s)|{i})-value(s) for k in range(m+1)
                  for s in combinations(others,k))/2**m
    assert sum(phi.values())==value(names)
    assert phi['B']==F(1,m+1)
    # Independent matrix calculation of every posterior trace reduction.
    for k in range(m+2):
        for S in combinations(names,k):
            H=np.array([[1.,0.] if i=='A' else [0.,1.] for i in S]).reshape(-1,2)
            precision=np.diag([1/float(p),1.])+H.T@np.diag([4 if i=='A' else 1 for i in S])@H
            close(float(p)+1-np.trace(np.linalg.inv(precision)),float(value(S)),atol=1e-13)
    return phi,bz

def main():
    for m in [1,2,3]:
        for r in [None,F(3,2),F(1),F(2,3),F(1,4)]:
            a,b=game(m,r)
            print('m r A B Banzhaf(B)',m,r,a['A'],a['B'],b['B'])
    a,b=game(3,F(2,3))
    assert b['B']==F(11,48) and a['B']>a['A']>b['B']
    # Explicit RTS backward step and equivalent batch update.
    for y in [-1.,0.,1.]:
        for z in [-2.,0.,2.]:
            for use in [0,1]:
                p=1/(1+4*use);mu=4*use*y*p
                q=1/6;R=.5
                pred=p+q;K=pred/(pred+R)
                J=p/pred
                smooth=mu+J*K*(z-mu)
                var=p+J**2*((1-K)*pred-pred)
                batch=1/(1+4*use+1/(q+R))
                close([smooth,var],[batch*(4*use*y+z/(q+R)),batch])
    # Two channels with common latent signal, innovation (0,1).
    for S12,expected in [(F(2,3),[F(1,12),F(7,12)]),(F(1,3),[F(-1,12),F(5,12)])]:
        assert [(S12-F(1,2))/2,(S12+F(1,2))/2]==expected
    print('RTS/batch and innovation checks complete')
if __name__=='__main__':main()
