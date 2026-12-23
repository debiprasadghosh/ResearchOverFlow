"""Independent finite checks for Hierarchical Position Reindexing V2.
Python 3.10+, standard library only. Run without optimization (-O disables assertions).
A mask with all ones is a no-op, included in the mask totals.
"""
from collections import Counter
from itertools import combinations, product
from math import comb, cos, sin, fsum
if not __debug__:
    raise RuntimeError('Run without -O')
def rotate(x, s):
    return [v * complex(cos(s*w),sin(s*w)) for v,w in zip(x,freq)]
def score(q,k):
    return fsum((x.conjugate()*y).real for x,y in zip(q,k))
def dist(selection,i):
    return len(selection)-selection.index(i)
freq=[10000**(-j/8) for j in range(8)]
q=[complex(.9-.04*j,-.2+.02*j) for j in range(8)]
def key(i):
    return [complex(.4+.01*i,.3+.02*j) for j in range(8)]
masks=plans=need=canonical=src=0
err=0.
for n in range(1,10):
    runs=Counter()
    for m in product((0,1),repeat=n):
        I=[i for i,x in enumerate(m) if x]
        if not I:continue
        masks+=1
        J=list(range(n))
        shift={i:dist(J,i)-dist(I,i) for i in I}
        hist=Counter(shift.values())
        count=sum(x and (not i or not m[i-1]) for i,x in enumerate(m))
        assert len(hist)==count
        runs[count]+=1
        need+=len(hist)>1
        canonical+=any(shift.values())
        times=[10+i*i for i in J]
        old={i:200-times[i] for i in I}
        new={i:200-times[i] for i in J}
        src+=any(old[i]!=new[i] for i in I)
        for b in range(1,len(hist)+1):
            plans+=1
            top=[k for k,_ in hist.most_common(b)]
            assert sum(hist[k] for k in top)==max(sum(hist[k] for k in x) for x in combinations(hist,b))
            for i,a in shift.items():
                s=a if a in top else top[0]
                z=rotate(key(i),-dist(I,i))
                err=max(err,abs(score(rotate(q,s),rotate(z,s-a))-score(q,rotate(key(i),-dist(J,i)))))
    for r,k in runs.items():assert k==comb(n+1,2*r)
assert (masks,plans,need,canonical,src)==(1013,2304,848,968,0) and err<1e-12
print('masks, budgets, one optimal shift, zero shift, source:',masks,plans,need,canonical,src)
print('8-plane max absolute score error:',err)
chains=keys=wrong=0
phase_error=0.
for n in range(3,9):
    K=list(range(n))
    for w in product(range(3),repeat=n):
        if len(set(w))!=3:continue
        chains+=1
        I=[i for i,x in enumerate(w) if x==0]
        J=[i for i,x in enumerate(w) if x<=1]
        restricted=[J.index(i) for i in I]
        for i in I:
            keys+=1
            assert restricted.index(J.index(i))==I.index(i)
            stored=dist(I,i)  # no write-back on second pass
            previous=dist(J,i)
            final=dist(K,i)
            latest=final-previous
            assert previous-stored+latest==final-stored
            wrong+=latest!=final-stored
            z=rotate(key(i),-stored)
            phase_error=max(phase_error,abs(score(rotate(q,final-stored),z)-score(q,rotate(key(i),-final))))
assert phase_error<1e-12
print('strict chains, retained occurrences, latest-only phase failures:',chains,keys,wrong)
print('three-pass max absolute score error:',phase_error)
I=[10,100,400,700,1000]
J=sorted(I+[50,900])
assert [dist(J,i)-dist(I,i) for i in I]==[2,1,1,1,0]
assert dist(sorted(J+[950]),100)-dist(I,100)==2
assert (2-6)!=(2-4)
def gaps(t):return [b-a for a,b in zip(t,t[1:])]
assert [max(gaps(t))>100 for t in [[1,2,3],[1,1000,1000000]]]==[False,True]
print('All checks passed.')
