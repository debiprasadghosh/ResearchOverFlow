"""JEBRA024, exact finite checks. Python 3.10+, standard library, assertions on."""
from itertools import product,combinations
from math import prod,comb
from collections import Counter
from fractions import Fraction as F
X=list(product((-1,1),repeat=3))
I=tuple(range(8))
def rules(max_size):
    return {tuple(s*prod(x[j] for j in cols) for x in X)
            for n in range(1,max_size+1) for cols in combinations(range(3),n) for s in (-1,1)}
single=rules(1)
atoms=rules(3)
balanced={y for y in product((-1,1),repeat=8) if sum(y)==0}
outside=balanced-atoms
def agrees(a,b,T):return all(a[i]==b[i] for i in T)
def audit(k):
    stats={name:Counter() for name in ('pool','episode','single','atom','balance','both')}
    split=Counter()
    for T in combinations(I,k):
        H=[i for i in I if i not in T]
        for y in balanced:
            models={lab:[v for v in fam if agrees(y,v,T)] for lab,fam in
                      [('single',single),('atom',atoms),('balance',balanced)]}
            if k==6:
                assert len(models['atom'])<=1
                mixed=y[H[0]]!=y[H[1]]
                assert len(models['balance'])==1+int(mixed)
                split['atom fits' if models['atom'] else 'reject',mixed,y in atoms]+=1
            for i in H:
                pool=sum(y[j] for j in T)
                preds={'pool':(pool>0)-(pool<0),'episode':0}
                for lab,fam in models.items():
                    signs={v[i] for v in fam}
                    preds[lab]=next(iter(signs)) if len(signs)==1 else 0
                preds['both']=preds['atom'] if preds['atom']==preds['balance'] else 0
                for method,z in preds.items():
                    stats[method]['open' if not z else 'correct' if z==y[i] else 'wrong']+=1
                    if z:stats[method]['familiar family' if y in atoms else 'outside family']+=1
                assert preds['balance'] in (0,y[i])
                if y in atoms:assert preds['atom'] in (0,y[i])
    return stats,split
def main():
    assert (len(single),len(atoms),len(outside))==(6,14,56)
    assert {sum(a!=b for a,b in zip(v,w)) for v,w in combinations(atoms,2)}=={4,8}
    layout=Counter()
    for T in combinations(I,4):
        codes=Counter(tuple(y[i] for i in T) for y in atoms)
        if len(codes)==14:
            assert set(codes.values())=={1}
        else:assert len(codes)==8 and Counter(codes.values())=={1:2,2:6}
        layout[len(codes)]+=1
    assert layout=={8:14,14:56}
    print('four-example layouts by distinct signatures',layout)
    print('k, held-out predictions, atom correct/wrong/defer, balance correct')
    for k in range(1,8):
        stats,split=audit(k)
        n=70*comb(8,k)*(8-k)
        a=stats['atom']
        assert sum(a[s] for s in ('correct','wrong','open'))==n
        print(k,n,a['correct'],a['wrong'],a['open'],stats['balance']['correct'])
        if k==6:
            expected={'pool':(0,1680,2240),'episode':(0,0,3920),'single':(336,192,3392),
                      'atom':(784,448,2688),'balance':(1680,0,2240),'both':(336,0,3584)}
            for name,row in expected.items():
                assert tuple(stats[name][k] for k in ('correct','wrong','open'))==row
            print('splits',split)
            for method,d in stats.items():
                print(method,*(d[s] for s in ('correct','wrong','open','familiar family','outside family')))
            assert (a['correct'],a['wrong'],a['open'])==(784,448,2688)
            assert stats['balance']['correct']==1680
    for rho in (F(1,5),F(1,2),F(9,13),F(4,5)):
        good,bad=rho/14,(1-rho)/56
        assert bad/(good+bad)==(1-rho)/(1+3*rho)
        print('family prior',rho,'conditional atom error',bad/(good+bad))
    # The held-out contexts 0 and 4 have opposite first coordinates.
    v=tuple(x[0] for x in X)
    w=tuple(-a if i in (0,4) else a for i,a in enumerate(v))
    assert v in single and w in outside and agrees(v,w,[1,2,3,5,6,7])
    def loss(y,cue):
        return sum((yy-F(sum(val for val,t in zip(y,cue) if t==tag),cue.count(tag)))**2
                   for yy,tag in zip(y,cue))
    pair=tuple(x[0]*x[1] for x in X)
    assert (8-loss(v,v),8-loss(pair,v),8-loss(w,v),8-loss(pair,pair))==(8,0,2,8)
    for prior,n in [(F(9,13),1),(F(19,23),2)]:
        assert n*(1-prior)/(1+3*prior)==F(1,10)
    for repetitions in (1,10,100):
        for y in balanced:
            pooled=F(sum(y)*repetitions,len(y)*repetitions)
            assert pooled==0 and sum((a-pooled)**2 for a in y)==8
    print('All assertions passed.')
if __name__=='__main__':main()
