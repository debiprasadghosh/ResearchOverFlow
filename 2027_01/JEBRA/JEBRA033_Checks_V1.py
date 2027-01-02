"""JEBRA033, Python 3.10+. Run with assertions enabled."""
from fractions import Fraction as F
from itertools import product
from collections import Counter
h=F(1,4)
def losses(p,k,c,late):
    return dict(A=p,B=1-p+k,Hold=h+k,Ask=c+(k if late else p*k))
def direct(p,k,c,late):
    # Enumerate all terminal responses after the perfect report. A pause has
    # already been paid for in the late case. A timely reply allows a later veto.
    def risk(state,answer,paused):
        return (h if answer=='Hold' else int(answer!=state)) + (k if not paused and answer!='A' else 0)
    def mean(a,b,paused):
        return (1-p)*risk('A',a,paused)+p*risk('B',b,paused)
    answers=('A','B','Hold')
    results={a:mean(a,a,False) for a in answers}
    results['Ask']=c+(k if late else 0)+min(mean(a,b,late) for a,b in product(answers,repeat=2))
    return results
def winners(d):
    return tuple(x for x,v in d.items() if v==min(d.values()))
if __name__=='__main__':
    counts=Counter()
    for i,j,l in product(range(101),range(10),range(1,11)):
        p,k,c=F(i,100),F(j,20),F(l,20)
        for late in (False,True):
            d=losses(p,k,c,late)
            assert direct(p,k,c,late)==d
            counts['cases']+=1
            counts['ties']+=len(winners(d))>1
            if not late:
                cut=min(p,1-p+k,h+k)
                assert (winners(d)==('Ask',) and 'Ask' not in winners(losses(p,k,c,True)))==(cut-k<c<cut-p*k)
                counts['strict switches']+=cut-k<c<cut-p*k
    print(counts)
    k=F(3,20)
    for i,j,late,target in [(20,10,False,'Ask'),(20,10,True,'A'),(60,10,True,'Ask'),(60,35,True,'Hold'),(90,35,True,'B')]:
        d=losses(F(i,100),k,F(j,100),late)
        print(i,j,late,d,winners(d))
        assert winners(d)==(target,)
    pair=[losses(F(i,100),k,F(35,100),True) for i in (60,90)]
    regret={a:sum(d[a]-min(d.values()) for d in pair)/2 for a in pair[0]}
    assert min(regret.values())==F(3,40)
    print('Restricted decoder regret',regret)
    print('All checks passed.')
