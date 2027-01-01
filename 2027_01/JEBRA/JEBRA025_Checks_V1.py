"""JEBRA025. Exact arithmetic, Python 3.10+, standard library, assertions on."""
from fractions import Fraction as F
from itertools import product,combinations
from collections import Counter,defaultdict

def worlds(k,j):
    # 10 equally likely occasions. C present on 8, P and E each on 5.
    # k occasions without either copy; E present on j of those k.
    C=set(range(8))
    P=set(range(5-(2-k)))|set(range(8,10-k))
    E=set(range(5-j))|set(range(10-k,10-k+j))
    assert list(map(len,(C,P,E)))==[8,5,5]
    assert len(C|P)==10-k and len((E-C)-P)==j
    return [(i in C,i in P,i in E) for i in range(10)]

def score(w,weights,protect):
    r,x,a=weights
    c,p,e=w
    h=c or p or 'P' in protect
    e=e or 'E' in protect
    return r*h+x*(h and e)+a*e

def audit(k,j,weights):
    r,x,a=weights
    h=1-F(k,10);u=F(j,10);e=F(1,2)
    W=worlds(k,j)
    val={s:sum(score(w,weights,s) for w in W)/10 for s in ('','P','E','PE')}
    p=val['P']-val[''];z=val['E']-val['']
    assert p==r*(1-h)+x*u and z==a*(1-e)+x*(h-e+u)
    assert p-z==(r+x)*(1-h)-(a+x)*(1-e)
    assert val['PE']==1 and 1-val['P']-val['E']+val['']==x*(1-h-u)
    lost=val['']-sum(score((c,False,t),weights,'') for c,b,t in W)/10
    sole=r*sum(b and not c for c,b,t in W)/10
    special=x*sum(b and t and not c for c,b,t in W)/10
    assert lost==sole+special and (lost==0)==(sole==special==0)
    return p,z,val['']
def main():
    layouts=[(k,j) for k in range(3) for j in range(k+1)]
    # Recover all feasible joint summaries independently by enumeration.
    C=set(range(8)); subsets=list(map(set,combinations(range(10),5)))
    observed={(10-len(C|p),len(e-C-p)) for p,e in product(subsets,repeat=2)}
    assert observed==set(layouts)
    weights=[(F(i,10),F(j,10),F(10-i-j,10)) for i in range(11) for j in range(11-i)]
    assert len(weights)==66
    tally=Counter();regret=Counter(); summaries=defaultdict(Counter)
    for w in weights:
        r,x,a=w
        for k,j in layouts:
            p,z,b=audit(k,j,w)
            winner='P' if p>z else 'E' if p<z else 'tie'
            tally[winner]+=1
            summaries[k][winner]+=1
            policies={'always P':True,'always E':False,'assume independence':(r+x)*F(1,10)>(a+x)/2,
                'know joint failures':(r+x)*F(k,10)>(a+x)/2}
            for name,useP in policies.items():
                gap=max(p,z)-(p if useP else z)
                tally[name]+=int(gap>0);regret[name]+=gap
    print(len(subsets)**2,'labelled schedules;',len(layouts),'summaries;',len(weights)*len(layouts),'cells')
    print(tally,dict(summaries))
    for name in regret:print(name,'mean regret',regret[name]/396,float(regret[name]/396))
    for k,j in layouts:
        p,z,b=audit(k,j,(F(7,10),F(2,10),F(1,10)))
        print('k,j,baseline,P,E,both extra over additive',k,j,b,p,z,1-b-p-z)
    assert [tally[key] for key in ('P','E','tie','assume independence','know joint failures')]==[33,357,6,20,0]
    assert regret['assume independence']==F(109,100)
    w=(F(7,10),F(2,10),F(1,10))
    for j in (0,2):
        p,z,b=audit(2,j,w)
        assert (F(4,5)*p>z)==(j==0)
    # P already covers both occasions when C is missing.
    W=worlds(0,0)
    deleted=sum(score((c,False,e),w,'') for c,p,e in W)/10
    assert audit(0,0,w)[2]-deleted==F(14,100)
    print('Deletion loss',audit(0,0,w)[2]-deleted)
    # A pair of independent fair signs cannot be guessed better than chance
    # if the query needs a missing sign. Verify for each retention mask.
    for h,e in product((False,True),repeat=2):
        for f,known in [(lambda x,y:x,h),(lambda x,y:x*y,h and e),(lambda x,y:y,e)]:
            cells=defaultdict(Counter)
            for x,y in product((-1,1),repeat=2):
                cells[x if h else None,y if e else None][f(x,y)]+=1
            assert sum(max(c.values()) for c in cells.values())==(4 if known else 2)
    assert audit(2,1,(F(7,10),F(2,10),F(1,10)))[:2]==(F(16,100),F(13,100))
    print('All assertions passed.')
if __name__=='__main__':main()
