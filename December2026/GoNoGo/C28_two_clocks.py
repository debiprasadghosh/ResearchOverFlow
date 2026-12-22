"""Exact toy checks for C28. Python 3. No dependencies, datasets or fitted timing claims."""
from itertools import product, permutations, combinations
from fractions import Fraction as F

# Stage 1. The compiler sees only (input, teacher output) pairs.
cases=list(product(range(4),range(2),range(2)))
def oracle(x,a,b):
    return 2*x-3-2*a*b

def compile_table(key, tight=True):
    table={}
    for k in sorted(set(map(key,cases))):
        values=[oracle(*s) for s in cases if key(s)==k]
        mean=F(sum(values),len(values))
        radius=max(abs(v-mean) for v in values)
        table[k]="go" if mean>radius else "hold" if mean < -radius else "fallback"
        if tight:
            table[k]="go" if min(values)>0 else "hold" if max(values)<0 else "fallback"
    return table

def check(key, tight=True):
    table=compile_table(key,tight)
    count=0
    for s in cases:
        answer=table[key(s)]
        if answer!='fallback':
            count+=1
            assert (answer=='go')==(oracle(*s)>0)
    return table,count

# Stage 2. A and B are complementary, C works alone.
items='ABC'
def value(S,q=F(1)):
    return F(3,5)*q*({'A','B'}<=set(S))+F(1,4)*('C' in S)
def credit(q):
    phi=dict.fromkeys(items,F(0))
    for order in permutations(items):
        S=set()
        for i in order:
            phi[i]+=(value(S|{i},q)-value(S,q))/6
            S.add(i)
    assert sum(phi.values())==value(items,q)
    return phi
def optimum(k,q):
    return max((value(S,q),''.join(S)) for S in combinations(items,k))
if __name__=='__main__':
    conservative,n=check(lambda s:s[0],tight=False)
    print("symmetric bound",conservative,n)
    assert n==8
    for key,expected in [(lambda s:s[0],12),(lambda s:(s[0],s[1] if s[0]==2 else 0),14)]:
        t,c=check(key)
        assert c==expected
        print(t,'direct coverage',c,'/',len(cases))
    for q in (F(1),F(1,2)):
        p=credit(q)
        print('timely B probability',q,'credit',p)
        for k in (1,2):
            ranked=sorted(items,key=p.get,reverse=True)[:k]
            print('budget',k,'top-credit',ranked,value(ranked,q),'optimum',optimum(k,q))
    assert optimum(1,F(1))==(F(1,4),'C')
    assert optimum(2,F(1,2))==(F(3,10),'AB')
