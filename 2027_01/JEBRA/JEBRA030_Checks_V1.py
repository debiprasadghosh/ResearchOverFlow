"""JEBRA030, Python 3.10+. Run with assertions enabled. No external packages."""
from itertools import combinations,product
from fractions import Fraction as F
actions=('X','A','B','1','2','3','4') # earlier wins ties
def value(plan,q,r):
    """Enumerate joint availability of A,B and independent availability of X."""
    dist={(1,1):r,(1,0):q-r,(0,1):q-r,(0,0):1-2*q+r}
    assert min(dist.values())>=0 and sum(dist.values())==1
    total=0
    for (a,b),mass in dist.items():
        for x in (0,1):
            pair=(a or 'A' in plan) and (b or 'B' in plan)
            saved=sum(3 for i in '1234' if i in plan or pair)
            total+=mass*(q if x else 1-q)*(saved+5*bool(x or 'X' in plan))
    return total
def compare(q,r,budget):
    base=value((),q,r)
    def gain(p):return value(p,q,r)-base
    plans=list(combinations(actions,budget))
    best=max(plans,key=gain)
    g=()
    for _ in range(budget):
        g+= (max([i for i in actions if i not in g],key=lambda i:gain(g+(i,))),)
    return best,gain(best),g,gain(g)
if __name__=='__main__':
    q=F(1,4)
    for k in (1,2,3):
        print('Budget',k,compare(q,q*q,k))
    assert compare(q,q*q,2)==(('A','B'),F(45,4),('X','1'),F(105,16))
    for r in [F(0),F(1,4),F(7,24),F(1,2)]:
        print('q=1/2, r=',r,compare(F(1,2),r,2))
    for i in range(1,100):
        q=F(i,100)
        _,opt,g,greedy=compare(q,q*q,2)
        assert opt==12*(1-q*q)
        assert (g[0]=='X')==(12*q<=5)
        assert (opt==greedy)==(12*q>5)
    half=F(1,2)
    for j in range(49):
        r=F(j,96)
        _,opt,g,greedy=compare(half,r,2)
        assert opt==12*(1-r)
        assert (g[0]=='X')==(r>=F(7,24))
        assert opt-greedy==(min(F(7,2),9*(1-r)-F(5,2)) if r>=F(7,24) else 0)
    # Haar mean/detail for two slots: reconstructed as (m+d,m-d).
    for pair in product(range(-4,5),repeat=2):
        m,d=F(sum(pair),2),F(pair[0]-pair[1],2)
        assert (m+d,m-d)==pair
        assert max(map(abs,pair))==abs(m)+abs(d)
    print("All checks passed.")
