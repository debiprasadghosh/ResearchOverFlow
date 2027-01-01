"""JEBRA021. Exact finite policies, Python 3.10+ with assertions enabled."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict,Counter
H=F(1,2)
def worlds(p):
    for n in (2,4):
        for signs in product((-1,1),repeat=4):
            h,r,s,t=signs
            yield n,signs,h*r*(1 if n==2 else s*t),(p if n==2 else 1-p)/16

def fixed(p,c,k):
    return H*(p*(k>=2)+(1-p)*(k==4))-k*c

def opt(p,c):
    return max(0,-c+p*max(0,H-c)+(1-p)*max(0,H-3*c))

def run(p,c):
    rows=list(worlds(p))
    def leaf(sub):
        return max(0,sum(w*d for n,z,d,w in sub))
    def best(sub,k):
        if k==4:return leaf(sub)
        groups=defaultdict(list)
        for row in sub:
            n,z,d,w=row
            groups[(n,z[0]) if k==0 else z[k]].append(row)
        return max(leaf(sub),sum(best(v,k+1) for v in groups.values())-c*sum(v[3] for v in sub))
    assert best(rows,0)==opt(p,c)
    for k in range(5):
        tab=defaultdict(list)
        for row in rows:
            n,z,d,w=row
            tab[(n,z[:k]) if k else ()].append(row)
        assert sum(leaf(v) for v in tab.values())-k*c==fixed(p,c,k)
    capped=[]
    for k in range(5):
        cost=sum(w*c*min(n,k) for n,z,d,w in rows)
        gain=sum(w*max(0,d) for n,z,d,w in rows if n<=k)
        capped.append(gain-cost)
    assert max(capped)==max(0,p*H-2*c,H-(4-2*p)*c)
    return opt(p,c),max(fixed(p,c,k) for k in range(5))

def topology(p,mode):
    post=defaultdict(F)
    for n,z,d,w in worlds(p):
        h,r,s,t=z
        x=0 if mode!='serial retained' else h
        y=(h if mode=='nested' else x)+r
        if mode=='one bit':y+=h
        if mode=='recurrent':
            q=h
            for b in z[1:n]:q*=b
        else:
            q=(y*y//2-1)*(1 if n==2 else s*t)
        if mode!='serial erased':assert q==d
        # Give erased control all later signs plus the branch length.
        key=(n,z[1:n]) if mode=='serial erased' else q
        post[key]+=w*d
    return sum(max(0,v) for v in post.values())

def main():
    count=Counter();total=F(0);peak=F(0);where=[]
    for p in [F(i,10) for i in range(11)]:
        for j in range(31):
            c=F(j,100)
            a,b=run(p,c)
            assert a>=b
            gap=a-b
            count['all']+=1
            count['adaptive better']+=gap>0
            count['both stop value zero']+=a==0
            count['only adaptive positive']+=a>0 and b==0
            count['positive tie']+=a==b and a>0
            count['buy both branches']+=a>0 and 3*c<H
            count['short only']+=a>0 and 3*c>=H
            cap=max(0,p*H-2*c,H-(4-2*p)*c)
            header=max(0,p*H-(1+p)*c,H-(4-2*p)*c)
            assert a>=cap>=b and a==header
            count['beat cap']+=a>cap
            count['cap zero adaptive positive']+=a>0 and cap==0
            total+=gap
            if gap>peak:peak=gap;where=[]
            if gap==peak:where.append((p,c))
    assert (count['all'],count['adaptive better'],count['beat cap'],count['cap zero adaptive positive'],count['only adaptive positive'])==(341,154,19,5,22)
    assert peak==F(3,25)
    print(dict(count),'mean gap',total/count['all'],float(total/count['all']),'maximum',peak,where)
    for p,c in [(H,F(1,10)),(F(3,4),F(18,100)),(H,F(14,100)),(H,F(18,100))]:
        print('p,c',p,c,'fixed',[fixed(p,c,k) for k in range(5)],'adaptive',run(p,c)[0])
    for mode in ['nested','serial erased','one bit','serial retained','recurrent']:
        gross=topology(H,mode)
        assert gross==(0 if mode=='serial erased' else H)
        print(mode,'gross',gross,'net if forced to finish',gross-F(3,10))
    print('All assertions passed.')
if __name__=='__main__':main()
