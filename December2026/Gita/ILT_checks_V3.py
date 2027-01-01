"""Checks for the Inverted Looped Transformer, V3. Python 3.10+, no packages.
Run: python ILT_checks_V3.py   (runtime varies; assertions must be enabled)
Parts 1-7 reproduce the V2 checks. Part 8 tests finite horizons.
Nothing here simulates neural learning."""
from itertools import combinations,product
from collections import defaultdict
from fractions import Fraction as F
from math import log2,sqrt
import random
def subsets(items):
    for mask in range(1<<len(items)):
        yield tuple(x for i,x in enumerate(items) if mask>>i&1)
def components(n,edges):
    groups=[{i} for i in range(n)]
    for i,j in edges:
        a=next(g for g in groups if i in g)
        b=next(g for g in groups if j in g)
        if a!=b:
            a.update(b)
            groups.remove(b)
    return groups
def record(x,E,A=()):
    return tuple(x[i]^x[j] for i,j in E)+tuple(x[i] for i in A)
def reset(x,i):
    return x[:i]+(0,)+x[i+1:]
def part1():
    count=0
    for n in range(1,5):
        states=list(product(range(2),repeat=n))
        for E in subsets(list(combinations(range(n),2))):
            C=components(n,E)
            for A in subsets(list(range(n))):
                anchored=sum(bool(g.intersection(A)) for g in C)
                assert len({record(x,E,A) for x in states})==2**(n-len(C)+anchored)
                count+=1
            for R in subsets(list(range(n))):
                active=sum(len(g)>1 and bool(g.intersection(R)) for g in C)
                signatures=set()
                for x in states:
                    signatures.add((record(x,E),tuple(record(reset(x,i),E) for i in R)))
                    for i in range(n):
                        y=tuple(b^(j==i) for j,b in enumerate(x))
                        assert record(y,E)==tuple(v^(i in e) for v,e in zip(record(x,E),E))
                assert len(signatures)==2**(n-len(C)+active)
    print(count,'graph/anchor and equally many graph/reset cases passed')
    E=((0,1),(1,2),(0,2))
    for name,encoder in [('parities',lambda x:record(x,E[:2])),('raw AB',lambda x:x[:2]),('parities plus A',lambda x:record(x,E[:2],(0,)))]:
        for label,change in [('unchanged',lambda x:x),('reset A',lambda x:reset(x,0))]:
            hist=defaultdict(lambda:[0,0])
            for x in product(range(2),repeat=3):
                for j,v in enumerate(record(change(x),E)):
                    hist[encoder(x),j][v]+=1
            print(name,label,'optimal mistakes out of 24:',sum(min(v) for v in hist.values()))

# ---------------------------------------------------------------- shared tools
toggle=lambda i:(lambda x:x[:i]+(1-x[i],)+x[i+1:])
copy=lambda i,j:(lambda x:x[:i]+(x[j],)+x[i+1:])      # switch i takes the setting of switch j
rst=lambda i:(lambda x:reset(x,i))
same=lambda x:x
G='ground'                                            # a fixed point whose setting is always 0
def class_count(n,E,acts):
    """Number of histories that some sequence of actions and one question can separate (partition refinement)."""
    S=list(product((0,1),repeat=n)); lab={x:record(x,E) for x in S}; k=len(set(lab.values()))
    while True:
        new={x:(lab[x],)+tuple(lab[f(x)] for f in acts) for x in S}
        ids={v:i for i,v in enumerate(set(new.values()))}
        lab={x:ids[new[x]] for x in S}
        if len(ids)==k: return k
        k=len(ids)
def bits_by_ground(n,E,links):
    """Proposition 2. links holds pairs (i,j): i may be overwritten by j; j may be G (a reset)."""
    live={i for e in E for i in e}
    while True:
        more={j for i,j in links if i in live and j!=G}-live
        if not more: break
        live|=more
    num={**{i:i for i in range(n)},G:n}
    H=list(E)+[(num[i],num[j]) for i,j in links if i in live]
    return n+1-len(components(n+1,H))
def bits_by_rank(n,E,links):
    """The same number from linear algebra: rank over GF(2) of all questions pulled back through all actions."""
    basis={}
    def add(v):
        while v:
            h=v.bit_length()
            if h not in basis: basis[h]=v; return True
            v^=basis[h]
        return False
    todo=[(1<<i)|(1<<j) for i,j in E]
    while todo:
        v=todo.pop()
        if add(v):
            for i,j in links:
                if v>>i&1: todo.append((v^(1<<i))^(0 if j==G else 1<<j))
                else: todo.append(v)
    return len(basis)

def part2():
    print('\nPART 2. Propositions 1 and 2 under every sequence of actions')
    N=0
    for n in range(1,5):
        for E in subsets(list(combinations(range(n),2))):
            C=components(n,E)
            for R in subsets(list(range(n))):
                r=sum(len(g)>1 and bool(g&set(R)) for g in C)
                assert class_count(n,E,[toggle(i) for i in range(n)]+[rst(i) for i in R])==2**(n-len(C)+r)
                assert bits_by_ground(n,E,[(i,G) for i in R])==n-len(C)+r==bits_by_rank(n,E,[(i,G) for i in R])
                N+=1
    print(' Proposition 1, all sequences:',N,'cases, 0 failures')
    rng=random.Random(7); M=0; K=0
    def one(n,E,links):
        acts=[rst(i) if j==G else copy(i,j) for i,j in links]
        want=bits_by_ground(n,E,links)
        assert class_count(n,E,acts)==2**want==class_count(n,E,acts+[toggle(i) for i in range(n)])
        assert bits_by_rank(n,E,links)==want
    for n in range(1,4):
        for E in subsets(list(combinations(range(n),2))):
            for links in subsets([(i,j) for i in range(n) for j in [*range(n),G] if i!=j]): one(n,E,links); M+=1
    P=list(combinations(range(4),2)); L=[(i,j) for i in range(4) for j in [*range(4),G] if i!=j]
    for _ in range(4000):
        q=rng.choice((.1,.2,.4)); one(4,[e for e in P if rng.random()<.35],[l for l in L if rng.random()<q]); K+=1
    print(' Proposition 2, resets and copies in any mixture:',M,'cases through three switches (all of them),',K,'random cases with four; 0 failures')
    W=0
    for n in range(1,5):
        for E in subsets(list(combinations(range(n),2))):
            C=components(n,E); assert bits_by_ground(n,E,[(i,j) for g in C for i in g for j in g if i!=j])==n-len(C); W+=1
    print(' Copies inside a component add nothing:',W,'graphs, 0 failures')
    E=((0,1),(2,3))
    print(' Two separate pairs AB, CD. Differences:',bits_by_ground(4,E,[]),'bits; copy C onto A allowed:',bits_by_ground(4,E,[(0,2)]),'; reset A allowed:',bits_by_ground(4,E,[(0,G)]),'; reset A and C:',bits_by_ground(4,E,[(0,G),(2,G)]))

class RootCode:
    """Each switch stores its difference from its component's root; a component that allows a reset adds the root's own setting."""
    def __init__(s,x,E,R):
        s.comp={}; s.root={}; s.d={}; s.a={}
        for g in components(len(x),E):
            r=min(g)
            for i in g: s.comp[i]=g; s.root[i]=r
            for i in g-{r}: s.d[i]=x[i]^x[r]
            if len(g)>1 and g&set(R): s.a[r]=x[r]
    def size(s): return len(s.d)+len(s.a)
    def shift_root(s,r,v):
        for k in s.comp[r]-{r}: s.d[k]^=v
        if r in s.a: s.a[r]^=v
    def toggle(s,i):
        if s.root[i]==i: s.shift_root(i,1)
        else: s.d[i]^=1
    def reset(s,i):
        if len(s.comp[i])==1: return
        r=s.root[i]
        if i==r: s.shift_root(r,s.a[r])
        else: s.d[i]=s.a[r]
    def copy(s,i,j):
        if i==j: return
        r=s.root[i]
        if i==r: s.shift_root(r,s.d[j])
        else: s.d[i]=0 if j==r else s.d[j]
    def ask(s,i,j):
        need=[k for k in (i,j) if s.root[k]!=k]; s.reads=len(need)
        return sum(s.d[k] for k in need)%2

def part3():
    print('\nPART 3. The root code')
    rng=random.Random(3); steps=0; most=0
    for _ in range(1500):
        n=rng.randint(2,20); E=[e for e in combinations(range(n),2) if rng.random()<rng.choice((.05,.12,.3))]
        if not E: continue
        x=tuple(rng.randint(0,1) for _ in range(n)); R=[i for i in range(n) if rng.random()<.3]
        c=RootCode(x,E,R); C=components(n,E)
        assert c.size()==n-len(C)+sum(len(g)>1 and bool(g&set(R)) for g in C)
        for _ in range(40):
            k=rng.random(); i=rng.randrange(n)
            if k<.4: x=toggle(i)(x); c.toggle(i)
            elif k<.7 and R: i=rng.choice(R); x=reset(x,i); c.reset(i)
            else: j=rng.choice(sorted(c.comp[i])); x=copy(i,j)(x); c.copy(i,j)
            for u,v in E: assert c.ask(u,v)==x[u]^x[v]; most=max(most,c.reads)
            steps+=1
    print(' exact after',steps,'random toggles, resets and copies on graphs of 2 to 20 switches; stored bits per answer, at most:',most)

TRI=((0,1),(1,2),(0,2)); S3=list(product((0,1),repeat=3))
REC={'A':lambda x:x[0],'B':lambda x:x[1],'C':lambda x:x[2],'AB':lambda x:x[0]^x[1],'BC':lambda x:x[1]^x[2],'AC':lambda x:x[0]^x[2]}
def err(keep,acts):
    t=0
    for f in acts:
        for i,j in TRI:
            h=defaultdict(lambda:[0,0])
            for x in S3: y=f(x); h[tuple(REC[k](x) for k in keep)][y[i]^y[j]]+=1
            t+=sum(min(v) for v in h.values())
    return F(t,8*3*len(acts))
def part4():
    print('\nPART 4. Deleting from the triangle')
    T=[same]+[toggle(i) for i in range(3)]
    print(' raw settings only, best two to keep: error',min(err(k,T) for k in combinations('ABC',2)))
    print(' all six records available, best two to keep: error',min(err(k,T) for k in combinations(REC,2)))
    memo={}
    def greedy(k,B,acts):
        """(chance of ending exact, expected error) when ties are broken evenly at random"""
        if len(k)==B: e=err(k,acts); return F(e==0),e
        if (k,B) not in memo:
            d={q:err(tuple(z for z in k if z!=q),acts) for q in k}; m=min(d.values()); t=[q for q in k if d[q]==m]
            r=[greedy(tuple(z for z in k if z!=q),B,acts) for q in t]
            memo[k,B]=(sum(a for a,_ in r)/len(r),sum(b for _,b in r)/len(r))
        return memo[k,B]
    p,e=greedy(tuple(REC),2,T); print(' one at a time from all six down to two: exact with chance',p,'=',round(float(p),3),'; mean error',e,'=',round(float(e),3))
    memo.clear(); p,e=greedy(('AB','BC','AC'),2,T); print(' one at a time from the three differences: exact with chance',p)
    memo.clear(); p,e=greedy(tuple(REC),3,T+[rst(0)]); print(' reset of A allowed, down to three: exact with chance',p)

def floor(acts,B):
    tab=[[f(x)[i]^f(x)[j] for f in acts for i,j in TRI] for x in S3]; best=99
    # Relabel output symbols by first appearance. Each set partition occurs once.
    def partitions(prefix=(0,)):
        if len(prefix)==len(tab):
            yield prefix
            return
        for label in range(min(2**B,max(prefix)+2)):
            yield from partitions(prefix+(label,))
    for code in partitions():
        t=0
        for c in set(code):
            g=[tab[i] for i in range(8) if code[i]==c]; t+=sum(min(s,len(g)-s) for s in map(sum,zip(*g)))
        best=min(best,t)
    return F(best,8*len(tab[0]))
def part5():
    print('\nPART 5. Lowest possible error on the triangle, any encoder')
    print(' differences, one bit below the bound (B=1):',floor([same],1))
    print(' no action or reset A, equally often, one bit below the bound (B=2):',floor([same,rst(0)],2))
    print(' at the bound:',floor([same],2),floor([same,rst(0)],3))

def random_graph(rng,p):
    n=rng.randint(12,20); return n,[e for e in combinations(range(n),2) if rng.random()<p]
def v2_graph(rng,lo=12,hi=20):
    """Section 8.2: components of 2 to 5 switches, a random tree plus each other pair with chance 0.2; half the components allow one reset."""
    n=rng.randint(lo,hi)
    while True:
        sizes=[]
        while sum(sizes)<n: sizes.append(rng.randint(2,5))
        if sum(sizes)==n and len(sizes)>1: break
    names=list(range(n)); rng.shuffle(names); E=[]; C=[]
    for s in sizes:
        g,names=names[:s],names[s:]; T={(rng.randrange(k),k) for k in range(1,s)}
        E+=[tuple(sorted((g[i],g[j]))) for i,j in combinations(range(s),2) if (i,j) in T or rng.random()<.2]; C.append(g)
    R=[rng.choice(g) for g in rng.sample(C,len(C)//2)]
    return n,E,C,R
def part6():
    print('\nPART 6. The test in Section 8')
    rng=random.Random(11)
    print(' V1 design, 12-20 switches, every switch may be reset')
    for p in (.05,.12,.2):
        out=zero=N=0
        for _ in range(20000):
            n,E=random_graph(rng,p)
            if not E: continue
            C=components(n,E); w={i:k for k,g in enumerate(C) for i in g}; N+=1
            out+=w[rng.choice(E)[0]]!=w[rng.choice(E)[0]]; zero+=all(len(g)>1 for g in C)
        print(f'  edge chance {p}: follow-up outside the first question\'s component {out/N:.3f}; no saving over raw settings {zero/N:.3f}')
    for lo,hi,M in ((4,8,20000),(12,20,4000)):
        out=save=nn=raw=rawr=first=c_=e_=0
        for _ in range(M):
            n,E,C,R=v2_graph(rng,lo,hi); w={i:k for k,g in enumerate(C) for i in g}; r=len(R); s=len(C)-r
            assert sorted(map(sorted,C))==sorted(map(sorted,components(n,E))) and s>=1
            a,b=rng.choice(E),rng.choice(E); out+=w[a[0]]!=w[b[0]]; save+=s; nn+=n; c_+=len(C); e_+=len(E)
            # keep the opening question's component exactly, guess the rest
            first+=sum(w[e[0]]!=w[a[0]] for e in E)/len(E)/2
            # best set of raw settings with s of them dropped, found exactly component by component: a question touching a dropped switch is a coin toss
            cost=[0]+[99]*s                      # cost[k]: fewest questions touched when k switches have been dropped
            for g in C:
                inside=[e for e in E if e[0] in g]
                least=[min(sum(i in D or j in D for i,j in inside) for D in combinations(g,k)) for k in range(min(s,len(g))+1)]
                cost=[min(cost[k-m]+least[m] for m in range(min(k,len(g))+1)) for k in range(s+1)]
            raw+=cost[s]/len(E)/2
        print(f' V2 design, {lo}-{hi} switches: mean n {nn/M:.1f}, components {c_/M:.2f}, edges {e_/M:.1f}, bits saved over raw {save/M:.2f} ({save/nn:.3f} of n)')
        print(f'  follow-up outside the first question\'s component {out/M:.3f}; error before any action: root code 0, best subset of raw settings {raw/M:.3f}, opening only the first question\'s component {first/M:.3f}')
    # surprise reset with differences only: every question touching the reset switch becomes a coin toss
    t=N=0
    for _ in range(4000):
        n,E,C,R=v2_graph(rng); i=rng.randrange(n); t+=sum(i in e for e in E)/len(E)/2; N+=1/n
    print(f' surprise reset of a random switch, differences only: error {t/4000:.4f}; 1/n averages {N/4000:.4f}')

def part7():
    print('\nPART 7. True coverage of nominal 95% intervals for a mean, normal data')
    rng=random.Random(5)
    for k,t in ((10,2.262),(20,2.093)):
        boot=tt=0; M=3000
        for _ in range(M):
            x=[rng.gauss(0,1) for _ in range(k)]; m=sum(x)/k; s=sqrt(sum((v-m)**2 for v in x)/(k-1)/k); tt+=abs(m)<=t*s
            b=sorted(sum(rng.choices(x,k=k))/k for _ in range(500)); boot+=b[12]<=0<=b[487]
        print(f' {k} seeds: percentile bootstrap {boot/M:.3f}, t interval {tt/M:.3f}')


def horizon_forest(n,E,links,h):
    """An ordered forest. Each wave opens the incoming links of the previous frontier."""
    live={i for e in E for i in e}
    edges=list(E)
    for step in range(h):
        edges.extend((i,n if j==G else j) for i,j in links if i in live)
        live |= {j for i,j in links if i in live and j!=G}
    labels=list(range(n+1))
    tree=[]
    for i,j in edges:
        a,b=labels[i],labels[j]
        if a!=b:
            tree.append((i,j))
            labels=[a if k==b else k for k in labels]
    return tuple(tree)

def encode(x,tree):
    y=x+(0,)
    return tuple(y[i]^y[j] for i,j in tree)

def representative(n,tree,bits):
    """Fix ground first. Choose arbitrary zero roots elsewhere."""
    adj=[[] for _ in range(n+1)]
    for (i,j),b in zip(tree,bits):
        adj[i].append((j,b))
        adj[j].append((i,b))
    y={}
    for root in reversed(range(n+1)):
        if root in y: continue
        y[root]=0
        todo=[root]
        while todo:
            i=todo.pop()
            for j,b in adj[i]:
                if j not in y:
                    y[j]=y[i]^b
                    todo.append(j)
    return tuple(y[i] for i in range(n))

def partition(ids):
    m={}
    return tuple(m.setdefault(v,len(m)) for v in ids)

def horizons(n,E,L):
    """Compare equivalence relations, including the successor class from a decoded representative."""
    states=list(product(range(2),repeat=n))
    steps=[toggle(i) for i in range(n)]+[rst(i) if j==G else copy(i,j) for i,j in L]
    index={x:i for i,x in enumerate(states)}
    transitions=[[index[f(x)] for f in steps] for x in states]
    labels=partition(record(x,E) for x in states)
    sizes=[]
    for h in range(n+1):
        tree=horizon_forest(n,E,L,h)
        bits=[encode(x,tree) for x in states]
        assert partition(bits)==labels
        assert len(set(labels))==2**len(tree)
        sizes.append(len(tree))
        if h:
            assert tree[:len(prev)]==prev
            assert all(encode(x,prev)==b[:len(prev)] for x,b in zip(states,bits))
            for i,b in enumerate(bits):
                j=index[representative(n,tree,b)]
                assert all(previous[u]==previous[v] for u,v in zip(transitions[i],transitions[j]))
        prev,previous=tree,labels
        labels=partition((labels[i],tuple(labels[j] for j in row)) for i,row in enumerate(transitions))
    assert sizes[-1]==bits_by_ground(n,E,L)
    return sizes

def part8():
    print('\nPART 8. Bounded horizons. Complete partition and one-step successor checks')
    rng=random.Random(31)
    total=checks=0
    for n in range(1,6):
        pairs=list(combinations(range(n),2))
        links=[(i,j) for i in range(n) for j in [*range(n),G] if i!=j]
        if n<=3:
            cases=((E,L) for E in subsets(pairs) for L in subsets(links))
        else:
            cases=(([e for e in pairs if rng.random()<.22],[a for a in links if rng.random()<.23]) for _ in range(1000))
        k=0
        for E,L in cases:
            sizes=horizons(n,E,L)
            k+=1
            checks+=len(sizes)
        print(n,'switches:',k,'graphs with action lists')
        total+=k
    print(total,'cases and',checks,'horizon comparisons')
    E=[(0,1)];L=[(0,2),(2,3),(3,G)]
    sizes=horizons(4,E,L)
    print('AB with C to A, D to C and reset D:',sizes)
    assert sizes==[1,2,3,4,4]
    assert horizons(4,E,[(0,2),(2,3)])==[1,2,3,3,3]
    # Maximise number of fully correct histories by storing one representative per code.
    for h in range(4):
        tree=horizon_forest(4,E,L,h)
        for B in range(len(tree)+1):
            good=sum(not any(encode(x,tree)[B:]) for x in product(range(2),repeat=4))
            assert F(good,16)==F(2**B,2**len(tree))
    print('Uniform all-continuations score: all 14 chain budgets passed.')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions. Do not run with -O.')
    for run in (part1,part2,part3,part4,part5,part6,part7,part8): run()
    print('All assertions passed.')
