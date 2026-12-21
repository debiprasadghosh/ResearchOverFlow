"""Series C15. Python 3.10+. No dependencies. Run this file to verify.
Index scenarios from zero. Regions and prerequisites are integer bit masks.
A None outcome means permanent timeout. Fees/ticks are deterministic.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from random import Random

@dataclass(frozen=True)
class Test:
    outcomes: tuple  # integer labels or None, one per scenario
    fee: int = 1
    ticks: int = 1
    requires: int = 0  # all named tests must have succeeded in earlier rounds

def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit

def batches(menu, cap):
    for k in range(1, min(cap,len(menu))+1):
        yield from combinations(menu,k)

@dataclass
class Problem:
    w: tuple
    actions: tuple  # triples (region, fee, ticks)
    tests: tuple
    D: int
    cap: int = 1
    rounds: int | None = None
    worst: bool = False

    def __post_init__(self):
        self.n, self.m = len(self.w),len(self.tests)
        self.full = (1<<self.n)-1
        self.r = self.m if self.rounds is None else self.rounds
        self.providers = 0
        def nat(z):
            if type(z) is not int or z < 0:
                raise ValueError("expected nonnegative integer")
        for z in (self.D,self.r,self.cap): nat(z)
        if not self.w or not self.cap: raise ValueError("empty problem or cap")
        for w in self.w:
            nat(w)
            if not w: raise ValueError("weights must be positive")
        for a,c,t in self.actions:
            for z in (a,c,t): nat(z)
            if a > self.full: raise ValueError("bad region")
        for test in self.tests:
            for z in (test.fee,test.ticks,test.requires): nat(z)
            if len(test.outcomes)!=self.n or test.requires >= 1<<self.m:
                raise ValueError("bad test")
            if any(v is not None and type(v) is not int for v in test.outcomes):
                raise ValueError("expected integer or None")
            self.providers |= test.requires

def compiler(p):
    """Return a memoised solve(S, unlocked_providers, ticks, rounds) function.
    Values are unnormalised in expected mode. Policy is a nested tuple.
    """
    @cache
    def visit(s,h,b,r):
        ids = list(indices(s))
        mass = 1 if p.worst else sum(p.w[i] for i in ids)
        best,policy = None,None
        for a,(mask,c,t) in enumerate(p.actions):
            if t<=b and s & mask == s and (best is None or mass*c<best):
                best,policy = mass*c,("act",a)
        if r==0 or best==0: return best,policy
        menu=[]
        for j,t in enumerate(p.tests):
            if t.ticks>b or t.requires & ~h: continue
            values={t.outcomes[i] for i in ids}
            if len(values)>1 or (p.providers & ~h & (1<<j) and None not in values):
                menu.append(j)
        for B in batches(menu,p.cap):
            fee=mass*sum(p.tests[j].fee for j in B)
            if best is not None and fee>=best: continue
            dt=max(p.tests[j].ticks for j in B)
            groups={}
            for i in ids:
                z=tuple(p.tests[j].outcomes[i] for j in B)
                groups[z]=groups.get(z,0) | (1<<i)
            branches={}
            costs=[]
            for z,child in groups.items():
                gains=sum(1<<j for j,v in zip(B,z) if v is not None)
                x,sub=visit(child,h | (gains & p.providers),b-dt,r-1)
                if x is None: break
                costs.append(x)
                branches[z]=sub
            else:
                value=fee+(max(costs) if p.worst else sum(costs))
                if best is None or value<best:
                    best,policy=value,("ask",B,branches)
        return best,policy
    return visit

def solve(p):
    visit=compiler(p)
    x,tree=visit(p.full,0,p.D,p.r)
    return (x if x is None or p.worst else Fraction(x,sum(p.w))),tree

def encode(problems, symbols):
    """Common context set, one Problem per late question. w = joint masses.
    Each row is one sender-visible context. No hidden replicas in this wrapper.
    Returns (fee, [(cell mask, list of trees in question order), ...]).
    """
    first=problems[0]
    if type(symbols) is not int or symbols<1 or any(
            p.n!=first.n or p.worst!=first.worst for p in problems):
        raise ValueError("invalid alphabet, dimensions or objectives")
    solvers=[compiler(p) for p in problems]
    combine=max if first.worst else sum
    @cache
    def cell(s):
        parts=[v(s,0,p.D,p.r) for v,p in zip(solvers,problems)]
        if any(x is None for x,_ in parts): return None,None
        return combine([x for x,_ in parts]),[t for _,t in parts]
    @cache
    def part(s,k):
        if not s: return 0,()
        if not k: return None,None
        anchor=s & -s
        rest=s ^ anchor
        u=rest
        best,result=None,None
        while True:
            g=u|anchor
            x,trees=cell(g)
            if x is not None:
                y,tail=part(s^g,k-1)
                if y is not None:
                    z=combine([x,y])
                    if best is None or z<best:
                        best,result=z,((g,trees),)+tail
            if not u or k==1: break
            u=(u-1)&rest
        return best,result
    x,result=part(first.full,min(symbols,first.n))
    return (x if x is None or first.worst else Fraction(x,sum(sum(p.w) for p in problems))),result

def oracle(p,ids):
    """Enumerate trees with full used/success histories. No memoisation or pruning."""
    def trees(rows,used,success,b,r):
        for mask,c,t in p.actions:
            if t<=b and all((mask>>i)&1 for i in rows):
                yield {i:c for i in rows}
        if r==0: return
        eligible=[j for j,t in enumerate(p.tests) if j not in used and t.ticks<=b
                  and set(indices(t.requires))<=success]
        for B in batches(eligible,p.cap):
            fee=sum(p.tests[j].fee for j in B)
            dt=max(p.tests[j].ticks for j in B)
            children={}
            for i in rows:
                reply=tuple(p.tests[j].outcomes[i] for j in B)
                children.setdefault(reply,[]).append(i)
            options=[]
            for reply,subset in children.items():
                ok={j for j,v in zip(B,reply) if v is not None}
                options.append(list(trees(subset,used|set(B),success|ok,b-dt,r-1)))
            for paths in product(*options):
                yield {i:v+fee for d in paths for i,v in d.items()}
    return min((max(v.values()) if p.worst else sum(p.w[i]*c for i,c in v.items())
                for v in trees(ids,set(),set(),p.D,p.r)),default=None)

def replay(p,tree,rows):
    costs=[]
    for i in rows:
        node=tree
        paid=time=ok=rounds=0
        seen=set()
        while node[0]=="ask":
            _,B,branches=node
            assert 0<len(B)<=p.cap and not seen.intersection(B)
            assert all(not (p.tests[j].requires & ~ok) for j in B)
            seen.update(B)
            paid+=sum(p.tests[j].fee for j in B)
            time+=max(p.tests[j].ticks for j in B)
            rounds+=1
            z=tuple(p.tests[j].outcomes[i] for j in B)
            ok |= sum(1<<j for j,v in zip(B,z) if v is not None)
            node=branches[z]
        mask,c,t=p.actions[node[1]]
        assert mask & (1<<i) and time+t<=p.D and rounds<=p.r
        costs.append(paid+c if p.worst else (paid+c)*p.w[i])
    return max(costs) if p.worst else sum(costs)

def check_encoder(ps):
    worst=ps[0].worst
    combine=max if worst else sum
    n=ps[0].n
    scale=1 if worst else sum(sum(p.w) for p in ps)
    vals=[]
    for labels in product(range(2),repeat=n):
        parts=[oracle(p,[i for i in range(n) if labels[i]==a]) for a in set(labels) for p in ps]
        if None not in parts: vals.append(combine(parts))
    x,cells=encode(ps,2)
    assert x==(Fraction(min(vals),scale) if vals else None)
    if x is not None:
        assert sorted(i for s,_ in cells for i in indices(s))==list(range(n))
        assert x*scale==combine([replay(p,t,list(indices(s))) for s,ts in cells for p,t in zip(ps,ts)])

def examples():
    def run(label,p,target):
        x,t=solve(p)
        d=1 if p.worst else sum(p.w)
        y=oracle(p,range(p.n))
        assert x==target and (None if x is None else x*d)==y
        if x is not None: assert replay(p,t,range(p.n))==y
        print(label,x)
    for cap in (1,2):
        run("parity cap "+str(cap),Problem((1,)*4,((9,0,0),(6,0,0)),
            (Test((0,0,1,1)),Test((0,1,0,1))),1,cap),None if cap==1 else 2)
    for d in (1,2):
        run("unlock D="+str(d), Problem((1,1),((1,0,0),(2,0,0)),
            (Test((1,1)),Test((0,1),requires=1)),d,2),None if d==1 else 2)
    for worst in (False,True):
        run("timeout worst="+str(worst),Problem((4,4,1,1),((5,0,0),(10,0,0),(15,6,1)),
            (Test((0,1,None,None)),),2,worst=worst),6 if worst else Fraction(11,5))
    for r in (1,2):
        run("rounds="+str(r),Problem((6,2,1,1),((3,0,0),(4,0,0),(8,0,0)),
            (Test((1,1,0,0)),Test((0,0,1,0))),2,2,r),2 if r==1 else Fraction(6,5))
    ps=[Problem((1,)*4,((a,0,0),(15-a,0,0)),(Test((0,0,1,1)),Test((0,1,0,1))),1)
        for a in (3,5)]
    for k,goal in enumerate((1,Fraction(1,2),Fraction(1,4),0),1):
        x,cells=encode(ps,k)
        assert x==goal
        print("symbols",k,x,[s for s,_ in cells])

def checks():
    rng=Random(1514)
    valid=0
    for _ in range(500):
        w=tuple(rng.randrange(1,6) for _ in range(3))
        tests=tuple(Test(tuple(rng.choice((0,1,2,None)) for _ in w),rng.randrange(3),
                         rng.randrange(3),rng.randrange(1<<j)) for j in range(3))
        d,cap,r=rng.randrange(4),rng.randrange(1,4),rng.randrange(1,4)
        acts=[tuple((rng.randrange(1,8),rng.randrange(5),rng.randrange(2))
                    for _ in range(3)) for _ in range(2)]
        for worst in (False,True):
            ps=[Problem(w,a,tests,d,cap,r,worst) for a in acts]
            p=ps[0]
            x,t=solve(p)
            y=oracle(p,range(3))
            assert (x if x is None or worst else x*sum(w))==y
            if x is not None:
                valid+=1
                assert replay(p,t,range(3))==y
            if _ < 30: check_encoder(ps)
    print("receiver checks",1000,"feasible",valid,"encoder checks",60)
if __name__=="__main__":
    examples()
    checks()

def regression_c14():
    """Optional. Requires the unmodified Series C14 solver in this directory."""
    from C14_solver import solve as baseline
    count=0
    for regions in product(range(1,8),repeat=3):
        for subset,d,mode in product(range(8),range(3),range(2)):
            w=(1,1,1) if mode==0 else (4,2,1)
            a=tuple((mask,i*mode,i//2*mode) for i,mask in enumerate(regions))
            q=[(1<<i,1+i*mode,1) for i in range(3) if subset & (1<<i)]
            tests=tuple(Test(tuple((mask>>i)&1 for i in range(3)),c,t) for mask,c,t in q)
            assert baseline(w,a,q,d)[0]==solve(Problem(w,a,tests,d))[0]
            count+=1
    print("C14 regression checks",count)
