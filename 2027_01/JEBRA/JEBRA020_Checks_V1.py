"""JEBRA020. Exact one-query comparisons. Python 3.10+, standard library."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from itertools import product
P=[F(i,10) for i in range(1,10)]
Q=[F(i,10) for i in range(5,11)]
C=[F(1,20),F(1,4),F(1,2),F(1)]
def values(m,d,p,q):
    a,b=m+d,m-d
    h=p*a+(1-p)*b
    hp=p*q*a+(1-p)*(1-q)*b
    hn=p*(1-q)*a+(1-p)*q*b
    assert hp+hn==h
    gross=max(0,hp)+max(0,hn)-max(0,h)
    perfect=p*max(0,a)+(1-p)*max(0,b)-max(0,h)
    assert 0<=gross<=perfect
    assert gross==(abs(hp)+abs(hn)-abs(h))/2
    assert (gross>0)==(hp*hn<0)
    return gross,perfect
def direct(m,d,p,q,L):
    # Rows contain (cue, probability, action A, action B).
    rows=[]
    for v,s in product((-1,1),repeat=2):
        w=(p if v==1 else 1-p)*(q if v==s else 1-q)
        rows.append((s,w,L*s+m+d*v,L*s))
    def payoff(policy):
        return sum(w*(a if policy[s==1] else b) for s,w,a,b in rows)
    return max(payoff(z) for z in product((0,1),repeat=2))-max(payoff((i,i)) for i in (0,1))
def main():
    tally=Counter()
    rules=defaultdict(Counter)
    hidden=defaultdict(list)
    for m,d,p,q in product(range(6),range(1,5),P,Q):
        gross,perfect=values(m,d,p,q)
        assert direct(m,d,p,q,1)==direct(m,d,p,q,1000)==gross
        for c in C:
            net=gross-c
            tally['total']+=1
            tally['reversal']+=m<d
            tally['tie boundary']+=m==d
            tally['strictly fixed']+=m>d
            tally['informative for action']+=gross>0
            tally['indifferent']+=net==0
            tally['profitable']+=net>0
            hidden[m,d,p,c].append(net)
            for name,ask in [('skip',False),('always',True),('reversal',m<d),('perfect bound',perfect>c),('exact',net>0)]:
                row=rules[name]
                row['ask']+=ask
                row['bad']+=ask and net<0
                row['missed']+=not ask and net>0
                row['loss']+=max(net,0)-(net if ask else 0)
    for nets in hidden.values():
        ask=sum(nets)>0
        for net in nets:
            row=rules['hidden q']
            row['ask']+=ask
            row['bad']+=ask and net<0
            row['missed']+=not ask and net>0
            row['loss']+=max(net,0)-(net if ask else 0)
    print(tally)
    for name,row in rules.items():
        print(name,dict(row),'mean regret',round(float(row['loss']/tally['total']),6))
    for q in (F(1,2),F(3,5),F(2,3),F(3,4),F(9,10),F(1)):
        g,_=values(1,3,F(1,2),q)
        assert g==max(0,3*q-2)
        print('station example',q,g,g-F(1,4))
    # Two cues, useless separately, valuable jointly.
    for k in (0,1):
        for sign in (-1,1):
            assert sum(u*v for u,v in product((-1,1),repeat=2) if (u,v)[k]==sign)==0
    assert F(sum(max(0,u*v) for u,v in product((-1,1),repeat=2)),4)-2*F(1,10)==F(3,10)
    print('All checks passed.')
if __name__=='__main__':main()
