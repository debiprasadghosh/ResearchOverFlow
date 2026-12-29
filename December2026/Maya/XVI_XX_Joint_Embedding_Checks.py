"""Papers XVI–XX. Run with Python 3.10+ and NumPy. All examples are synthetic."""
from fractions import Fraction as F
from itertools import combinations
import numpy as np
names="WBG"
# XVI: rows are the +1 residual, -1 residual and calibrated body reference.
M=np.array([[1,1,1],[1,1,-1],[0,1,0]])
assert [np.linalg.matrix_rank(M[:i]) for i in (1,2,3)]==[1,2,3]
for i in range(3):
    v=5*np.eye(3)[i]
    np.testing.assert_allclose(np.linalg.solve(M,M@v),v)
# XVII: offsets from a 2 x 2 crossed design, after gain removal.
X=np.array([[1,0,1,0],[1,0,0,1],[0,1,1,0],[0,1,0,1]])
assert np.linalg.matrix_rank(X)==3
assert np.linalg.matrix_rank(np.vstack((X,[0,0,1,0])))==4
np.testing.assert_allclose(X[3],X[1]+X[2]-X[0])
# XVIII: mixture and optimal probe with symmetric misclassification.
for j in range(101):
    p=F(j,100)
    risk=lambda a:p*(5-a)**2+(1-p)*a*a
    assert risk(5*p)==25*p*(1-p)
    assert risk(5)-risk(0)==25*(1-2*p)
    assert risk(5)-risk(5*p)==25*(1-p)**2
# XIX: local derivatives and action model.
for t in np.linspace(-2,2,101):
    J=np.array([[1,t],[t*t,1]])
    d=np.array([2.,-1.]); l=np.array([-3.,.7])
    np.testing.assert_allclose(l@(J@d),(J.T@l)@d,atol=1e-12)
for g in [0,5]:
    h=-5/(1+g)
    assert abs(5+(1+g)*h)<1e-12
# XX: policies use observed signals only. All outputs are exact fractions.
def slope(i): return 6 if i=='G' else 1
def signals(i): return {'reverse':-5 if i=='G' else 5,'reference':5 if i=='B' else 0}
retention=dict(W=F(1),B=F(1,2),G=F(1,10))
def risks(tests):
    groups={}
    for i in names:
        groups.setdefault(tuple(signals(i)[t] for t in tests),[]).append(i)
    move=delay=F(0)
    for group in groups.values():
        h=-F(5*sum(map(slope,group)),sum(slope(i)**2 for i in group))
        for i in group: move+=(5+slope(i)*h)**2
        # Later target is a vector: only the true cause may persist.
        m={i:5*retention[i]/len(group) for i in group}
        delay+=25*sum(retention[i] for i in group)-len(group)*sum(x*x for x in m.values())
    return move/3,delay/3
for n in range(3):
    for probes in combinations(['reverse','reference'],n):
        a,b=risks(probes)
        print(probes,'motion',a,'delayed',b,'total',a+b,'with cost',a+b+n)
print('All analytic checks passed.')
for S in (np.eye(3),.5*np.eye(3)+.5*np.ones((3,3)),np.array([[1,0,0],[0,1,.5],[0,.5,1]])):
    c=np.array([-1,1,1])
    print('XVII source variance',c@S@c)
p=F(4,5);q=F(9,10)
a=p*q+(1-p)*(1-q)
v=25*p*(1-p)*q*(1-q)/(a*(1-a))
print('XVIII residual risk',v,float(v),'probe value',float(4-v))
for e in [.05,.1,.2,.4,.8]:
    print('XIX probe',e,'MSE bound',e**2+0.02/e**2)
print('XX adaptive cost',risks(('reverse','reference'))[1]+F(5,3))
assert risks(())==(F(625,57),F(59,6))
assert risks(('reverse',))==(0,F(193,24))
assert risks(('reference',))==(F(625,111),F(169,24))
assert risks(('reverse','reference'))==(0,F(17,6))
for first in ('reverse','reference'):
    groups={}
    for i in names: groups.setdefault(signals(i)[first],[]).append(i)
    n=sum(F(len(g),3)*(1+(len(g)>1)) for g in groups.values())
    assert n==F(5,3) and n+F(17,6)==F(9,2)
assert v==F(900,481)
assert F(625,111)/(F(193,24)-F(169,24))==F(625,111)
print('All policy checks passed.')
