"""JEBRA047. Python 3.10+ and NumPy. Write the results CSV to stdout.
Exact probability sums over finite count distributions, evaluated in float64.
"""
import numpy as np
from math import comb
from fractions import Fraction as F
import sys,csv
Q,A,C=F(4,7),F(12,13),F(1,20)
def mismatch(q,b):return (1-q)*b+q*(1-b)
def channel(name,b,f):
    r=f*mismatch(Q,b);s=f*mismatch(A,b)
    repair=f*(1-Q)*b;harm=f*Q*(1-b)
    assert (35*r-39*s)/28==repair-harm==f*(b-Q)
    assert (84*r-52*s)/32==f*b and (39*s-7*r)/32==f*(1-b)
    agree=Q*(1-f+f*b)/(1-r)
    assert agree==(Q-harm)/(1-r)
    return name,b,f,r,s,repair,harm,agree
b0=F(9,10);b1=F(3,5)
r0=mismatch(Q,b0)/2
worlds=[channel('strong',b0,F(1,2)),channel('weak',b1,r0/mismatch(Q,b1)),
        channel('near',b0,F(3,20)),channel('copy',b0,F(0)),channel('fresh',b0,F(1))]
assert worlds[0][3]==worlds[1][3] and worlds[0][-1]!=worlds[1][-1]
def pmf(n,p):
    p=float(p)
    a=np.array([comb(n,i)*p**i*(1-p)**(n-i) for i in range(n+1)])
    assert abs(a.sum()-1)<1e-11
    return a
def study():
 for name,b,f,r,s,h,j,post in worlds:
    v=h-j
    for n in [10,25,50,100,200]:
        i=np.arange(n+1)
        w=np.outer(pmf(n,r),pmf(n,s))
        # net gross change in correct answers from following the second sign
        score=35*i[:,None]-39*i[None,:]
        buy=(5*score>7*n)
        assert abs((w*score).sum()/(28*n)-float(v))<1e-12
        rates={'two_strata':(w*buy).sum()}
        m=2*n
        # With labels, sample the number of mismatches and then the number
        # of repairs among them. All other mismatches are harms.
        verified=0.
        for z,pr in enumerate(pmf(m,r)):
            if pr:
                verified+=pr*pmf(z,h/r if r else 0)[20*(2*np.arange(z+1)-z)>m].sum()
        rates['verified']=verified
        # Verify only a random tenth of conflict pairs. The other pairs
        # contribute mismatch frequency. With no verified mismatches, defer.
        L=m//10
        sparse=0.
        for z,pr in enumerate(pmf(L,r)):
            if z and pr:
                joint=np.outer(pmf(z,h/r),pmf(m-L,r))
                use=20*(2*np.arange(z+1)[:,None]-z)*(z+np.arange(m-L+1)[None,:])>m*z
                sparse+=pr*joint[use].sum()
        rates['tenth_verified']=sparse
        # Assume b=.9 regardless of the true world, infer freshness from r.
        rates['assume_90']=sum(p for z,p in enumerate(pmf(m,r)) if F(z,m)*(b0-Q)>C*mismatch(Q,b0))
        rates.update(always=1.,never=0.,oracle=float(v>C))
        for method,rate in rates.items():
            net=float(v-C)*rate
            regret=max(0,float(v-C))-net
            assert regret>-1e-12
            yield [name,*map(float,(b,1-f,r,s,post,v,C)),m,method,rate,net,regret]
if __name__=='__main__':
    writer=csv.writer(sys.stdout)
    writer.writerow('world fresh_accuracy copy_rate conflict_mismatch agreement_mismatch posterior_if_match gross_value fee calibration_pairs method buy_probability net_gain_per_future_conflict regret'.split())
    writer.writerows(study())
