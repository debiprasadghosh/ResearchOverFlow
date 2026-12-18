"""B23 finite examples. Python 3 + NumPy. No measurements or fitted parameters."""
from itertools import combinations
from math import comb
import numpy as np

def games(P,H,R,y):
    # y denotes the innovation relative to the fixed predicted mean.
    B=P@H.T
    S=H@B+R
    m=len(y)
    n=len(P)
    V={}
    for k in range(m+1):
        for t in combinations(range(m),k):
            a=list(t)
            M=S[np.ix_(a,a)]
            h=B[:,a]
            T=np.linalg.solve(M,h.T)
            d=T.T@y[a]
            U=h@T
            Q=float(y[a]@np.linalg.solve(M,y[a]))
            I=(np.linalg.slogdet(P)[1]-np.linalg.slogdet(P-U)[1])/2
            L=-(np.linalg.slogdet(M)[1]+Q)/2  # common normalising constants cancel
            V[frozenset(a)]=(Q,d,U,I,L)
    N=frozenset(range(m))
    phi=[]
    for i in range(m):
        row=[0.,np.zeros(n),np.zeros((n,n)),0.,0.]
        for C in V:
            if i in C: continue
            a=sorted(C)
            beta=np.linalg.solve(S[np.ix_(a,a)],S[a,i])
            var=S[i,i]-S[i,a]@beta
            z=(y[i]-beta@y[a])/np.sqrt(var)
            g=(B[:,i]-B[:,a]@beta)/np.sqrt(var)
            delta=[v-u for v,u in zip(V[C|{i}],V[C])]
            for got,want in zip(delta,[z*z,g*z,np.outer(g,g)]):
                assert np.allclose(got,want)
            for j in range(len(row)):
                row[j]+=delta[j]/(m*comb(m-1,len(a)))
        Q,d,U,I,L=row
        assert np.linalg.eigvalsh(Q*U-np.outer(d,d)).min()>-1e-9
        assert min(Q,I)>-1e-9
        phi.append(row)
    for j,v in enumerate(V[N]):
        assert np.allclose(sum(row[j] for row in phi),v)
    return V[N],phi

def show(t):
    return np.round(np.hstack([np.ravel(x) for x in t]),6)

def main():
    P=np.eye(1);H=np.ones((2,1));R=np.eye(2)
    for y in map(np.array,([1.,1.],[1.,-1.],[0.,1.],[3.,0.])):
        allv,ph=games(P,H,R,y)
        print('innovation',y,'[Q, d, U, I, L]',show(allv),[show(t) for t in ph])
        T=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.)
        rot,rph=games(P,T@H,T@R@T.T,T@y)
        assert np.allclose(show(rot),show(allv))
        if y[1]==-1:
            assert np.allclose([t[0] for t in rph],[0,2])
    alt,bph=games(P,H,np.diag([9.,1.]),y)
    e=np.array([b[4]-a[4] for a,b in zip(ph,bph)])
    p=1/(1+9*np.exp(-e.sum()))
    means=np.array([allv[1][0],alt[1][0]])
    variances=1-np.array([allv[2][0,0],alt[2][0,0]])
    w=np.array([1-p,p]);mu=w@means
    print('log evidence shares',e,'sum',sum(e),'alternative probability',p)
    print('mixture mean and variance',mu,w@(variances+(means-mu)**2))
    # Binary verification result for channel 1, positive rate .9 vs .1.
    for odds_factor in [9,1/9]:
        r=p*odds_factor/(1-p+p*odds_factor)
        print('verification odds multiplier',odds_factor,'p',r,'mean',np.array([1-r,r])@means)
    rng=np.random.default_rng(23)
    for m in range(2,7):
        for trial in range(4):
            A=rng.normal(size=(3,3));P=A@A.T+np.eye(3)
            B=rng.normal(size=(m,m));R=B@B.T+np.eye(m)
            H=rng.normal(size=(m,3));y=rng.normal(size=m)
            games(P,H,R,y)
    print('Correlated-noise and conservation checks completed.')

def verification_example():
    p=1/(1+9*np.exp(-(.5*(6-18/19-np.log(19/3)))))
    for t in [.9,.5]:
        pos=t*p+(1-t)*(1-p)
        ppos=t*p/pos
        pneg=(1-t)*p/(1-pos)
        gain=(1-3/19)**2*pos*(1-pos)*(ppos-pneg)**2
        print('Test accuracy, positive probability and expected MSE reduction', t,pos,gain)

def coupled_step(y, accuracies, cost, flag=None, shortlist=1):
    """Section 8: two instruments and a shared scalar state of prior N(0,1).
    accuracies[i] = P(positive|model 1) = P(negative|model 0).
    flag is the selected diagnostic result, not an original observation.
    """
    H=np.ones((2,1)); P=np.eye(1); y=np.asarray(y,float)
    base,shares=games(P,H,np.eye(2),y)
    alt,_=games(P,H,np.diag([9.,1.]),y)
    p=np.exp(-np.logaddexp(0.,np.log(9.)+base[4]-alt[4]))
    mu=np.array([base[1].item(),alt[1].item()])
    var=1-np.array([base[2].item(),alt[2].item()])
    eligible=sorted(range(2),key=lambda i:-shares[i][0])[:shortlist]
    best=None; value=0.
    for i in eligible:
        t=accuracies[i]
        q=p*t+(1-p)*(1-t)
        if q<=0 or q>=1: continue
        pos=p*t/q; neg=p*(1-t)/(1-q)
        gain=q*(1-q)*((pos-neg)*(mu[1]-mu[0]))**2
        if gain-cost>value:
            best=i; value=gain-cost; posterior=(neg,pos)
    if flag is not None:
        if best is None: raise ValueError('No diagnostic selected')
        p=posterior[int(flag)]
    w=np.array([1-p,p]); mean=w@mu
    return best,float(value),float(mean),float(w@(var+(mu-mean)**2))

if __name__=='__main__':
    main()
    verification_example()
    for flag,expected in [(None,.700414),(True,.298953),(False,.951318)]:
        a=coupled_step([3,0],[.9,.5],.05,flag)
        print('channel index, net gain, current mean, variance',a)
        assert a[0]==0 and np.isclose(a[2],expected)
    assert coupled_step([3,0],[.9,.5],.12)[0] is None
    assert coupled_step([3,0],[.5,.9],.05)[0] is None
    assert coupled_step([3,0],[.5,.9],.05,shortlist=2)[0]==1
