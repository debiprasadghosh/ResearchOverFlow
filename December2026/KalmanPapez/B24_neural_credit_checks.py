"""B24. Run with Python 3 and NumPy. Deterministic sums, no neural observations."""
from itertools import product, permutations
from math import factorial
import numpy as np
from numpy.testing import assert_allclose as check

def masks(n):
    return np.array(list(product((0,1),repeat=n)))

def truth(z,v):
    n=z.shape[1]
    game=dict(zip(map(tuple,z),v))
    ans=np.zeros(n)
    for perm in permutations(range(n)):
        a=[0]*n
        for i in perm:
            old=game[tuple(a)]
            a[i]=1
            ans[i]+=game[tuple(a)]-old
    return ans/factorial(n)

def moments(z,v,m=None,control=0):
    n=z.shape[1]; k=z.sum(1)
    if m:
        x,w=np.polynomial.legendre.leggauss(m)
        design=zip((x+1)/2,w/2)
    else:
        design=((j/n,1/(n-1)) for j in range(1,n))
    mean=np.zeros(n); second=0.
    for p,wt in design:
        prob=p**k*(1-p)**(n-k) if m else (k==round(n*p)).astype(float)
        prob/=prob.sum()
        y=(z-p)*(v-control*k)[:,None]/(p*(1-p))
        if m:
            y+=control
        else:
            y=(v[-1]-v[0])/n+(n-1)/n*y
            check(y[prob>0].sum(1),v[-1]-v[0],atol=1e-10)
        mean+=wt*(prob@y)
        second+=wt*prob@((y[:,0]-y[:,1])**2)
    return mean,np.sqrt(max(0,second-(mean[0]-mean[1])**2))

def main():
    z=masks(6); k=z.sum(1)
    v=10*k+np.array([0,0,4,-6,4,0,0])[k]*(z[:,0]-z[:,1])
    t=truth(z,v)
    print('B22 exact',t)
    for m,gap in [(1,-.5),(2,14/9),(3,.8),(None,.8)]:
        a,sd=moments(z,v,m,10)
        print('nodes',m,'gap',a[0]-a[1],'single draw SD',sd,'SE at 100',sd/10)
        check(a[0]-a[1],gap)
        if m in (3,None): check(a,t)
    for n in range(2,7):
        z=masks(n)
        for j in range(2**n):
            v=np.eye(2**n)[j]
            check(moments(z,v)[0],moments(z,v,(n+1)//2)[0],atol=1e-12)
    z=masks(4);v=z[:,:3].prod(1)
    a=moments(z,v,1)[0]
    print('triple, half rate, repaired',a,a+(1-a.sum())/4)
    check(moments(z,v,2)[0],truth(z,v),atol=1e-12)
    z=masks(2)
    S=np.eye(2)+np.ones((2,2))
    for nu in (np.array([0,1]),np.array([1,-1])):
        games=[]
        for row in z:
            i=np.flatnonzero(row)
            x=np.linalg.solve(S[np.ix_(i,i)],nu[i])
            games.append([nu[i]@x,x.sum()])
        for v in np.array(games).T:
            a=truth(z,v)
            check(moments(z,v,1)[0],a,atol=1e-12)
            check(moments(z,v)[0],a,atol=1e-12)
            print('B23',nu,'coalition values',v,'credits',a)
if __name__=='__main__':
    main()
