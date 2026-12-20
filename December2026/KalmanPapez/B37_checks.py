"""B37 final manuscript, selected independent checks. Python 3, NumPy and Matplotlib.
Run in a writable folder. These examples use no language model or biological data.
"""
from math import comb
import numpy as np
from fractions import Fraction as F, Fraction
def game(N,t):
    k=N.shape[1]
    return np.array([0. if not m else value(N[:,[j for j in range(k) if (m>>j)&1]],t) for m in range(1<<k)])
def value(a,t):
    z=a@np.linalg.lstsq(a,t,rcond=None)[0]
    return float(z@z)
def credit(v,k):
    return np.array([sum((v[m|1<<j]-v[m])/(k*comb(k-1,m.bit_count())) for m in range(1<<k) if not (m>>j)&1) for j in range(k)])
def experiment():
    rng=np.random.default_rng(3704)
    N=np.zeros((12,12))
    for j in (0,4,8):
        N[j:j+4,j:j+4]=np.eye(4)+.2*rng.normal(size=(4,4))
    t=rng.normal(size=12)
    v=game(N,t)
    blocks=[game(N[:,j:j+4],t) for j in (0,4,8)]
    joined=np.array([sum(g[(m>>(4*i))&15] for i,g in enumerate(blocks)) for m in range(4096)])
    a=credit(v,12);b=np.concatenate([credit(g,4) for g in blocks])
    print('Maximum coalition and credit discrepancies',max(abs(v-joined)),max(abs(a-b)))
    assert np.allclose(v,joined,atol=1e-11,rtol=0) and max(abs(a-b))<1e-11
    print('Unique nonempty subsets',4095,3*15)
    # Orthonormal Haar coordinates, drop the common third coordinate in the prefix.
    h=np.array([[1,0],[0,1],[1,1],[0,0]],float)
    z=np.array([1.,0.,0.,0.])
    print('Prefix and full credits',credit(game(h[:2],z[:2]),2),credit(game(h,z),2))
    assert np.allclose(credit(game(h,z),2),[7/12,1/12])
    assert np.allclose(credit(game(h[:2],z[:2]),2),[1,0])
    count=1
    for j in range(7):
        print('Layers and formal paths',2**j,count)
        count=count*(1+count)
    for w,f in [(87,82),(66,67),(41,42),(22,31),(15,24),(9,18),(3,14)]:
        r=[f-a for a in range(101) if min(w-a,f-a,100-w-f+a)>=0]
        assert (min(r),max(r))==(max(0,f-w),min(f,100-w))
        print('Window, FWEM, gross rescue bounds',w,f,min(r),max(r))
    for q in (F(1,5),F(4,5)):
        print('Schedule, A, B',q,q/5,F(3,25))
        assert (q/5>F(3,25))==(q>F(3,5))
    print('Kalman gain and increment ratios',F(1,3)/F(1,2),F(1,6)/F(1,2))
    for both in (1,0):
        print('Chronological credits',credit(np.array([0,1,0,both]),2))
    return N,a,b
def draw(N,a,b):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    fig,(l,r)=plt.subplots(1,2,figsize=(8,3.05),layout='constrained')
    cmap=LinearSegmentedColormap.from_list('ink',['#eff5f7','#05766f','#112f4c'])
    l.imshow(abs(N.T@N),cmap=cmap)
    for x in (3.5,7.5):
        l.axhline(x,color='white',lw=2);l.axvline(x,color='white',lw=2)
    l.set(xticks=[0,3,7,11],yticks=[0,3,7,11],xticklabels=[1,4,8,12],yticklabels=[1,4,8,12],title='A   Absolute inner products',xlabel='Item',ylabel='Item')
    r.bar(range(1,13),a,color='#046d68',label='Full enumeration')
    r.scatter(range(1,13),b,facecolor='white',edgecolor='#a0451c',lw=1.6,s=32,label='Three separate games',zorder=3)
    r.set(xticks=range(1,13),xlabel='Item',ylabel='Shapley credit',title='B   Identical allocations')
    r.legend(frameon=False,fontsize=8)
    for ax in (l,r):ax.spines[['right','top']].set_visible(False);ax.tick_params(labelsize=8)
    fig.savefig('B37_blocks.png',dpi=250)
if __name__=='__main__':draw(*experiment())

def additional_checks():
    """Sections 2-3. Compare direct projections, compressed values and prior-weighted surprise."""
    rng=np.random.default_rng(3717)
    worst=np.zeros(6)
    def residual(A,w):
        return w-A@np.linalg.lstsq(A,w,rcond=None)[0]
    for _ in range(300):
        M=rng.normal(size=(12,6));A=M[:,:3]
        w=rng.normal(size=12);T=rng.normal(size=(12,3));W=rng.normal(size=(12,4))
        g=rng.uniform(.1,2,3)
        assert np.linalg.norm(residual(M,w))<=np.linalg.norm(residual(A,w))+1e-10
        gap=max(abs(residual(A,w)-residual(A*g,w)))
        C=A@A.T+.5*np.eye(12);O=M[:,3:]
        u=np.linalg.solve(C,w)
        surprise=w@(u-np.linalg.solve(C+O@O.T,w))
        x=O.T@u
        correction=x@np.linalg.solve(np.eye(3)+O.T@np.linalg.solve(C,O),x)
        assert surprise>=-1e-10
        def score(h):
            B=A*h
            return w@np.linalg.solve(B@B.T+.5*np.eye(12),w)
        g2=g.copy();g2[1]+=1
        assert score(g2)<=score(g)+1e-10
        g[1]=0
        drop=(A*g)[:,[0,2]]
        omitted=w@np.linalg.solve(drop@drop.T+.5*np.eye(12),w)
        V=residual(M,W)
        mapped=A@rng.normal(size=(3,4))+V
        F=V.T@V;b=V.T@T
        errs=[gap,abs(surprise-correction),abs(omitted-score(g)),np.max(abs(residual(A,mapped)-V)),0.,0.]
        for s in range(1,16):
            J=[j for j in range(4) if (s>>j)&1]
            total=np.linalg.norm(residual(M,T))**2-np.linalg.norm(residual(np.c_[M,W[:,J]],T))**2
            projected=np.linalg.norm(T-residual(V[:,J],T))**2
            compact=np.sum(b[J]*np.linalg.solve(F[np.ix_(J,J)],b[J]))
            errs[4]=max(errs[4],abs(total-projected))
            errs[5]=max(errs[5],abs(total-compact))
        worst=np.maximum(worst,errs)
    assert worst.max()<1e-9
    print('Positive gain, prior gap, zero gain, address, projection and Gram errors',worst)
    for g,correct in [(0,4),(1,Fraction(8,3)),(2,Fraction(20,9))]:
        assert 2+1/(Fraction(g*g)+Fraction(1,2))==correct
if __name__=='__main__':
    additional_checks()
