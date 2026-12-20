"""B37 V4 supplementary calculations. Python 3, NumPy and Matplotlib.
Run in a writable folder. These examples use no language model or biological data.
"""
from math import comb
import numpy as np
from fractions import Fraction as F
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
