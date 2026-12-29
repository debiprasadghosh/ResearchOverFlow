"""Papers X–XII. Run with Python 3 and NumPy. Synthetic CPU checks only."""
import numpy as np
rng = np.random.default_rng(29)
errors = {}
def check(name, a, b, tol=1e-10):
    e=float(np.max(np.abs(np.asarray(a)-b)))
    errors[name]=max(e,errors.get(name,0))
    if not e <= tol: raise ArithmeticError((name,e))

def state(s,v):
    m=s.max()
    z=np.exp(s-m)
    return z@v/z.sum(),m+np.log(z.sum())

def merge(a,b):
    x,l=a
    y,r=b
    logz=np.logaddexp(l,r)
    g=np.exp(r-logz)
    return x+g*(y-x),logz

def tree(states):
    if len(states)==1: return states[0]
    mid=len(states)//2
    return merge(tree(states[:mid]),tree(states[mid:]))

for trial in range(200):
    s=rng.normal(size=32)*3
    v=rng.normal(size=(32,5))
    blocks=[state(s[j:j+4],v[j:j+4]) for j in range(0,32,4)]
    rng.shuffle(blocks)
    out,lz=tree(blocks)
    ref,z=state(s,v)
    check('tree output',out,ref)
    check('log mass',lz,z)
    check('common shift',state(s+1000,v)[0],ref)
    x,l=blocks[0]; y,r=blocks[1]
    o,t=merge((x,l),(y,r))
    g=np.exp(r-t)
    dx,dy,lam=rng.normal(size=(3,5))
    dl,dr,beta=rng.normal(size=3)
    do=(1-g)*dx+g*dy+g*(1-g)*(dr-dl)*(y-x)
    dt=(1-g)*dl+g*dr
    c=g*(1-g)*(lam@(y-x))
    lhs=lam@do+beta*dt
    rhs=(1-g)*(lam@dx)+g*(lam@dy)+((1-g)*beta-c)*dl+(g*beta+c)*dr
    check('adjoint',lhs,rhs)
    def loss(h):
        a,b=merge((x+h*dx,l+h*dl),(y+h*dy,r+h*dr))
        return lam@a+beta*b
    h=1e-5
    check('finite difference',(loss(h)-loss(-h))/(2*h),lhs,1e-7)
    ob,lb=state(s[:4],v[:4])
    p=np.exp(lb-z)
    deleted=state(s[4:],v[4:])[0]
    check('deletion',deleted,ref+p*(ref-ob)/(1-p))
    if np.linalg.norm(deleted-ref)>2*p*np.linalg.norm(v,axis=1).max()+1e-10:
        raise ArithmeticError('pruning bound')
    k=rng.normal(size=(6,3))
    idx=np.r_[np.arange(6),rng.integers(0,6,26)]
    q=rng.normal(size=3)
    grouped=np.zeros((6,5)); np.add.at(grouped,idx,v)
    counts=np.bincount(idx)
    check('dictionary',state(k[idx]@q,v)[0],state(k@q+np.log(counts),grouped/counts[:,None])[0])

def adaptive(k,v,q,eps):
    # Eight equal pages. Radius is the largest exact key departure from each page mean.
    K=k.reshape(8,-1,k.shape[1])
    means=K.mean(axis=1)
    rad=np.linalg.norm(K-means[:,None,:],axis=2).max(axis=1)
    logu=np.log(K.shape[1])+means@q+np.linalg.norm(q)*rad
    order=np.argsort(-logu)
    vmax=np.linalg.norm(v,axis=1).max()
    for j in range(1,9):
        ix=(order[:j,None]*K.shape[1]+np.arange(K.shape[1])).ravel()
        o,l=state(k[ix]@q,v[ix])
        rest=np.logaddexp.reduce(logu[order[j:]])
        bound=2*vmax*np.exp(rest-np.logaddexp(rest,l))
        if bound <= eps: return o,bound,j

for spread in [0.,2.,5.]:
    used=[]
    for _ in range(100):
        k=np.repeat(rng.normal(size=(8,3))*spread,8,axis=0)+.1*rng.normal(size=(64,3))
        v=rng.uniform(-1,1,(64,1))
        q=rng.normal(size=3)
        o,b,j=adaptive(k,v,q,.05)
        err=np.linalg.norm(state(k@q,v)[0]-o)
        if err>b+1e-10: raise ArithmeticError('adaptive bound')
        used.append(j)
    print('centre scale',spread,'mean pages read',np.mean(used))
for t in np.linspace(-4,4,101):
    check('Haar pair',state(np.array([t,-t]),np.array([1.,-1.]))[0],np.tanh(t))
print('Maximum absolute errors',errors)

p=np.array([.8,.15,.05])
u=np.array([1.,1.,10.])
o=p@u
d=p*(o-u)/(1-p)
for target in [1.45,2.125,2.2]:
    delta=(o-target)*d+d*d/2
    check('quadratic',delta,((o+d-target)**2-(o-target)**2)/2)
    print('Target',target,'loss changes',delta)
for _ in range(200):
    x,y,a,b=rng.normal(size=4)
    t=(x-y)/2
    approx=(a+b)/2
    exact=state(np.array([x,y]),np.array([a,b]))[0]
    check('signed Haar detail',exact,approx+np.tanh(t)*(a-b)/2)
print('Additional checks',errors['quadratic'],errors['signed Haar detail'])
