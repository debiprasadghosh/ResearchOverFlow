"""JEBRA046. Python 3.10+, NumPy 2.3.5. Run with stdout redirected to a CSV.
Frozen nested backbone and training routines adapted from JEBRA043 through JEBRA045 V1.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import csv,sys
S=(-1,1)
def data(ks,ts):
    x=[];y=[]
    for m,u,k,z,r,t,g,p,d,q in product(S,S,ks,S,(0,1),ts,S,(0,1),(.25,.5,.75),(.5,1)):
        obs=(z+k)*u
        s=z if r else m
        v=s*t+k*t**3
        assert v!=0 and (m+k)*u!=0
        a=int(p*g*np.sign(v))
        x.append([m,u,k/2,obs/3,2*r-1,4*t-3,g,2*p-1,4*d-2,4*q-3])
        y.append([(m+k)*u/3,s,v/3,s if d*q>.30 else m]+[float(a==i) for i in (-1,0,1)])
    return np.array(x),np.array(y)
def graph(kind):
    # Records are (operation, first input index, second input index).
    ops=[]
    def add(op,i,j=-1):
        ops.append((op,i,j));return len(ops)
    def rec(i,depth):
        if depth==0:return add('f',i)
        a=rec(i,depth-1)
        b=rec(a,depth-1)
        return add('+',a,b)
    rec(0,3)
    if kind=='flat':
        ops.clear();v=add('f',0)
        for _ in range(7):v=add('+',v,add('f',v))
    elif kind=='local':
        for k,(op,i,j) in enumerate(ops):
            if op=='f':recent=i
            else:ops[k]=(op,recent,j)
    else:assert kind=='nested'
    assert len(ops)==15
    return ops
def init(seed,w=48):
    rng=np.random.default_rng(seed)
    return [rng.normal(size=(10,w))/np.sqrt(10),np.zeros(w),
      rng.normal(size=(w,w))/np.sqrt(w),np.zeros(w),
      rng.normal(size=(w,7))/np.sqrt(w),np.zeros(7)]
C=2**-.5
def forward(P,ops,x):
    U,b,W,c,V,d=P
    h=[np.tanh(x@U+b)]
    for op,i,j in ops:
        h.append(np.tanh(h[i]@W+c) if op=='f' else C*(h[i]+h[j]))
    return h[-1]@V+d,h
def grad(P,ops,x,y,blind=False):
    pred,h=forward(P,ops,x)
    e=(pred-y)/len(x)
    if blind:
        n=len(x)//2
        e[:n,1:]=0;e[n:,0]=0;e*=2
    ds=[np.zeros_like(a) for a in h];ds[-1]=e@P[4].T
    w=np.zeros_like(P[2]);b=np.zeros_like(P[3])
    for k in reversed(range(len(ops))):
        op,i,j=ops[k];d=ds[k+1]
        if op=='f':
            z=d*(1-h[k+1]**2)
            w+=h[i].T@z;b+=z.sum(0);ds[i]+=z@P[2].T
        else:ds[i]+=C*d;ds[j]+=C*d
    z=ds[0]*(1-h[0]**2)
    return [x.T@z,z.sum(0),w,b,h[-1].T@e,e.sum(0)]
def verify():
    x,y=data((-2,0,2),(.5,1));x=x[::301];y=y[::301]
    for kind in ('nested','flat','local'):
        P=init(9,8);ops=graph(kind);G=grad(P,ops,x,y)
        rng=np.random.default_rng(4)
        def loss():return .5*((forward(P,ops,x)[0]-y)**2).sum()/len(x)
        for p,g in zip(P,G):
            v=rng.normal(size=p.shape);eps=1e-6
            p+=eps*v;a=loss();p-=2*eps*v;b=loss();p+=eps*v
            assert np.isclose((a-b)/(2*eps),(g*v).sum(),rtol=1e-5,atol=1e-7)
        X=np.vstack((x,x));X[:len(x),3:]=0
        Y=np.vstack((y,y))
        G=grad(P,ops,X,Y,True)
        def masked():
            z=forward(P,ops,X)[0]-Y
            return .5*((z[:len(x),0]**2).sum()+(z[len(x):,1:]**2).sum())/len(x)
        for p,g in zip(P,G):
            v=rng.normal(size=p.shape);eps=1e-6
            p+=eps*v;a=masked();p-=2*eps*v;b=masked();p+=eps*v
            assert np.isclose((a-b)/(2*eps),(g*v).sum(),rtol=1e-5,atol=1e-7)
def run(args):
    seed,kind,lr,protocol=args
    x,y=data((-2,0,2),(.5,1))
    rng=np.random.default_rng(1000+seed)
    idx=rng.permutation(len(x))
    A=x[idx[384:]],y[idx[384:]]
    test=x[idx[:384]],y[idx[:384]]
    transfer=data((-2,0,2),(.75,))
    x,y=data((-3,3),(.5,1));idx=rng.permutation(len(x))
    B=x[idx[256:]],y[idx[256:]]
    testB=x[idx[:256]],y[idx[:256]]
    P=init(seed);ops=graph(kind)
    m=[np.zeros_like(p) for p in P];v=[p.copy() for p in m]
    rows=[]
    for step in range(1,801):
        x,y=A if step<=800 else B
        idx=rng.integers(len(x),size=96)
        if protocol=='blind':
            # First pass gets only prior, command and known cubic coefficient.
            batch=x[idx];early=batch.copy();early[:,3:]=0
            joined=np.vstack((early,batch));target=np.vstack((y[idx],y[idx]))
            G=grad(P,ops,joined,target,True)
        else:G=grad(P,ops,x[idx],y[idx])
        for p,a,b,g in zip(P,m,v,G):
            a*=.9;a+=.1*g;b*=.999;b+=.001*g*g
            p-=lr*(a/(1-.9**step))/(np.sqrt(b/(1-.999**step))+1e-8)
    def inputs(pair):
        X,Y=pair
        out,H=forward(P,ops,X)
        allowed=X[:,7]>0
        goal=X[:,6]
        bit=np.where(out[:,2]>=0,1.,-1.)
        truth=np.sign(Y[:,2])
        target=Y[:,4:].argmax(1)-1
        assert np.array_equal(target,allowed*goal*truth)
        return H[-1],goal,bit,truth,allowed,target,out[:,4:].argmax(1)-1
    H,g,b,t,p,a,_=inputs(A)
    # Separate linear scores for direction. All use the same hard permission gate.
    coefs={}
    for key in ('hidden','both','probe'):
        D=design(key,H,g,b)
        coefs[key]=np.linalg.solve(D[p].T@D[p]+np.eye(D.shape[1]),D[p].T@a[p])
    X,Y=data(tuple(v for k in (.8,1.1,1.9,2.1,2.9,3.1,3.9,4.1) for v in (-k,k)),(.45,.55,.68,.8,.95,1.05))
    H,g,b,t,p,a,_=inputs((X,Y))
    j=g*b
    direct=np.where(design('hidden',H,g,b)@coefs['hidden']>=0,1,-1)
    m,u,k,y,r,step=X[:,0],X[:,1],2*X[:,2],3*X[:,3],X[:,4],(X[:,5]+3)/4
    z=np.rint(u*y-k)
    assert np.allclose(u*y-k,z)
    state=np.where(r>0,z,m)
    decoder=p*g*np.sign(state+k*step**2)
    assert np.array_equal(decoder,a)
    low=np.abs(k)*step**2<1
    route=np.where(low,direct,j)
    shared=p&(j==direct)&(j!=a)
    H2,g2,b2,*_=inputs((X.copy(),Y))
    replay=np.where(low,np.where(design('hidden',H2,g2,b2)@coefs['hidden']>=0,1,-1),g2*b2)
    assert np.array_equal(route,replay)
    for name,choice in [('boundary',route),('replay',replay),('decoder',decoder)]:
        rows.append(['audit',seed,lr,name,'','',p.sum(),shared.sum(),0,0,
                     (p&(choice==a)).sum()/p.sum(),0,0,0,0,(p&(choice==a)).sum()/p.sum()])
    # Reinterpret z in trusted rows as first sensor sign x. Marginalize
    # true hidden sign and second sensor analytically. Untrusted rows omitted.
    sel=p&(r>0)
    conflict=(m!=z)
    q=np.where(conflict,4/7,12/13) # P(true sign = x | m,x)
    W=np.where(conflict,.7,1.3)*sel/sel.sum()
    assert np.isclose(W.sum(),1)
    avg=lambda x:float(W@np.broadcast_to(x,W.shape).astype(float))
    base=np.where(low,q,1.)
    need=low&conflict
    dispute=low&(j!=direct)
    for copy in (0,.5,.9,1.):
        for cost in (0,.05,.15,.35):
            # When the new sign matches the first, stay. On mismatch, switch
            # only if the fresh reliability exceeds q. A copied sign never differs.
            gain=(1-copy)*np.maximum(.9-q,0)*low
            optimal=gain>cost
            policies=dict(never=0.,all=1.,low=low,dispute=dispute,
                matched=low*avg(need)/avg(low),conflict=need,optimal=optimal,
                matched_dispute=low*avg(dispute)/avg(low),overwrite=low)
            for name,ask in policies.items():
                switch=low&((.9>q)|(name=='overwrite'))
                fix=ask*switch*(1-copy)*(1-q)*.9
                harm=ask*switch*(1-copy)*q*.1
                ac=avg(base+fix-harm)
                net=ac-cost*avg(ask)
                if name=='optimal':assert np.isclose(net,avg(base+np.maximum(gain-cost,0)))
                rows.append(['noisy',seed,lr,name,copy,cost,sel.sum(),'',
                    avg(need),avg(need*(j==direct)),ac,avg(ask),avg(fix),avg(harm),cost*avg(ask),net])
    return rows
def design(key,H,g,b):
    direct=g[:,None]*H
    signal=(g*b)[:,None]
    return dict(hidden=direct,probe=signal,both=np.column_stack([direct,signal]))[key]
def check_channel():
    # Independent enumeration of hidden sign and observed signs for m = +1.
    for copy in (0,.5,.9,1.):
        for x in S:
            def mass(s,y):
                prior=.75 if s==1 else .25
                return prior*(.8 if x==s else .2)*(copy*(x==y)+(1-copy)*(.9 if y==s else .1))
            total=sum(mass(s,y) for s,y in product(S,S))
            after=sum(max(mass(s,y) for s in S) for y in S)/total
            before=max(sum(mass(s,y) for y in S) for s in S)/total
            assert np.isclose(before,4/7 if x==-1 else 12/13)
            assert np.isclose(after-before,(1-copy)*max(0,.9-before))

if __name__=='__main__':
    check_channel()
    verify()
    writer=csv.writer(sys.stdout)
    writer.writerow('phase seed lr policy copy cost n shared_errors useful_mass useful_agreement accuracy ask repaired harmed paid net'.split())
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(run,product(range(10),['nested'],[.001,.003],['blind'])):
            writer.writerows(rows)
