"""Python 3 + NumPy. Exact, balanced, half-weighted ECRN with tied weights."""
import numpy as np
rng=np.random.default_rng(6)
n,d,k=8,12,3
U,V=[rng.normal(size=(d,k))*.2 for _ in range(2)]
W=rng.normal(size=(k,k))*.25
x,g=rng.normal(size=(2,d))
e=rng.normal(size=(n,k))*.3
C=V.T@U
def forward(i,n,x):
    if n==1:
        s=V.T@x
        y=np.tanh(W@s+e[i])
        h=1-y*y
        A=h[:,None]*W
        return x+U@y,(A,s,h)
    y,L=forward(i,n//2,x)
    z,R=forward(i+n//2,n//2,y)
    A,B=L[0],R[0]
    return (y+z)/2,(A+(B+B@C@A)/2,L,R)
def dense(t,n,a):
    if n==1:
        A,s,h=t
        return a+V@(A.T@(U.T@a)),np.outer(h*(U.T@a),s)
    _,L,R=t
    b,Q=dense(R,n//2,a/2)
    c,P=dense(L,n//2,a/2+b)
    return c,P+Q
def parallel(t,n,q):
    if n==1:
        _,s,h=t
        return np.outer(h*q,s)
    _,L,R=t
    return parallel(L,n//2,q+C.T@(R[0].T@q)/2)+parallel(R,n//2,q/2)
y,t=forward(0,n,x)
a,G=dense(t,n,g)
b=g+V@(t[0].T@(U.T@g))
D=parallel(t,n,U.T@g)
def loss():return g@forward(0,n,x)[0]
fd=np.zeros_like(W)
for j in np.ndindex(W.shape):
    v=W[j];W[j]=v+1e-5;p=loss();W[j]=v-1e-5;m=loss();W[j]=v
    fd[j]=(p-m)/2e-5
for label,z,tol in [('input',a-b,1e-12),('tied weight',D-G,1e-12),('central difference',D-fd,1e-8)]:
    err=np.max(abs(z));print(label,err);assert err<tol
