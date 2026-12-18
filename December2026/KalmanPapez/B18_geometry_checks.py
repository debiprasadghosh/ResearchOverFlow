"""Reproduce B18's finite examples. Requires Python 3 and NumPy. No model training."""
import numpy as np
def gram(D):
    J=np.eye(len(D))-np.ones_like(D)/len(D)
    return -0.5*J@(D**2)@J
def softmax(S):
    E=np.exp(S-np.max(S,axis=1,keepdims=True))
    return E/E.sum(axis=1,keepdims=True)
def main():
    X=np.array([[0,0],[1,0],[1,1],[0,1]],float)
    D=abs(X[:,None]-X).sum(axis=2)
    J=np.eye(4)-.25*np.ones((4,4))
    B=gram(D)
    print('Route distance matrix',D,sep='\n')
    print('Spectrum', np.linalg.eigvalsh(B))
    assert np.allclose(np.linalg.eigvalsh(B),[-1,0,2,2])
    for a in (.5,.75,1):
        print('Power',a,'eigenvalues',np.linalg.eigvalsh(gram(D**a)))
    assert np.allclose(gram(D**.5),(X-.5)@(X-.5).T)
    path=np.abs(np.subtract.outer(np.arange(4.),np.arange(4.)))
    print('Path spectrum',np.linalg.eigvalsh(gram(path)))
    E=np.linalg.norm(X[:,None]-X,axis=2)
    pairs=np.triu_indices(4,1)
    ratio=E[pairs]/D[pairs]
    assert np.isclose(ratio.max()/ratio.min(),np.sqrt(2))
    for tau in (.5,1.,2.):
        lam=1/tau
        Z=np.sqrt(2*lam)*(X-.5)
        assert np.allclose(softmax(Z@Z.T),softmax(-lam*D))
        S=-D**2/(2*tau); A=softmax(S)
        eig=np.linalg.eigvalsh(J@np.log(A)@J)
        L=S@J
        u,s,v=np.linalg.svd(L)
        Q=u[:,:3]*np.sqrt(s[:3]); K=v[:3].T*np.sqrt(s[:3])
        assert np.allclose(softmax(Q@K.T),A)
        assert np.allclose(eig,[-1/tau,0,2/tau,2/tau])
        # Symmetric, unmasked four-site optimum for tied dot products.
        a,b,c,_=A[0]; m=b+c
        candidate=np.array([(1-m)**2,m*(1-m),m**2,m*(1-m)])
        tied_logits=np.log((1-m)/m)*(-D)
        assert np.allclose(candidate,softmax(tied_logits)[0])
        print('tau',tau,'target',A[0],'best tied',candidate,'KL',A[0]@np.log(A[0]/candidate))
    # One matched topology, two different route costs
    for weights in ([1,1,1,1],[1,1,1,5]):
        M=np.full((4,4),np.inf);np.fill_diagonal(M,0)
        for i,w in enumerate(weights):M[i,(i+1)%4]=M[(i+1)%4,i]=w
        for k in range(4):M=np.minimum(M,M[:,[k]]+M[[k],:])
        print('weights',weights,'A-D',M[0,3],'spectrum',np.linalg.eigvalsh(gram(M)))
        if weights[-1]==5:assert np.allclose(M,path)
if __name__=='__main__':main()
