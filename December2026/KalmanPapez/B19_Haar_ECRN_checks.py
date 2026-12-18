"""Finite constructions from B19. Run with Python 3 and NumPy. No training."""
import numpy as np

def haar(n):
    if n == 1:
        return np.ones((1, 1))
    return np.vstack((np.kron(haar(n//2), [1., 1.]),
                      np.kron(np.eye(n//2), [1., -1.]))) / np.sqrt(2.)

def distances(w, closed=False):
    a = np.full((4, 4), np.inf)
    np.fill_diagonal(a, 0)
    for i, c in enumerate((1, np.inf if closed else 1, 1, w)):
        j = (i+1) % 4
        a[i,j] = a[j,i] = c
    for k in range(4):
        a = np.minimum(a, a[:,[k]] + a[[k],:])
    return a

def softmax(s):
    a = np.exp(s - s.max(axis=1, keepdims=True))
    return a/a.sum(axis=1, keepdims=True)

def main():
    H = haar(16)
    assert np.allclose(H@H.T,np.eye(16))
    # Orthonormal contrasts on the ROOM index, independent of feature Haar.
    modes = np.array([[1,0,-1,0],[0,1,0,-1],[1,-1,1,-1]]).T / np.sqrt([2,2,4])
    J = np.eye(4)-np.ones((4,4))/4
    worlds = []
    for w in [1,5,np.inf]:
        D = distances(w)
        Z = np.zeros((4,16))
        Z[:,0] = np.arange(1,5)
        Z[:,1] = int(np.isfinite(w))
        Z[:,2] = w if np.isfinite(w) else 0
        Z[:,3] = 1 # ordinary corridor cost
        Z[:,4:8] = D
        Z[:,8:11] = modes
        X = Z@H
        assert np.allclose(X@H.T,Z)
        assert np.allclose(np.max(abs(D[:,None]-D),axis=2),D)
        worlds.append(Z)
        print('A-D edge',w,'shortest A-D',D[0,3],'after B-C closure',distances(w,True)[0,3])
    a,b,c = worlds
    assert np.array_equal(a[:,:2],b[:,:2]) and np.array_equal(b[:,4:8],c[:,4:8])
    assert distances(5,True)[1,2]==7 and np.isinf(distances(np.inf,True)[1,2])
    S = -distances(1)**2 / 2
    Q = modes * np.sqrt([2,2,1])
    K = Q * [1,1,-1]
    assert np.allclose(Q@K.T,S@J)
    assert np.allclose(softmax(Q@K.T),softmax(S))
    assert np.linalg.matrix_rank(S@J)==3
    print('Signed head probabilities',softmax(Q@K.T)[0])
    # Fixed-vector early exit and example of uncontrolled drift
    q=np.array([1.,.2])
    keys=np.array([[.9,-.3],[.6,.4]])
    errors=abs(q[1]*keys[:,1])
    coarse=q[0]*keys[:,0]
    assert coarse[0]-errors[0]>coarse[1]+errors[1]
    print('Intervals',np.stack((coarse-errors,coarse+errors),1),'full',keys@q)
    keys[0,0]-=.2
    assert (keys@q).argmax()==1
    n=np.array([16,8,4,2,1])
    width=np.array([64,256,512,1024,4096])
    for pairs in (np.ones(5,dtype=int),2**np.arange(5)):
        cost=n*pairs*width
        baseline=(n*pairs).sum()*4096
        print('Band work',cost,'total',cost.sum(),'full',baseline,'ratio',cost.sum()/baseline)
if __name__=='__main__':
    main()
