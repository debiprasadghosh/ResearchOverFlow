"""Planning and Memory XXVI–XXX. Python 3.10+, NumPy. Run without -O.
Constructed attention and exact enumerations. No trained weights or timing claims.
"""
from itertools import product
from dataclasses import dataclass
import numpy as np

def attention(q, k, v, allowed):
    logits = q @ k.T / np.sqrt(q.shape[-1])
    if not allowed.any(axis=1).all():
        raise ValueError("unconnected query")
    logits = np.where(allowed, logits, -np.inf)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return (weights / weights.sum(axis=1, keepdims=True)) @ v

def gather(x, incidence):
    return attention(np.zeros((len(incidence),1)), np.zeros_like(x), x, incidence)

def factors():
    b = np.array([[1,1,0],[0,1,1]],bool)
    x = np.array([[1.],[3.],[7.]])
    f = gather(x,b)
    assert np.allclose(f.ravel(), [2,5])
    assert np.allclose(gather(f,b.T).ravel(),[2,3.5,5])
    # Min-sum message from equality factor to a, excluding a's own scores.
    inf=np.inf
    eq=np.array([[0,inf],[inf,0]])
    for costs in product(range(3),repeat=4):
        a,c=np.split(np.array(costs),2)
        belief=a+(eq+c).min(axis=1)
        assert belief.min()==min(a[i]+c[j]+eq[i,j] for i,j in product(range(2),repeat=2))
    print('XXVI: masked gathers and 81 min-sum instances passed')

@dataclass(frozen=True)
class Packet:
    epoch:int
    rule:int
    def __post_init__(self):
        if self.rule not in (-1,1): raise ValueError("bad rule")

def read(packet, epoch, cue, live):
    if not live: return 0
    if packet is None or packet.epoch != epoch: return None
    keys=np.array([[-1.],[1.]])
    out=attention(np.array([[cue]],float),keys,packet.rule*keys,np.ones((1,2),bool))
    return int(np.sign(out.item()))

def goal():
    for g,x,v in product([-1,1],[-1,1],[False,True]):
        assert read(Packet(1,g),1,x,v)==v*g*x
        assert read(Packet(1,g),2,x,v)==(None if v else 0)
    print("XXVII: 8 current and 8 outdated cases passed")

def control():
    # Softmax over keys -1,+1 reduces to tanh. Reverse derivative by hand.
    def loss(z): return .5*(np.tanh(z)-1)**2
    for z in np.linspace(-2,2,41):
        c=(np.tanh(z)-1)*(1-np.tanh(z)**2)
        h=1e-5
        assert abs((loss(z+h)-loss(z-h))/(2*h)-c)<1e-8
    for approx in [-.5,-1,-2,-3,1]:
        assert (.5*(-1-approx)**2 < .5)==(-2<approx<0)
    print("XXVIII: 41 derivative and 5 scalar step checks passed")

def cost():
    # Per 20 decisions, 16 local, 3 middle, 1 complete.
    base=(16*16+3*32+96)/20
    replay=(16*32+3*16)/20
    assert np.isclose(base,22.4) and replay==28
    print("XXIX: conditional costs",base,base+replay,"break-even replay fraction",(48-base)/replay)

def trace():
    packet=None
    outputs=[]
    queries=0
    for epoch,g,x,v in [(1,1,-1,1),(1,1,1,1),(2,-1,1,0),(2,-1,1,1),(2,-1,-1,1)]:
        a=read(packet,epoch,x,v)
        if a is None:
            packet=Packet(epoch,g)
            queries+=1
            a=read(packet,epoch,x,v)
        outputs.append(a)
    assert queries==2 and outputs==[-1,1,0,-1,1]
    print("XXX:",outputs,"installations",queries)

if __name__=='__main__':
    factors()
    goal()
    control()
    cost()
    trace()
