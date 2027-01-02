"""JEBRA042. Exact finite controller, Python 3.10+, standard library."""
from itertools import product
from fractions import Fraction as Q
from collections import Counter
S=(-1,1)
# dest, left source, right source, addend, readout
PROGRAM = [
 ('linear','m','u','zero','id'), ('pred','k','u','linear','id'),
 ('err','neg','pred','y','id'), ('gain','r','u','zero','id'),
 ('state','gain','err','m','id'), ('sq','t','t','zero','id'),
 ('effect','k','sq','state','id'), ('probe','effect','t','zero','id'),
 ('score','g','probe','zero','id'), ('dir','one','score','zero','sign'),
 ('allowed','permit','dir','zero','id'), ('action','t','allowed','zero','id'),
 ('net','d','q','fee','id'), ('save','net','one','zero','step'),
 ('change','neg','m','state','id'), ('memory','save','change','m','id')]
OUTPUT=('pred','err','state','probe','action','memory')
def cell(x,ins):
    dst,a,b,c,mode=ins
    v=x[a]*x[b]+x[c]
    v={'id':v,'sign':int(v>0)-int(v<0),'step':int(v>0)}[mode]
    assert dst not in x
    return {dst:v}
def plus(x,delta):
    # Sparse addition. Every previously unused work slot has value zero.
    assert not x.keys() & delta.keys()
    return x|delta
def nested(x,prog):
    # Returns only the increment for this subtree.
    if len(prog)==1:return cell(x,prog[0])
    h=len(prog)//2
    a=nested(x,prog[:h])
    b=nested(plus(x,a),prog[h:])
    return plus(a,b)
def run(inputs):
    x=dict(inputs,zero=0,one=1,neg=-1,fee=Q(-3,10))
    tree=plus(x,nested(x,PROGRAM))
    flat=x.copy()
    for ins in PROGRAM:flat=plus(flat,cell(flat,ins))
    assert tree==flat
    return tuple(tree[i] for i in OUTPUT)
def reference(m,u,k,y,r,t,g,permit,d,q):
    def model(s,a):return s*a+k*a**3
    pred=model(m,u)
    revised=min(S,key=lambda s:abs(y-model(s,u))) if r else m
    probe=model(revised,t)
    action=max((-t,t),key=lambda a:g*model(revised,a)) if permit else 0
    # Retention compares expected losses with and without an attempted write.
    loss_keep=d*int(revised!=m)
    loss_write=Q(3,10)+(1-q)*loss_keep
    memory=revised if loss_write<loss_keep else m
    return pred,y-pred,revised,probe,action,memory
if __name__=='__main__':
    counts=Counter()
    for m,u,k,z,r,t,g,permit,d,q in product(S,S,(-2,0,2),S,(0,1),
            (Q(1,2),Q(1)),S,(0,1),(Q(1,4),Q(1,2),Q(3,4)),(Q(1,2),Q(1))):
        # z generates the observation. It is never a controller input.
        x=dict(m=m,u=u,k=k,y=z*u+k*u**3,r=r,t=t,g=g,permit=permit,d=d,q=q)
        out=run(x)
        assert out==reference(**x)
        pred,err,state,probe,action,memory=out
        assert state==(z if r else m)
        counts['cases']+=1
        counts['revision']+=state!=m
        counts['memory change']+=memory!=m
        counts['hold']+=not permit
        counts['slope wrong']+=action!=permit*g*state*t
        counts['skip revision wrong']+=reference(**dict(x,r=0))[4]!=action
        counts['always write target wrong']+=state!=memory
        counts['never write target wrong']+=m!=memory
        counts['both wrong']+=(action!=permit*g*state*t and reference(**dict(x,r=0))[4]!=action)
        counts['hold with change']+=not permit and memory!=m
        if memory!=m:
            failed=run(dict(x,m=m))
            assert failed[0]==pred
        # Feed the target forward on a successful-write branch.
        later=run(dict(x,m=memory))
        assert later[0]==memory*u+k*u**3
        counts['next prediction changed']+=later[0]!=pred
    assert counts['cases']==2304 and counts['hold']==1152
    assert counts['revision']==576 and counts['memory change']==288
    assert counts['hold with change']==144 and counts['both wrong']==0
    assert counts['slope wrong']==counts['skip revision wrong']==192
    assert counts['next prediction changed']==counts['always write target wrong']==counts['never write target wrong']==288
    print(counts)
    print('All comparisons passed.')
