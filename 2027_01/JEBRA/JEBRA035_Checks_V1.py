"""JEBRA035. Python 3.10+, standard library. All distances scaled by 6."""
from itertools import product
from collections import Counter

def errors(y,x):
    return tuple(6*y[i]-(x[(i+1)%3]-x[i]) for i in range(3))

def bounds(y):
    s=sum(y)
    return (6*max(map(abs,y)),
            min(max(6*abs(a),3*abs(s-a)) for a in y),
            2*abs(s))

def direct(y):
    zero=(0,0,0)
    norm=lambda x:max(map(abs,errors(y,x)))
    one=min(norm(tuple(t if i==j else 0 for i in range(3)))
            for j in range(3) for t in range(-24,25,3))
    full=min(norm((0,b,c)) for b,c in product(range(-32,33,2),repeat=2))
    return norm(zero),one,full

if __name__=='__main__':
    stats=Counter()
    for y in product(range(-4,5),repeat=3):
        raw,one,floor=bounds(y)
        assert (raw,one,floor)==direct(y)
        assert raw>=one>=floor
        s=sum(y)
        x=(0,6*y[0]-2*s,2*s-6*y[2])
        assert errors(y,x)==(2*s,)*3
        assert sum(e*e for e in errors(y,x))==12*s*s
        stats['cases']+=1
        for label,v in [('raw',raw),('one',one),('floor',floor)]:
            stats[label+' pauses']+=v>6
            stats[label+' false pauses']+=v>6>=one
            stats[label+' missed pauses']+=v<=6<one
        stats['exact but late']+=s==0 and one>6
    print(stats)
    for y in [(4,-4,0),(2,2,-4),(3,-2,-1),(2,2,2),(1,1,1)]:
        print(y,'six times norms:',bounds(y))
    print('All checks passed.')
    assert stats['cases']==729 and stats['exact but late']==6
    for label,pauses,extra,missed,cost4 in [('raw',702,240,0,702),
                                          ('floor',330,0,132,858),
                                          ('one',462,0,0,462)]:
        assert stats[label+' pauses']==pauses
        assert stats[label+' false pauses']==extra
        assert stats[label+' missed pauses']==missed
        assert pauses+4*missed==cost4
        print(label,'total cost',cost4/4)
