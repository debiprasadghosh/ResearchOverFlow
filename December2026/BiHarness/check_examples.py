"""Independent checks of the illustrative arithmetic. No patient or training data."""
from math import log2, isclose
from itertools import product
def check():
    assert [2**(15-b) for b in (3,4,8)]==[4096,2048,128]
    assert -2*.5*log2(.5)==1
    assert [max(abs(b-8),abs(c-15)) for b,c in [(9,14),(12,18),(16,15)]]==[1,4,8]
    assert [(1-2*eta)**2 for eta in (.25,.50,1.25)]==[.25,0,2.25]
    assert [n*(32-12)-120 for n in (3,6,7)]==[-60,0,20]
    assert [round(.8**d,5) for d in (5,2,0)]==[.32768,.64,1]
    assert [(x+y,2*x+2*y,x) for x,y in [(1,2),(2,1)]]==[(3,6,1),(3,6,2)]
    for q,before,loss in [(.1,.82,.72),(.5,.90,.40),(.9,.98,.08)]:
        assert isclose(1-.2*(1-q),before) and isclose(before-q,loss)
    assert [log2(8/k)/t for k,t in [(1,6),(8,2),(1,3)]]==[.5,0,1]
    assert (8-4)-(4-8)==8
    assert [(90-n)-(95-r) for n,r in [(90,95),(50,90),(85,65)]]==[0,35,-25]
    assert [a-b for a,b in [(95,90),(85,55),(55,50)]]==[5,30,5]
    assert (80-50)-(60-50)==20
    assert [e+.5*b for e,b in [(60,20),(45,40),(40,80)]]==[70,65,80]
    assert (60-45)/(40-20)==.75 and (45-40)/(80-40)==.125
    assert len(list(product([0,1],repeat=3)))==8
if __name__=='__main__':
    check()
    print("Arithmetic checks passed.")
