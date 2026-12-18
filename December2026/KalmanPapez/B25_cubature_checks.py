"""B25. Deterministic moment tests. Python 3 + NumPy. No neural data."""
from math import factorial as fact
import numpy as np

def gauss(m):
    z,w=np.polynomial.legendre.leggauss(m)
    return (z+1)/2,w/2

def rings(p,w,n=6,angle=0):
    theta=angle+np.arange(n)*2*np.pi/n
    z=np.sqrt(p)[:,None]*np.exp(1j*theta)
    return z.flatten(),np.repeat(np.array(w)/n,n)

def centred(angle=0):
    z,w=rings([2/3],[.75],angle=angle)
    return np.r_[0,z],np.r_[.25,w]

def disk(a,b):
    if a%2 or b%2: return 0.
    j,k=a//2,b//2
    return fact(a)*fact(b)/(4**(j+k)*fact(j)*fact(k)*fact(j+k+1))

def error(z,w,d):
    return max(abs(w@(z.real**a*z.imag**(d-a))-disk(a,d-a)) for a in range(d+1))

def gap(p):
    u=p*(1-p)
    return 32*u-136*u**2

def main():
    for name,(z,w),degree in [('square',rings(*gauss(1),4),3),
        ('hexagon',rings(*gauss(1)),3),('centre + six',centred(),5),
        ('two rings',rings(*gauss(2)),5),('three rings',rings(*gauss(3)),5),
        ('two octagons',rings(*gauss(2),8),7)]:
        errors=[error(z,w,d) for d in range(degree+2)]
        assert max(errors[:-1])<1e-12 and errors[-1]>1e-6
        print(name,'degree',degree,'next degree max error',errors[-1],
              'r^4',w@abs(z)**4,'sixth harmonic',w@(z**6).real)
    for m,target in enumerate([-.5,14/9,.8],1):
        p,w=gauss(m)
        print('p',p,'r',np.sqrt(p),'weights',w,'gap',w@gap(p))
        np.testing.assert_allclose(w@gap(p),target)
    ang=np.deg2rad([0,15,30,45,60])
    for a in ang:
        z,w=centred(a)
        np.testing.assert_allclose(w@(z**6).real,2/9*np.cos(6*a),atol=1e-12)
    z,w=centred()
    print('centre + six gap',w@gap(abs(z)**2))
    for alpha in [0,.2,.5]:
        j=1+alpha*z.real
        print('weighted mean x',w@(j*z.real)/(w@j))
        np.testing.assert_allclose(w@(j*z.real),alpha/4,atol=1e-12)
if __name__=='__main__':
    main()
