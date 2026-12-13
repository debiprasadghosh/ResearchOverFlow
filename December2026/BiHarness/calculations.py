"""Recreate the illustrative tables in Memory for Physical AI LXXXVII–XCVIII.
Python 3, standard library only. All inputs are constructed examples.
Run python calculations.py to write Tables.csv in the working directory.
"""
from math import log2, sqrt
from itertools import product
import csv
T={}
# A = anomic prototype, U = unimpaired comparison. Other labels abbreviated.
codes=['000','001','010','011','100','101','110','111','111']
T[87]=[('Recorded dimensions','Distinct codes','Minimum mistakes in 9 cases')]
for desc,arr in [('F, C, R',codes),('Add naming', [v+str(int(i==8)) for i,v in enumerate(codes)]),('Drop repetition',[v[:2] for v in codes])]:
 T[87].append((desc,len(set(arr)),len(arr)-len(set(arr))))
T[88]=[('Condition','Target / rival scores','Selection at 0.60 and 0.10')]
for name,t,r in [('Weak link',.49,.36),('Shared cue',.64,.55),('Distinct cue',.64,.38),('Rival capture',.49,.68)]:
 result=('Target' if t>r else 'Rival') if max(t,r)>=.60 and abs(t-r)>=.10 else 'Withhold'
 T[88].append((name,f'{t:.2f} / {r:.2f}',result))
T[89]=[('Names consistent with input','Exact recovery','Extra binary answers')]
for k in (1,2,3,5):T[89].append((k,f'{1/k:.1%}',(k-1).bit_length()))
T[90]=[('Dependence pattern','Correct use and name','Use without naming')]
for label,both in [('Minimum overlap',max(0,85+45-100)),('Independence',85*.45),('Maximum overlap',min(85,45))]:
 T[90].append((label,f'{both:g}%',f'{85-both:g}%'))
T[91]=[('Requested grade','Identified / 40','Names among identified')]
for a,b,c in [('Category',40,38),('Basic',36,30),('Specific',32,16)]:T[91].append((a,b,f'{c}/{b} = {c/b:.1%}'))
T[92]=[('Listeners’ alternatives','Cumulative bits','Bits per second')]
for k,t in [(16,0),(8,2),(2,5),(1,8)]:T[92].append((k,round(log2(16/k),2),f'{log2(16/k)/t:.2f}' if t else 'Undefined'))
T[93]=[('Source of change','Lead over rival','Smallest target-only boost')]
for a,b,c in [('Low strength',.42,.21),('Tight competition',.68,.66),('Both limits',.52,.51),('Already eligible',.72,.45)]:
 T[93].append((a,f'{b-c:.2f}',f'{max(0,.60-b,.15-(b-c)):.2f}'))
T[94]=[('Input','Spoken correct','Written correct')]
for a,b,c in [('Picture',12,24),('Touch',25,26),('Definition',23,25)]:T[94].append((a,f'{b}/30',f'{c}/30'))
T[95]=[('Context','Bengali / English','P(Bengali | concept)')]
for a,b,c in [('Unspecified',6,4),('Bengali requested',6*3,4),('English requested',6,4*3)]:T[95].append((a,f'{b} / {c}',f'{b/(b+c):.1%}'))
T[96]=[('Cells measured','Trials per cell','Nominal standard error')]
for m in (36,18,12,6):T[96].append((m,180//m,round(.5/sqrt(180//m),3)))
T[97]=[('Overlap with new item','Update norm','Collateral change')]
for r in (0,.6,.8,.99):
 T[97].append((r,f'{.2/sqrt(1-r*r):.3f}','0 by construction'))
T[98]=[('Probe','Before / 100','After / 100')]
for a,b,c in [('Recognition',94,93),('Comprehension',92,91),('Naming',90,40),('Action',88,86)]:T[98].append((a,b,c))
if __name__=='__main__':
 with open('Tables.csv','w',encoding='utf-8-sig',newline='') as f:
  out=csv.writer(f)
  for k,v in T.items():
   for row in v:out.writerow([k,*row])
