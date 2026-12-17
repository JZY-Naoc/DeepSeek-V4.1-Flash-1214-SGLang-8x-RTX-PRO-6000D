import json,csv,math,sys,statistics as s
from pathlib import Path
P=Path
def read(p):return [json.loads(x)for x in P(p).read_text().splitlines()if x.endswith('}')]if P(p).exists()else []
def save(p,v):
 if v:
  with open(p,'w')as f:
   w=csv.DictWriter(f,list(v[0]));w.writeheader();w.writerows(v)
def med(v):return s.median(v)
def get(t):
 data={}
 for c in (1,4,8):
  a=[r for v in read(t+'-think32.jsonl')if v['c']==c and v['task']=='short'for r in v['rows']]
  b=[v for v in read(t+'/steady.jsonl')if v['c']==c]
  d=[v for v in read(t+'/T1.jsonl')if v['c']==c]
  data[c]=(a,b,d)
 return data
def flat(z):return [r for v in z for r in v['rows']]
def facts(t):
 return read(t+'-single.jsonl'),flat(read(t+'/detail.jsonl')),flat(read(t+'/dynamics.jsonl'))
def eq(a,b):assert len(a)==len(b)and [v['sha']for v in a]==[v['sha']for v in b]
base=get('reference');single,qa,dyn=facts('reference')
perf=[];rating=[];coverage=[]
medk=lambda z,k:med([v[k]for v in z])
for t in sys.argv[1:]:
 if not P(t+'/finished').exists():continue
 vs,q,r=facts(t)
 assert [v['request_sha']for v in vs]==[v['request_sha']for v in single] and len(vs)==16
 eq(q,qa);eq(r,dyn)
 assert len(q)==160 and len(r)==16
 pair=[v['rate']/u['rate']for u,v in zip(single,vs)]
 score=20*med(pair)
 total=vs+q+r
 for c,(a,b,d)in get(t).items():
  A,B,D=base[c]
  assert [v['request_sha']for v in a]==[v['request_sha']for v in A] and len(a)==c*2
  eq(flat(b),flat(B));eq(flat(d),flat(D))
  assert len(d)==len(b)==2 and all(v['n']==512 for v in flat(b))
  total+=a+flat(b)+flat(d)
  short=medk(a,'rate');steady=medk(b,'tps');long=medk(d,'tps')
  latency=medk(a,'first');body=med([v['bodyfirst']or v['total'] for v in a])
  ratios=[short/medk(A,'rate'),steady/medk(B,'tps'),long/medk(D,'tps')]
  score+=sum(x*y for x,y in zip(ratios, [5,10,10]if c==1 else [3.5,4.5,4.5]))
  # Bound influence of noisy wall-time distributions on small samples.
  cap=lambda v:max(.8,min(v,1.2))
  score+= (3*cap(medk(A,'first')/latency)+7*cap(med([v['bodyfirst']or v['total']for v in A])/body))/3
  perf.append(dict(tag=t,c=c,short=round(short,2),first=round(latency,3),body=round(body,3),steady512=round(steady,2),long1024=round(long,2),aggregate1024=round(medk(d,'agg'),2),advance=round(medk(d,'accepted'),4),step_ms=round(med([x['accepted']/x['tps']*1000 for x in d]),3),advance512=round(medk(b,'accepted'),4),step512_ms=round(med([x['accepted']/x['tps']*1000 for x in b]),3)))
 assert all(v['first']and(v.get('nt')or v.get('thinking'))for v in total)
 # Do not penalize the deliberately budget-limited throughput probes for length.
 def quality(t,q,r):
  short=[v for a,b,d in get(t).values()for v in a]
  return sum(v['correct']for v in q),sum(v['finish']=='stop' for v in q+r+short)
 n,end=quality(t,q,r);n0,end0=quality('reference',qa,dyn)
 score+=15*n/n0+5*end/end0
 rating.append(dict(tag=t,score=round(score,2),qa=n,dynamic=sum(bool(v['correct'])for v in r),completed=end,paired=round((med(pair)-1)*100,2),wins=sum(v>1 for v in pair),single16=round(medk(vs,'rate'),2),requests=len(total),reasoning=sum(bool(v['first'])for v in total)))
 print(t,list(rating[-1].values())[1:8],[(v['steady512'],v['long1024'])for v in perf[-3:]])
save('speed.csv',perf);save('rating.csv',sorted(rating,key=lambda z:-z['score']))
