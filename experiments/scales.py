import os, numpy as np, json, time, collections, concurrent.futures, pathlib
m=pathlib.Path(os.environ['MODEL_PATH'])
d=json.loads((m/'model.safetensors.index.json').read_bytes())['weight_map']
def header(f):
 n=int.from_bytes(f.read(8),'little')
 return n+8,json.loads(f.read(n))
def process(path):
 n=s=t=miss=0; hist=collections.Counter()
 with (m/path).open('rb')as f:
  offset,h=header(f)
  for k,v in sorted(h.items(),key=lambda p:p[1].get('data_offsets',[0])[0]):
   if '.experts.' not in k or not k.endswith('.scale'):continue
   assert v['dtype']=='F8_E8M0'
   a,b=v['data_offsets'];x=np.frombuffer(os.pread(f.fileno(),b-a,offset+a),'u1')
   lo=int(x.min());hi=int(x.max());hist[hi-lo+1]+=1
   if hi-lo<4:
    r=(x-lo).reshape(4,-1);p=r[0]|(r[1]<<2)|(r[2]<<4)|(r[3]<<6)
    y=np.concatenate([((p>>i)&3)+lo for i in (0,2,4,6)])
   elif hi-lo<16:
    r=(x-lo).reshape(2,-1);p=r[0]|(r[1]<<4);y=np.concatenate([(p&15)+lo,(p>>4)+lo])
   else:
    p=x.copy();y=p;miss+=1
   assert np.array_equal(y,x)
   s+=x.size;t+=p.size+2;n+=1
 return n,s,t,miss,hist
if __name__=='__main__':
 start=time.time();h=collections.Counter()
 with concurrent.futures.ThreadPoolExecutor(6)as ex:
  a=list(ex.map(process,sorted({p for k,p in d.items() if '.experts.' in k and k.endswith('.scale')})))
 for r in a:h.update(r[-1])
 print(json.dumps(dict(zip(['tensors','bytes','packed','fallback'],map(sum,zip(*(r[:4]for r in a)))),span=h,elapsed=time.time()-start,verified=True)))

