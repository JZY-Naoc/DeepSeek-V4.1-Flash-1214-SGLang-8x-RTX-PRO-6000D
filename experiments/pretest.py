"""One process per GPU, same task and matching CUDA Graph replay for each transport."""
from pathlib import Path
import torch,torch.distributed as dist
import statistics as st, os,sys,json,time,datetime
def main():
 tag=sys.argv[1]; rank=int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank)
 dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=150),device_id=torch.device('cuda',rank))
 g=dist.group.WORLD
 cpu=dist.new_group(backend='gloo',timeout=datetime.timedelta(seconds=220))
 assert dist.get_world_size()==8
 def say(*a):
    if rank==0:print(*a,flush=True)
 say('NCCL',torch.cuda.nccl.version(),'mode',tag)
 rows=(1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,64,80,96,128,160)
 ws=ag=None
 stream=torch.cuda.Stream()
 def timing(fn,n):
    for _ in range(15):fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        for _ in range(n):fn()
    times=[]
    t,u=(torch.cuda.Event(enable_timing=True)for _ in range(2))
    for cycle in range(23):
        t.record();graph.replay();u.record();u.synchronize()
        if cycle>=5:times.append(t.elapsed_time(u)*1000/n)
    scores=torch.tensor(times,dtype=torch.float32,device='cuda')
    dist.all_reduce(scores,op=dist.ReduceOp.MAX)
    v=sorted(scores.cpu().tolist())
    return round(st.median(v),3),round(v[16],3)
 with torch.cuda.stream(stream):
    if tag.startswith('ipc'):
        from flashinfer.comm.pcie_ipc_ar import PcieIpcAllReduceWorkspace
        from flashinfer.comm.pcie_ipc_collectives.all_gather import PcieIpcAllGatherWorkspace
        ws=PcieIpcAllReduceWorkspace(group=g,max_numel=160*5120,dtype=torch.bfloat16,tune_batches=rows,tune_cache=str(Path('shm','ipc-tactics.json').resolve()))
        ws.tune([5120],dtype=torch.bfloat16,tune_group=cpu)
    import night_ipc
    from dataclasses import replace
    night_ipc.mod()
    torch.manual_seed(77+rank);tot=0
    for m in [1,5,8,16,20,32,40,80,160]:
       shared=torch.randn(m,5120,device='cuda',dtype=torch.bfloat16)
       routed=torch.randn_like(shared)
       cfg0=ws.tuned_launch_config(shared)
       for variant in [0,3]:
        cfg=type(cfg0)(blocks=cfg0.blocks,threads=cfg0.threads,variant=type(cfg0.variant)(variant))
        for alpha in (1.,1.5):
            def before():
                return ws.all_reduce(torch.add(shared,routed,alpha=alpha),config=cfg)
            def fused():
                return night_ipc.apply(ws,shared,routed,alpha,cfg)
            for j in range(5):
                shared.normal_();routed.normal_()
                shared[0,:32]=0;routed[0,:32]=0
                if j==1:routed[:,128:512]=0
                if j==2:shared[:,:32]=-0.
                a=before();b=fused()
                bad=(a.view(torch.int16)!=b.view(torch.int16)).sum()
                dist.all_reduce(bad)
                if int(bad):raise RuntimeError(m,variant,alpha,int(bad))
                tot+=8*a.numel()
            if alpha==1 and m in (5,8,16,32,40):
                pair=[]
                for fn in (before,fused,fused,before):
                    dist.barrier(group=cpu)
                    pair.append(timing(fn,24)[0])
                say(json.dumps(dict(m=m,variant=variant,active=int(cfg0.variant),old=st.mean(pair[::3]),new=st.mean(pair[1:3]))))
    torch.cuda.synchronize();dist.barrier(group=cpu);ws.destroy()
 dist.destroy_process_group();say('bitwise ok',tot)
if __name__=='__main__':main()
