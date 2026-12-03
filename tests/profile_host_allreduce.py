"""Per-node GPU time of HostAllReduce at decode sizes inside a CUDA graph (how vLLM runs decode). Two GPUs."""
import os, time
import torch, torch.distributed as dist, torch.multiprocessing as mp

def run(rank):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT='29561')
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=2, device_id=torch.device('cuda', rank))
    cpu = dist.new_group(backend='gloo')
    from vllm_exl3.host_allreduce import HostAllReduce
    har = HostAllReduce(cpu, rank, torch.device('cuda', rank))
    for rows in (4, 12, 32):
        x = torch.randn(rows, 5120, device='cuda', dtype=torch.half)
        for _ in range(20): har(x)
        torch.cuda.synchronize(); dist.barrier()
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            har(x)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize(); dist.barrier()
        with torch.cuda.graph(g):
            ys = [har(x) for _ in range(100)]
        torch.cuda.synchronize(); dist.barrier()
        g.replay(); torch.cuda.synchronize(); dist.barrier()
        t = time.perf_counter()
        for _ in range(5): g.replay()
        torch.cuda.synchronize()
        per = (time.perf_counter() - t) / 500 * 1e6
        dist.barrier()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            g.replay(); torch.cuda.synchronize()
        dist.barrier()
        if rank == 0:
            ev = {}
            for e in prof.events():
                if e.device_type == torch.autograd.DeviceType.CUDA:
                    k = 'memcpy' if 'emcpy' in e.name else e.name.split('(')[0].split('<')[0]
                    ev.setdefault(k, []).append(e.device_time)
            parts = '  '.join(f'{k} {sum(v) / len(v):.1f}us x{len(v)}' for k, v in sorted(ev.items()))
            print(f'{rows:3d} rows ({rows * 10} KB): {per:.1f} us per all-reduce in graph | {parts}', flush=True)
    dist.destroy_process_group()

if __name__ == '__main__':
    mp.spawn(run, nprocs=2)
