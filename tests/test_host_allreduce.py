"""HostAllReduce against NCCL on two GPUs: bitwise equality (eager and CUDA-graph replays with changing inputs) and
latency at decode and prefill sizes. Run in the vLLM environment:
  CUDA_VISIBLE_DEVICES=0,1 python test_host_allreduce.py"""
import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROWS = [1, 4, 16, 32, 64, 448, 2048]


def run(rank):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT='29544')
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=2, device_id=torch.device('cuda', rank))
    cpu = dist.new_group(backend='gloo')
    from vllm_exl3.host_allreduce import HostAllReduce
    har = HostAllReduce(cpu, rank, torch.device('cuda', rank))
    rows = har.calibrate(lambda t: dist.all_reduce(t.clone()))
    if rank == 0:
        print('calibration (host/nccl us):', '  '.join(f'{b >> 10}K {h:.0f}/{o:.0f}' for b, h, o in rows),
              '-> limit', har.limit >> 10, 'KiB', flush=True)
    har.limit = har.SLOT   # test correctness at every size
    ok = True

    # Eager: mixed sizes in a fixed order, many rounds (exercises the parity and counter logic)
    g = torch.Generator(device='cuda').manual_seed(1234 + rank)
    for it in range(300):
        rows = ROWS[it % len(ROWS)]
        x = torch.randn(rows, 5120, device='cuda', dtype=torch.half, generator=g)
        ref = x.clone()
        dist.all_reduce(ref)
        y = har(x)
        if not torch.equal(y, ref):
            ok = False
            print(f'rank {rank} eager mismatch at it {it} rows {rows}: {(y.float() - ref.float()).abs().max().item()}')
            break

    # CUDA graph: 64 all-reduces chained through different sizes, replayed with fresh inputs
    xs = [torch.zeros(r, 5120, device='cuda', dtype=torch.half) for r in (1, 4, 32, 64)]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for x in xs:
            har(x)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [har(x) for _ in range(16) for x in xs]
    for rep in range(50):
        for x in xs:
            x.copy_(torch.randn(x.shape, device='cuda', dtype=torch.half, generator=g))
        refs = [x.clone() for x in xs]
        for r in refs:
            dist.all_reduce(r)
        graph.replay()
        torch.cuda.synchronize()
        for i, o in enumerate(outs):
            if not torch.equal(o, refs[i % len(xs)]):
                ok = False
                print(f'rank {rank} graph mismatch at replay {rep}, output {i}')
                break
        if not ok:
            break

    # Latency: back-to-back calls
    lat = []
    for rows in ROWS:
        x = torch.randn(rows, 5120, device='cuda', dtype=torch.half, generator=g)
        n = 500 if rows <= 64 else 50
        for fn, name in ((lambda: har(x), 'host'), (lambda: dist.all_reduce(x.clone()), 'nccl')):
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            dist.barrier()
            t = time.perf_counter()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            lat.append((rows, name, (time.perf_counter() - t) / n * 1e6))
    flags = torch.tensor([int(ok)], device='cuda')
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    if rank == 0:
        for rows in ROWS:
            h = next(us for r, n, us in lat if r == rows and n == 'host')
            c = next(us for r, n, us in lat if r == rows and n == 'nccl')
            print(f'{rows:5d} rows: host {h:7.0f} us   nccl {c:7.0f} us   ({c / h:.1f}x)')
        print('HOST ALLREDUCE OK' if flags.item() else 'HOST ALLREDUCE MISMATCH')
    dist.destroy_process_group()


if __name__ == '__main__':
    mp.spawn(run, nprocs=2)
