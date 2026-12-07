"""Node probe for MFU debugging, one process per GPU: what limits a training step besides the model.

Per rank: CPU affinity against the GPU's NUMA node, host-side speed (pure Python, eager
kernel launch, a tiny module's forward+backward), bf16 GEMM TFLOP/s on all GPUs at once
(sustained, to catch power or clock caps), pinned H2D/D2H bandwidth. Rank 0: library
versions and paths, then NCCL time for the collectives one h12 FSDP2 micro-step issues
(all-gather of bf16 params twice, reduce-scatter of fp32 grads, per FSDP unit).

    torchrun --standalone --nproc-per-node=4 scripts/gpu_probe.py

Run by scripts/node_probe.sh inside a job; prints plain lines that the caller prefixes.
"""

import os
import platform
import socket
import subprocess
import time

import torch
import torch.distributed as dist

RANK = int(os.environ.get("RANK", 0))
LOCAL = int(os.environ.get("LOCAL_RANK", 0))
WS = int(os.environ.get("WORLD_SIZE", 1))
torch.cuda.set_device(LOCAL)
DEV = torch.device("cuda", LOCAL)

# h12 FSDP2 units (configs/_model/h_balanced): 12 blocks of 8.85M params, embedding and head 38.63M each.
BLOCK_PARAMS = 8_850_000
EMB_PARAMS = 50304 * 768
N_BLOCKS = 12


def say(msg):
    print(f"rank={RANK} {msg}", flush=True)


def ranges(ids):
    """[0,1,2,5] -> '0-2,5'"""
    ids = sorted(ids)
    out, start = [], None
    for i, x in enumerate(ids):
        if start is None:
            start = x
        if i + 1 == len(ids) or ids[i + 1] != x + 1:
            out.append(f"{start}-{x}" if x != start else f"{x}")
            start = None
    return ",".join(out)


def numa_cpus():
    nodes = {}
    base = "/sys/devices/system/node"
    for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        if name.startswith("node") and name[4:].isdigit():
            text = open(f"{base}/{name}/cpulist").read().strip()
            cpus = set()
            for part in filter(None, text.split(",")):
                lo, _, hi = part.partition("-")
                cpus.update(range(int(lo), int(hi or lo) + 1))
            nodes[int(name[4:])] = cpus
    return nodes


def gpu_numa_node():
    props = torch.cuda.get_device_properties(DEV)
    bus = getattr(props, "pci_bus_id", None)
    dom = getattr(props, "pci_domain_id", 0)
    devid = getattr(props, "pci_device_id", 0)
    if bus is None:
        return None, None
    pci = f"{dom:08x}:{bus:02x}:{devid:02x}.0"
    for cand in (pci, pci[4:]):
        path = f"/sys/bus/pci/devices/{cand}/numa_node"
        if os.path.exists(path):
            return pci, int(open(path).read())
    return pci, None


def affinity():
    allowed = os.sched_getaffinity(0)
    nodes = numa_cpus()
    per_node = {n: len(allowed & cpus) for n, cpus in nodes.items() if allowed & cpus}
    pci, node = gpu_numa_node()
    props = torch.cuda.get_device_properties(DEV)
    # /proc/self/stat field 39 is the CPU last run on; fields after "pid (comm)" start at 3
    cpu_now = open("/proc/self/stat").read().rsplit(")", 1)[1].split()[36]
    cpu_node = [n for n, cpus in nodes.items() if int(cpu_now) in cpus]
    say(
        f"affinity host={socket.gethostname()} cuda_visible={os.environ.get('CUDA_VISIBLE_DEVICES')} "
        f"gpu_uuid={getattr(props, 'uuid', '?')} gpu_pci={pci} gpu_numa_node={node} "
        f"allowed_cpus={ranges(allowed)} ({len(allowed)}) allowed_per_numa_node={per_node} "
        f"running_on_cpu={cpu_now} (numa node {cpu_node}) omp_threads={torch.get_num_threads()}"
    )


def host_speed():
    t0 = time.perf_counter()
    s = 0
    for i in range(3_000_000):
        s += i
    py_ns = (time.perf_counter() - t0) / 3_000_000 * 1e9

    x = torch.zeros(1, device=DEV)
    for _ in range(200):
        x.add_(1.0)
    torch.cuda.synchronize()
    n = 5000
    t0 = time.perf_counter()
    for _ in range(n):
        x.add_(1.0)
    launch_us = (time.perf_counter() - t0) / n * 1e6
    torch.cuda.synchronize()

    # 24 Linear layers on one row: GPU work is nil, so this is framework + launch cost per call
    net = torch.nn.Sequential(*[torch.nn.Linear(64, 64) for _ in range(24)]).to(DEV)
    inp = torch.randn(1, 64, device=DEV)
    for _ in range(20):
        net(inp).sum().backward()
    torch.cuda.synchronize()
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        net(inp).sum().backward()
    torch.cuda.synchronize()
    tiny_ms = (time.perf_counter() - t0) / n * 1e3
    say(
        f"host python_loop_ns_per_iter={py_ns:.1f} eager_launch_us={launch_us:.2f} "
        f"tiny_mlp24_fwd_bwd_ms={tiny_ms:.2f} cpu={platform.machine()}"
    )


def gemm():
    n = 8192
    a = torch.randn(n, n, device=DEV, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=DEV, dtype=torch.bfloat16)
    c = torch.empty(n, n, device=DEV, dtype=torch.bfloat16)
    for _ in range(10):
        torch.mm(a, b, out=c)
    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()
    if RANK == 0:
        # clocks and throttle reasons while every GPU is busy (mid-way through the chunks below)
        subprocess.Popen(
            "sleep 4; nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,power.draw,power.limit,"
            "temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader "
            "| sed 's/^/under_gemm_load: /'",
            shell=True,
        )
    # three ~3 s chunks: a drop between them means power or thermal throttling
    results = []
    for _ in range(3):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        iters = 0
        start.record()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 3.0:
            for _ in range(20):
                torch.mm(a, b, out=c)
            iters += 20
            torch.cuda.synchronize()
        end.record()
        torch.cuda.synchronize()
        results.append(2 * n**3 * iters / (start.elapsed_time(end) / 1e3) / 1e12)
    say(
        f"gemm bf16 {n}^3 TFLOP/s per 3s chunk (all GPUs busy): "
        + " ".join(f"{r:.0f}" for r in results)
    )
    del a, b, c


def h2d():
    nbytes = 512 * 2**20
    host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    devbuf = torch.empty(nbytes, dtype=torch.uint8, device=DEV)
    out = {}
    for name, fn in (
        ("h2d", lambda: devbuf.copy_(host, non_blocking=True)),
        ("d2h", lambda: host.copy_(devbuf, non_blocking=True)),
    ):
        fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(10):
            fn()
        end.record()
        torch.cuda.synchronize()
        out[name] = 10 * nbytes / (start.elapsed_time(end) / 1e3) / 1e9
    say(
        f"pinned_copy_GBps h2d={out['h2d']:.0f} d2h={out['d2h']:.0f} (all ranks at once)"
    )


def time_op(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def nccl():
    if WS == 1:
        say("nccl skipped: world size 1")
        return
    say(f"nccl version {'.'.join(map(str, torch.cuda.nccl.version()))}")

    def ag(numel, dtype):
        shard = torch.randn(numel // WS, device=DEV).to(dtype)
        full = torch.empty(shard.numel() * WS, device=DEV, dtype=dtype)
        ms = time_op(lambda: dist.all_gather_into_tensor(full, shard))
        return ms, full.numel() * full.element_size()

    def rs(numel, dtype):
        full = torch.randn(numel // WS * WS, device=DEV).to(dtype)
        shard = torch.empty(full.numel() // WS, device=DEV, dtype=dtype)
        ms = time_op(lambda: dist.reduce_scatter_tensor(shard, full))
        return ms, full.numel() * full.element_size()

    def ar(numel, dtype):
        buf = torch.randn(numel, device=DEV).to(dtype)
        ms = time_op(lambda: dist.all_reduce(buf))
        return ms, buf.numel() * buf.element_size()

    def report(name, ms, nbytes, factor):
        busbw = factor * (WS - 1) / WS * nbytes / (ms / 1e3) / 1e9
        if RANK == 0:
            say(
                f"nccl {name} {nbytes / 2**20:.0f}MiB {ms:.3f} ms busbw={busbw:.0f} GB/s"
            )
        return ms

    t = {}
    t["ag_block"] = report(
        "all_gather bf16 block", *ag(BLOCK_PARAMS, torch.bfloat16), 1
    )
    t["ag_emb"] = report("all_gather bf16 emb/head", *ag(EMB_PARAMS, torch.bfloat16), 1)
    t["rs_block"] = report(
        "reduce_scatter fp32 block", *rs(BLOCK_PARAMS, torch.float32), 1
    )
    t["rs_emb"] = report(
        "reduce_scatter fp32 emb/head", *rs(EMB_PARAMS, torch.float32), 1
    )
    report("all_gather bf16 large", *ag(256 * 2**20, torch.bfloat16), 1)
    report("all_reduce bf16 large", *ar(128 * 2**20, torch.bfloat16), 2)
    # FSDP2 per micro-step: params gathered in forward and again in backward (reshard_after_forward), grads reduce-scattered
    gather = 2 * (N_BLOCKS * t["ag_block"] + 2 * t["ag_emb"])
    scatter = N_BLOCKS * t["rs_block"] + 2 * t["rs_emb"]
    if RANK == 0:
        say(
            f"nccl h12 fsdp2 per micro-step if serialized: all_gather {gather:.1f} ms + "
            f"reduce_scatter {scatter:.1f} ms = {gather + scatter:.1f} ms (ws={WS})"
        )


def libs():
    seen = []
    for line in open("/proc/self/maps"):
        path = line.split()[-1]
        if any(
            k in path
            for k in (
                "libcublas",
                "libcudnn.so",
                "libnccl",
                "libcudart",
                "libnvrtc",
                "libcuda.so",
            )
        ):
            if path not in seen:
                seen.append(path)
    for path in seen:
        say(f"lib {path}")


def cudnn_version():
    # a module-loaded libcudnn ahead of torch's own fails torch's version check (helios ML-bundle, 2026-12-03)
    try:
        return torch.backends.cudnn.version()
    except RuntimeError as e:
        return f"ERROR({str(e)[:110]})"


def main():
    if WS > 1:
        dist.init_process_group("nccl", device_id=DEV)
    if RANK == 0:
        say(
            f"versions torch={torch.__version__} cuda={torch.version.cuda} cudnn={cudnn_version()} "
            f"gpu={torch.cuda.get_device_name(DEV)} cc={torch.cuda.get_device_capability(DEV)} ws={WS} "
            f"python={platform.python_version()}"
        )
    affinity()
    host_speed()
    gemm()
    h2d()
    nccl()
    if RANK == 0:
        libs()
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
