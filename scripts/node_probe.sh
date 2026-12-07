#!/usr/bin/env bash
# MFU debugging probe, run from a job script before training (configs/_cluster/*_probe.yaml): node, GPU and
# CPU/NUMA layout, scripts/gpu_probe.py on all the job's GPUs, then a sampler of GPU clocks/power and the
# busiest threads that runs until the job ends. Lines are prefixed (node_info:, gpu_probe:, gpu_sample:, ...)
# so they grep out of the slurm log. Best effort: nothing here can fail the job.

pre() { sed -u "s/^/$1: /"; }

{
  echo "host=$(hostname) job=${SLURM_JOB_ID:-} gpus_on_node=${SLURM_GPUS_ON_NODE:-} cpus_on_node=${SLURM_CPUS_ON_NODE:-} job_cpus_per_node=${SLURM_JOB_CPUS_PER_NODE:-}"
  echo "batch step: $(grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status | tr -s '\t\n' '  ')"
  # the training runs as `srun torchrun`, so its cpuset is the srun step's, not the batch step's
  echo "srun step: $(timeout 60 srun bash -c "grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status | tr -s '\t\n' '  '; echo nproc=\$(nproc)" 2>&1)"
  lscpu | grep -E '^(Architecture|Model name|CPU\(s\)|Thread|Core|Socket|NUMA|CPU max MHz)'
  command -v numactl >/dev/null && numactl -H | grep -E 'cpus|size|distances|^ *[0-9]+:' || echo "numactl: not installed"
  free -g | head -2
} 2>&1 | pre node_info

{
  nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,driver_version,pstate,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,power.limit,enforced.power.limit,power.max_limit,temperature.gpu,memory.total --format=csv
  nvidia-smi topo -m
  nvidia-smi -q -d PERFORMANCE,POWER | grep -vE '^\s*$'
} 2>&1 | pre gpu_info

env | grep -E '^(NCCL|CUDA|TORCH|PYTORCH|OMP|MKL|LD_LIBRARY_PATH|LD_PRELOAD|LOADEDMODULES|FI_|CXI|SLURM_CPU|SLURM_GPU|SLURM_JOB_GPUS|SLURM_TASKS|SLURM_NTASKS|CONDA_PREFIX|PIXI)' | sort | pre env

# NCCL INFO prints the transport per channel ("via P2P/..." / SHM / NET) and the detected topology
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,ENV timeout 600 \
  srun torchrun --standalone --nproc-per-node="${SLURM_GPUS_ON_NODE:-1}" scripts/gpu_probe.py 2>&1 | pre gpu_probe

reason=clocks_event_reasons.active
nvidia-smi --help-query-gpu 2>/dev/null | grep -q "$reason" || reason=clocks_throttle_reasons.active
(
  while sleep "${PROBE_SAMPLE_S:-30}"; do
    nvidia-smi --query-gpu=timestamp,index,pstate,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,$reason --format=csv,noheader 2>&1 | pre gpu_sample
    # per-thread CPU over 3 s: a training rank's main thread near 100% means a host-bound step
    if command -v top >/dev/null; then
      top -H -b -n 2 -d 3 -w 160 2>/dev/null | awk '/^top -/{n++} n==2' | sed -n '7,22p' | sed "s/^/$(date +%T) /" | pre cpu_threads
    fi
    # which CPU each rank's main thread is on (psr), to check against the GPU's NUMA node
    ps -eLo pid,tid,psr,pcpu,comm 2>/dev/null | awk '$1==$2 && $5 ~ /python|pt_main/' | sed "s/^/$(date +%T) /" | pre cpu_main
  done
) &
echo "sampler started, every ${PROBE_SAMPLE_S:-30} s" | pre node_info
