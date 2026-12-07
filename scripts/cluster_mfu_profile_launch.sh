#!/usr/bin/env bash
# Cluster MFU profile (2026-12-03): why feature_compare2 on helios gets ~12% MFU against ~28% for h12 on lem.
# 200 steps each with timers_ms + kernel profile (kprof_us/kprof_op/kprof_cpu) on a 2-file FineWeb copy;
# scripts/node_probe.sh runs first (probe lines in the slurm log). W&B tag cluster_mfu_profile. Each line pastes alone.
# "Failed to get job ID from sbatch output" can be false (slow sbatch): check squeue before resubmitting.
# Don't edit this checkout while run_exp runs from it: its git checkout -f restore reverts the edit.
# ws1 = one GPU, no NCCL (per-GPU compute + host cost); mb16 = feature_compare2's micro batch.
# helios: QoS now (starts at once, 1 GPU per user, so these run one after another). The packed runs need no pr3: env from
# a linux-aarch64 pack in scratch/pixi_packs (PIXI_PACK_PLATFORM=linux-aarch64 scripts/pixi_pack_env.sh on login01),
# FineWeb-edu from scratch/fineweb_edu_stage. _nofsdp = no FSDP2, _once = fsdp2.reshard_once_per_step, _mod = ML-bundle.
# nano.yaml defaults reshard_once_per_step to true since 2026-12-03; the baselines here pin it to false.
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_packed_ws1_mb16
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_packed_ws1_mb16_once
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_packed_ws1_mb64
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_packed_ws1_mb16_nofsdp
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_packed_ws1_mb16_mod
# slow steps every 12 loader batches = tokenizer bursts in the loader workers; _tokcap runs with the thread cap (2026-12-04)
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_packed_ws1_mb64_tokcap
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws2_mb16_tokcap
# feature_compare2's shape (4 GH200s), normal QoS: submitted 2026-12-03 as 27301289 / 27301293, estimated start ~2026-12-12
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_packed_ws4_mb16
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_packed_ws4_mb16_once
# helios with the pixi env and data on pr3 (as production); pr3 hung imports for 10+ min on 2026-12-03
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_profile_ws1_mb16
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_profile_ws1_mb32
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_profile_ws1_mb64
# entropy h100 (preempts lukaskoz_h100 jobs)
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws2_mb32
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws1_mb16
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws1_mb16_once
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws1_mb16_nofsdp
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws1_mb32
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws2_mb16
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws2_mb16_once
# lem (the 2-GPU micro-32 reference is run hmslgydj)
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_lem_profile_ws4_mb16
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_lem_profile_ws4_mb16_once
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_lem_profile_ws1_mb16
# spare shapes, not run: h12_helios_profile_ws4_mb16 (feature_compare2's shape with pr3; the packed ws4 pair replaces it),
# h12_helios_profile_ws2_mb32, h12_helios_profile_ws4_mb32
