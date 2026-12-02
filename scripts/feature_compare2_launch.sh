#!/usr/bin/env bash
# feature_compare2 (2026-12-02): h12 baseline + 11 feature runs, model input 1024, train seed 2026, one 2-GPU job each.
# Run from the repo root once the input-1024 change has landed; every line also pastes on its own.
# "Failed to get job ID from sbatch output" can be false (slow sbatch): check squeue on lem before resubmitting.
pixi run python run_exp.py --config-path configs/jm --config-name h12_chinchilla
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_token_superposition
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_moe_muon
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_moe_auxfree
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_moe
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_output_gate
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_muon
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_muon_clip
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_document_masking
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_loop_isoparam
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_no_rope
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_loop
