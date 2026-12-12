#!/bin/bash
# waits for the trace run, then runs Step 3 probes and Step 4 (RL egos vs S2 v2 fluid partners)
cd /home/wjustin784/RL/final/experiments
while kill -0 1757560 2>/dev/null; do sleep 30; done
conda run --no-capture-output -n zsceval python probe_run.py --episodes 30 --out results/probe_v1.csv > results/run_log_probe.txt 2>&1
conda run --no-capture-output -n zsceval python run.py --layouts random1 random3 unident_s --pools S2v2_fluid --episodes 10 --trace --out results/s2v2_fluid.csv > results/run_log_s2v2.txt 2>&1
echo CHAIN_DONE >> results/run_log_s2v2.txt
