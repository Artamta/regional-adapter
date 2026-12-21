#!/bin/bash
# The ablation set. Each line is one experiment; GPU=0 bash ablations.sh
set -e
export CUDA_VISIBLE_DEVICES=${GPU:-1} OMP_NUM_THREADS=6
python=${PYTHON:-python}
mkdir -p runs
mix='experts.use=[debias,persistence,climatology]'

run() { $python train.py "$@" > "runs/${1#name=}.log" 2>&1 & }

run name=default
run name=default_seed1        train.seed=1
run name=default_seed2        train.seed=2
run name=no_transformer       model.layers=0
run name=no_skill_matching    data.match_skill=false
wait
run name=mixture              "$mix"
run name=mixture_seed1        "$mix" train.seed=1
run name=mixture_seed2        "$mix" train.seed=2
run name=huber                train.loss=huber
run name=old_approach         'experts.use=[raw]' data.match_skill=false
wait
$python evaluate.py --summary
