#!/usr/bin/env bash
set -e
DATA_ROOT=${1:?usage: run_all.sh /path/to/VisDrone /path/to/resnet50-11ad3fa6.pth [profile]}
WEIGHTS=${2:?give the local ResNet50 ImageNet weights file}; PROFILE=${3:-paper_det_norm}
python run_features_attacks.py --data_root "$DATA_ROOT" --out outputs_$PROFILE --profile $PROFILE --weights "$WEIGHTS"
python run_seeds.py --out outputs_$PROFILE --seeds 42 123 456 789 1000
python aggregate.py --out outputs_$PROFILE
