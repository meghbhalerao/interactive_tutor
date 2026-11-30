#!/usr/bin/env bash
# Run from anywhere; -m needs the repo root as the working directory.
cd "$(dirname "$0")/.." || exit 1

# 0000 - order of rules - hbt, ra, tb, oib

for demo_path in "/home/mb230/projects/interactive_tutor/data/cldc/human_09_profile/example_human_ak1001trial"; do
python -m src.main \
    --domain cldc \
    --mode offline_mp4 \
    --notification verbose \
    --save-dir  $demo_path \
    --eval-phase passive \
    --classifier-function linear \
    --pose-backend rtmw \
    --save-pose
done
