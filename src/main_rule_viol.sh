#!/usr/bin/env bash
# Run from anywhere; -m needs the repo root as the working directory.
cd "$(dirname "$0")/.." || exit 1

# 0000 - order of rules - hbt, ra, tb, oib

for demo_path in \
    "/home/mb230/projects/interactive_tutor/data/cldc/human_00_profile/example_human_bq_trial0000" \
    "/home/mb230/projects/interactive_tutor/data/cldc/human_01_profile/example_human_bq_trial0001" \
    "/home/mb230/projects/interactive_tutor/data/cldc/human_08_profile/example_human_abh_trial1000" \
    "/home/mb230/projects/interactive_tutor/data/cldc/human_08_profile/example_human_ak1000_trial" \
    "/home/mb230/projects/interactive_tutor/data/cldc/human_09_profile/example_human_abh_trial1001" \
    "/home/mb230/projects/interactive_tutor/data/cldc/human_09_profile/example_human_ak1001trial" \
    "/home/mb230/projects/interactive_tutor/data/cldc/human_15_profile/example_human_mb_1111"; do
python -m src.main \
    domain=cldc \
    mode=offline_mp4 \
    notification=verbose \
    save_dir=$demo_path \
    eval_phase=passive \
    classifier_function=linear \
    pose_backend=rtmw \
    save_pose=true
done
