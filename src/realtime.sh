
python -m src.main \
    --domain cldc \
    --mode realtime \
    --notification verbose \
    --save-dir /home/mb230/projects/interactive_tutor/results/cldc/example_human_ak1001trial \
    --eval-phase passive \
    --classifier-function linear \
    --pose-backend rtmw \
    --camera-warmup-s 5 \
    --min-hand-detection-confidence 0.2 \
    --min-hand-presence-confidence 0.2 \
    --min-hand-tracking-confidence 0.2 \
    --human-profile-path /home/mb230/projects/interactive_tutor/data/cldc/human_00_profile/human_00_profile.json



