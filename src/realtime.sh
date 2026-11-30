
python -m src.main \
    domain=cldc \
    mode=realtime \
    notification=verbose \
    save_dir=/home/mb230/projects/interactive_tutor/results/cldc/example_human_ak1001trial \
    eval_phase=passive \
    classifier_function=linear \
    pose_backend=rtmw \
    camera_warmup_s=5 \
    min_hand_detection_confidence=0.2 \
    min_hand_presence_confidence=0.2 \
    min_hand_tracking_confidence=0.2 \
    human_profile_path=/home/mb230/projects/interactive_tutor/data/cldc/human_00_profile/human_00_profile.json



