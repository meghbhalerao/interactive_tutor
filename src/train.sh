#!/bin/bash
# run from the repo root: bash src/train.sh
for pretrained_img_feat_name in facebook/dinov3-vits16-pretrain-lvd1689m; do
for use_rule_features in true; do
for use_error_events in true ; do
for seed in 0; do
    python -m src.main \
        domain=cldc \
        seed=$seed \
        mode=train \
        train_frac=0.75 \
        test_frac=0.25 \
        num_epochs=800 \
        lr=1e-4 \
        dataset_dir=/home/mb230/projects/interactive_tutor/data/cldc \
        device=cuda \
        use_error_events=$use_error_events \
        feature_params.pretrained_img_feat_name=$pretrained_img_feat_name \
        feature_params.use_rule_features=$use_rule_features
done
done
done
done
