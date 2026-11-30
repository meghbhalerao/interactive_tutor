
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
        use_error_events=true
done
