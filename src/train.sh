
for seed in 0; do
    python -m src.main \
        --domain cldc \
        --seed $seed \
        --mode train \
        --train-frac 0.75 \
        --test-frac 0.25 \
        --num-epochs 800 \
        --lr 1e-4 \
        --dataset-dir /home/mb230/projects/interactive_tutor/data/cldc \
        --device cuda
done
