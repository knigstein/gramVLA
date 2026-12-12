# Gram-VLA fixed-batch overfitting on Kaggle

Heads A and C-r6 train on the same fixed batch of 32 real LIBERO-Object frames. Both use copies of the same initial trunk and CNN weights. The dataset MP4 is used in its original orientation, and the gripper label remains binary (0/1). The simulator camera rotation is unverified, so `sim_camera_transform` is empty and the package does not run rollouts.

The package uses the preinstalled `torch` and `numpy` and runs offline without installing dependencies.

Run these commands from the package root.

```bash
python run_overfit.py inspect --batch data/smoke_batch.npz
python run_overfit.py train --batch data/smoke_batch.npz --head A --device cuda --steps 400 --seed 1 --out-dir runs/A
python run_overfit.py train --batch data/smoke_batch.npz --head C --device cuda --steps 400 --seed 1 --out-dir runs/C
python run_overfit.py verify --batch data/smoke_batch.npz --checkpoint runs/C/latest.pt --device cuda
```

For CPU runs, use `--device cpu` with the same commands. A one- or two-step smoke run checks the gradients and checkpoint. The full fixed-batch run uses 400 steps.

Run one additional training step in a separate process, resuming from the saved `latest.pt`.

```bash
python run_overfit.py train --batch data/smoke_batch.npz --head C --device cpu --steps 1 --seed 1 --out-dir runs/C-resume --resume runs/C/latest.pt
```

`latest.pt` stores the `model`, `optimizer`, training step, configuration, and the result of the first backward-pass check. The q01/q99 bounds in `data/action_stats.json` are computed over the full training split.
