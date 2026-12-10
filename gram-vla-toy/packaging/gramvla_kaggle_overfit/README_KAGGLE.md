# Gram-VLA, фиксированный батч на Kaggle

Это не полный train. Один и тот же батч из 32 реальных кадров LIBERO-Object подаётся голове A и голове C-r6. Ствол и CNN инициализируются одним снимком весов и копируются в обе руки. Dataset MP4 не поворачивается. Метка схвата остаётся 0/1. Поворот камеры симулятора не подтверждён: поле `sim_camera_transform` пустое, rollout отсюда не запускается.

Нужны только предустановленные `torch` и `numpy`. Пакеты не ставятся. Сеть не нужна.

Из корня пакета:

```bash
python run_overfit.py inspect --batch data/smoke_batch.npz
python run_overfit.py train --batch data/smoke_batch.npz --head A --device cuda --steps 400 --seed 1 --out-dir runs/A
python run_overfit.py train --batch data/smoke_batch.npz --head C --device cuda --steps 400 --seed 1 --out-dir runs/C
python run_overfit.py verify --batch data/smoke_batch.npz --checkpoint runs/C/latest.pt --device cuda
```

На CPU те же команды с `--device cpu`. Короткий прогон на 1–2 шага проверяет градиент и чекпойнт. Он не заменяет 400 шагов.

Один шаг resume, отдельным процессом, из уже записанного `latest.pt`:

```bash
python run_overfit.py train --batch data/smoke_batch.npz --head C --device cpu --steps 1 --seed 1 --out-dir runs/C-resume --resume runs/C/latest.pt
```

`latest.pt` хранит `model`, `optimizer`, шаг, конфиг и проверку первого backward. Границы q01/q99 лежат в `data/action_stats.json` и посчитаны по всему train, не по этим 32 кадрам.
