# Gram-VLA, моторный пилот

Первый эксперимент проверяет моторную голову, а не всю VLA-архитектуру. Вопрос один: при одинаковом ранге помогает ли физический порядок бинов узкому трансформеру точнее предсказывать действие и сохранять предсказуемый отклик на вмешательство.

Контроль — перестановка строк того же базиса. Она сохраняет число параметров, ранг, нормы строк и спектр матрицы Грама. Ломается только соответствие между близостью кодов и близостью физических действий.

## Гипотезы

| Гипотеза | Сравнение | Порог решения о второй итерации |
| :-- | :-- | :-- |
| H1 | Гладкая голова C против переставленной B при `d=64` | Медиана выигрыша MAE не меньше 5%, выигрыш хотя бы в двух сидах из трёх, `E_switch` не хуже более чем на 5% |
| H2 | Прогноз по среднему якобиану, C против B при `d=64` | Относительная ошибка отклика ниже хотя бы на 10%, RMS отклика C не ниже 80% от B, и для C прогноз по среднему `J` лучше прогноза с `J = I` |
| H3 | Выигрыш C−B при `d=64` и при `d=128` | Разница ширин — предварительный сигнал, не доказательство масштаба |
| H4 | C против плотной головы A при `d=64` | MAE C не хуже A более чем на 5% |

Пороги не являются проверкой статистической значимости. H1 — гипотеза об архитектуре, H2 — о механизме. Может подтвердиться одна без другой. Не проверяются язык как выход, вербализация, рабочее пространство, замкнутый контур и обучающий Грам-штраф. Грам-структура задана в голове; геометрия транспорта измеряется после обучения.

## Задача

Сцена — точка робота и два объекта в `[-1, 1]^2`. На сцену два примера: координаты те же, инструкция указывает A или B. Цель `a* = 0.45 (x_target - x_r)`. Сцены, где действия двух инструкций ближе `0.2`, отбрасываются. Разбиение идёт по сценам: 4096 / 512 / 128 / 512 (train / val / calibration / test). Обе инструкции сцены остаются в одном сплите.

На каждой оси 33 равномерных бина от `-1` до `1`. Мягкая цель кладёт массу на два соседних бина так, чтобы её среднее равнялось `a*`. Разметка одинакова для голов A, B и C.

## Головы

Общий ствол: 4 блока, 4 головы внимания, MLP шириной `4d`, без dropout, внимание по четырём токенам двустороннее. Обе оси читаются из финального состояния токена инструкции. Перед головой нет LayerNorm.

- A: `z = W h`, строки обучаются независимо.
- C: `z = Ψ P^T h`, `r = 6`. `Ψ` — три пары синус–косинус с частотами 1, 2, 3, весами `1, 1/2, 1/4` и нормировкой строки. Угол `θ = π(a+1)/2` укладывает бины на полуокружность.
- B: те же `Ψ` и `P`, строки `Ψ` переставлены фиксированной перестановкой сида.

`P_x` и `P_y` ортонормированы и взаимно ортогональны, поэтому межосевой выходной Грам нулевой. В B и C голова не содержит обучаемых весов: учится ствол. Перестановка не выбирается по качеству.

## Обучение

CPU, FP32, AdamW, `lr = 3e-4`, `weight_decay = 1e-2`, batch 32, мягкая кросс-энтропия по двум осям, без дополнительных лоссов. 1000 шагов, проверка каждые 100, чекпойнт с лучшей validation MAE; при равенстве остаётся более ранний. Внутри пары B/C один сид задаёт начальные веса ствола, порядок батчей, сплиты, осевые проекции и бюджет. `data_seed` общий и от `--seed` не зависит.

Экспериментальные сиды — 1, 2, 3. Сид 0 отладочный. Порядок матрицы: A/B/C при `d=64`, затем B/C при `d=128`, всего 15 прогонов. До матрицы — smoke на 20 шагах и один пилот на 100 шагах при `d=128`. Если бюджет неудобен, число шагов или batch меняется одинаково для всех рук до просмотра тестовых метрик. Сокращать лучше отказом от ширины 128, а не одним сидом.

## Транспорт

Вмешательство делается после второго блока, в позиции токена инструкции. Хвост заново прогоняет всю последовательность. На замороженном чекпойнте считаются три оценки одного направленного отклика: центральная разность, VJP через `torch.autograd.grad` и прогноз со средним якобианом калибровки при локальных вероятностях бинов. Для B/C средний оператор оценивается как `P^T J`, без полной матрицы. `create_graph` не включается.

Амплитуда `ε` выбирается на калибровке из `{0.003, 0.01, 0.03}` до тестовых проб. Если конечная разность расходится с VJP или измеренный отклик близок к нулю, относительная ошибка не интерпретируется. Рядом с ней сохраняются RMSE и RMS измеренного отклика, а также прогнозы нулевого отклика и `J = I`.

Тест берёт 8 единичных направлений и 128 тестовых сцен с обеими инструкциями. Направления и подвыборка зависят от сида, поэтому внутри пары они совпадают.

## Запуск

Нужен Python 3.11 или 3.12: рабочий прогон остаётся на CPU в FP32. Команды запускаются из каталога `gram-vla-toy`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

python -m pytest -q
python -m gram_vla.train --config configs/smoke.toml --device cpu
python -m gram_vla.train --config configs/pilot.toml --device cpu
python -m gram_vla.evaluate --run-dir runs/C-d128-seed0 --device cpu
python -m gram_vla.compare --runs-dir runs
```

Один исследовательский прогон:

```bash
python -m gram_vla.train --config configs/experiment.toml --device cpu --head C --width 64 --seed 1
python -m gram_vla.evaluate --run-dir runs/C-d64-seed1 --device cpu
```

Матрица из 15 рук:

```bash
for seed in 1 2 3; do
  for head in A B C; do
    python -m gram_vla.train --config configs/experiment.toml --device cpu --head "$head" --width 64 --seed "$seed"
  done
  for head in B C; do
    python -m gram_vla.train --config configs/experiment.toml --device cpu --head "$head" --width 128 --seed "$seed"
  done
done
for run in runs/*-seed[123]; do
  python -m gram_vla.evaluate --run-dir "$run" --device cpu
done
python -m gram_vla.compare --runs-dir runs
```

Smoke пишет `runs/{A,B,C}-d64-seed0`. В каждом каталоге есть `checkpoint.pt`, `config.json` (версии, устройство, потоки, сиды), `metrics.csv`, `profile.json` и `learning_curve.png`. `evaluate` добавляет `eval_metrics.json`, тепловые карты выходного и перенесённого косинусного Грама и график измеренного отклика против предсказанного. `compare` не смешивает smoke, пилот и полную матрицу: руки группируются по протоколу. Вывод о гипотезах делается после трёх парных сидов полного протокола.

`mps` можно указать явно, но в основное сравнение он не входит.

## V1

Контроль B заменён двумя обучаемыми головами ранга `r`: `R` со случайными кодами и `S` с гладкой инициализацией. Осевые проекции `P` фиксированы и ортогональны, как у `C`. `R` и `S` — один класс функций. `C` — замороженная гладкая точка внутри него.

Перед прогонами считается пол выразительности: на каждый пример свой латент, для обучаемого класса ещё и свободные коды. Плотный пол — энтропия мягкой разметки и нулевая ошибка действия.

```bash
python -m gram_vla.expressivity --config configs/v1.toml --runs-dir runs/v1
```

Дальше десять сидов, перебор `r ∈ {2, 4, 6}` и кривые A/C на 5000 шагов. H2 сравнивает C с A на случайных направлениях и на направлении `h(B) − h(A)` после второго блока. Грамы считаются по отдельным контекстам и по среднему оператору. Штраф межосевого блока включается только после этого, флагом `--gram-penalty`, и проверяется на тех же MAE и `E_switch`.

```bash
for seed in 1 2 3 4 5 6 7 8 9 10; do
  for head in A C R S; do
    python -m gram_vla.train --config configs/v1.toml --device cpu --head "$head" --rank 6 --seed "$seed"
  done
  for rank in 2 4; do
    for head in C R S; do
      python -m gram_vla.train --config configs/v1.toml --device cpu --head "$head" --rank "$rank" --seed "$seed"
    done
  done
  for head in A C; do
    python -m gram_vla.train --config configs/v1_curves.toml --device cpu --head "$head" --seed "$seed"
  done
done
```

## V2, этап 1

Диагностика читает чекпойнты `runs/v1` и пишет в `runs/v2/diagnose`. Обучение не запускается. Правило подбора и пороги зафиксированы в `configs/v2_diagnose.toml` до чтения новых тестовых метрик. Повторный запуск пропускает уже записанный `diagnose.json`; `--force` пересчитывает его.

```bash
python -m pytest -q
python -m gram_vla.diagnose --config configs/v2_diagnose.toml
python -m gram_vla.scale --config configs/v2_scale.toml
python -m gram_vla.train --config configs/v2_matched.toml --device cpu --head C --rank 6 --seed 1
python -m gram_vla.matched --config configs/v2_matched.toml
```

## LIBERO-Object, локальные головы

Моторные головы A/C/S/R читают замороженный кэш признаков. Контракт действий и пороги сверки лежат в `configs/libero_local.toml`. Пока `runs/libero_local/manifest/contract.json` имеет статус `blocked`, обучение не стартует. 7B не скачивается без отдельного `--allow-7b`.

```bash
python -m pytest -q
python -m gram_vla.libero_local data --config configs/libero_local.toml
python -m gram_vla.libero_local extract --config configs/libero_local.toml --model-size 3b
python -m gram_vla.libero_local heads --config configs/libero_local.toml --model-size 3b --head C --seed 1
python -m gram_vla.libero_local compare --config configs/libero_local.toml --model-size 3b
python -m gram_vla.libero_local extract --config configs/libero_local.toml --model-size 7b --allow-7b
```

## LIBERO-Object, RGB-пилот

Отдельный вход: картинка основной камеры и embedding одной из двух инструкций. Синтетический пайплайн и frozen-Qwen сюда не входят. `sim_camera_transform` в `configs/libero_rgb_pilot.toml` пустой, пока поворот сырого кадра симулятора не подтверждён. Пока поле пустое, `rollout` не стартует. Кадры dataset MP4 не поворачиваются.

Нужные локальные файлы — оба Parquet кадров, оба Parquet эпизодов, `meta/tasks.parquet`, `meta/info.json` и два MP4 `videos/observation.images.image/chunk-000/file-000.mp4` и `file-001.mp4`. Сейчас нет `file-001.mp4`. Полный кадр-кэш тоже не собран, поэтому `train` останавливается до первого шага. Команды ниже — это CLI `python -m gram_vla.libero_rgb`.

```bash
.venv/bin/python -m gram_vla.libero_rgb prepare --source data/libero_nvidia_v3/libero_object --out runs/libero_rgb_pilot/prepare
.venv/bin/python -m gram_vla.libero_rgb inspect-batch --config configs/libero_rgb_pilot.toml --head C
.venv/bin/python -m gram_vla.libero_rgb overfit --config configs/libero_rgb_pilot.toml --head C --device cpu --steps 20
.venv/bin/python -m gram_vla.libero_rgb train --config configs/libero_rgb_pilot.toml --head C --device cuda
.venv/bin/python -m gram_vla.libero_rgb train --config configs/libero_rgb_pilot.toml --head A --device cuda
.venv/bin/python -m gram_vla.libero_rgb resume --config configs/libero_rgb_pilot.toml --head C --device cuda --checkpoint runs/libero_rgb_pilot/C-seed1/checkpoint.pt
.venv/bin/python -m gram_vla.libero_rgb rollout --config configs/libero_rgb_pilot.toml
```

На одной T4 те же `train` для голов C и A, `--device cuda`, batch 32 из конфига. Веса заранее не скачиваются: CNN и ствол инициализируются на месте.
