# Воспроизведение Gram-VLA

[К README](../README.md) · [Статья](../paper/main.pdf)

## Окружение

Пакет поддерживает Python 3.11 и новее. Архивные измерения получены на CPU в FP32 с Python 3.12, PyTorch 2.15.0, NumPy 2.5.5 и четырьмя потоками. Зависимости перечислены в [pyproject.toml](../gram-vla-toy/pyproject.toml).

Проведите полный прогон в свежей копии репозитория. Команды ниже пишут в фиксированные каталоги `runs/`. Для быстрой проверки достаточно короткого прогона из [README](../README.md#быстрый-запуск).

```bash
cd gram-vla-toy
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' 'torch==2.15.0' 'numpy==2.5.5'
export OMP_NUM_THREADS=4
python -m pytest -q -rs
```

На чистой копии часть тестов пропускается до появления экспериментальных весов, сводки Блока 1 и таблиц LIBERO-Object. Причины пропусков выводит ключ `-rs`.

## Основные эксперименты

Команды выполняются из `gram-vla-toy/`. Цикл рассчитан на Bash. В каждом запуске 5000 шагов обучения и сохранение чекпойнта каждые 250 шагов. Конфигурации v2 и v3 обучают A/C и R/L соответственно, а код сравнения v3 переиспользует чекпойнты A и C из v2.

```bash
(
  set -e
  for series in v2_matched v3_matched_rank; do
    if [[ "$series" == v2_matched ]]; then
      heads=(A C)
    else
      heads=(R L)
    fi

    for seed in {1..10}; do
      for rank in 2 6; do
        for head in "${heads[@]}"; do
          python -m gram_vla.train --config "configs/$series.toml" \
            --head "$head" --rank "$rank" --seed "$seed" --device cpu
        done
      done
    done
    python -m gram_vla.matched --config "configs/$series.toml"
  done

  python -m gram_vla.decomp --config configs/v4_decomp.toml
  python -m gram_vla.block2 --config configs/v4_block2.toml
  python -m gram_vla.tier1
)
```

В [конфигурации v2](../gram-vla-toy/configs/v2_matched.toml) включён `legacy_rank2_code_scale`. Для C ранга 2 нормируется полная таблица трёх гармоник, затем берутся первые два столбца. При чтении исторических чекпойнтов загрузчик использует сохранённую в них таблицу.

| Этап | Основной локальный результат в `gram-vla-toy/` |
|---|---|
| Сопоставление v2 | `runs/v2/matched/comparison/matched.json` |
| Сопоставление v3 | `runs/v3/matched_rank/comparison/e1.json` |
| Блок 1 · разложение ошибки | `runs/v4/decomp/block1_decomp.json` |
| Блок 2 · голова S и стресс-тесты | `runs/v4/block2/block2_results.json` |
| Дополнительные контроли | `runs/v5_tier1_controls/tier1_results.json` |

Сравните новые отчёты с [архивными сводками](../README.md#результаты). Время работы и число пропущенных тестов зависят от окружения.

## Сборка статьи

Понадобится TeX Live с XeLaTeX, BibTeX, `latexmk` и шрифтами Libertinus и CMU. Из корня репозитория:

```bash
(cd paper && latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build main.tex)
```

В этой команде результат записывается в `paper/build/main.pdf`. В репозитории публикуется [paper/main.pdf](../paper/main.pdf), а оригиналы рисунков лежат в [paper/figures/](../paper/figures/).

После трёх серий анализа можно построить альтернативные графики из полных JSON. Скрипт сохраняет их отдельно от рисунков статьи. Из корня репозитория:

```bash
gram-vla-toy/.venv/bin/python paper/plot_figures.py
```

Альтернативные графики появятся в `paper/generated_figures/`. Для архива исходников arXiv берутся `paper/main.tex`, `paper/references.bib` и содержимое `paper/figures/`. В архиве `main.tex` и `references.bib` должны лежать на верхнем уровне, рисунки — в каталоге `figures/`. Выберите XeLaTeX. Для подачи русской рукописи требуется полная английская версия первой в общем документе. [Правила загрузки исходников](https://info.arxiv.org/help/submit_tex.html) · [Правила для неанглоязычных работ](https://info.arxiv.org/help/faq/multilang.html)

## Дополнительный тест LIBERO-Object

Этот тест относится к RGB-пилоту. Скачайте только метаданные и таблицы кадров на ревизии, указанной в [конфигурации](../gram-vla-toy/configs/libero_rgb_pilot.toml). Выполните из `gram-vla-toy/` в Bash:

```bash
(
  set -e
  revision=e5907374380b8f96511957e6ba5582be52a1e179
  dataset_url="https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3/resolve/$revision/libero_object"
  for item in meta/info.json meta/tasks.parquet meta/episodes/chunk-000/file-{000,001}.parquet data/chunk-000/file-{000,001}.parquet; do
    dest="data/libero_nvidia_v3/libero_object/$item"
    mkdir -p "$(dirname "$dest")"
    curl -fsSL --retry 2 "$dataset_url/$item" -o "$dest"
  done
  python -m pytest -q -rs
)
```
