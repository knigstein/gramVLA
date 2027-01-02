# Как повторить результаты

Снимок исследования от 2 января 2027 года. Все пути ниже даны относительно каталога `research/intervention-control` после перехода в него. Используйте обычный Python с включёнными проверками `assert`. Скрипты используют CPU. Веса, входные сцены и полные траектории не нужны для проверки сохранённых таблиц. Для повторного измерения на сети веса создаются локально детерминированным генератором и обучением.

## Проверка без весов

Из корня репозитория с Python 3.12. Следующие команды используют стандартную библиотеку.

~~~bash
cd research/intervention-control
python3 -B verify_report.py
python3 -B local/bounds.py
python3 -B referee/proof.py
python3 -B menu_check/certificate.py
~~~

Первая программа проверяет контрольные суммы локальных планов, парность обучений, восстанавливает основные отношения из исходных метрик моделей, сверяет ключевые числа отчёта и тождества разложения. Она фиксирует опубликованный снимок, включает точные ожидаемые счётчики и не заменяет проверку весов. Следующие программы независимо проверяют конструкции с 33 бинами и два примера из конечных таблиц решений. Проход через сеть в FP64 и интервальное доказательство свойств уже полученной таблицы — разные уровни проверки.

## Среда для измерений

Проверенная конфигурация включает Python 3.12.14, PyTorch 2.15.0, NumPy 2.5.5 и Matplotlib 3.11.2. У проекта есть [собственный список зависимостей](../../gram-vla-toy/pyproject.toml). Из корня репозитория в новом окружении выполнить

~~~bash
cd gram-vla-toy
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cd ../research/intervention-control
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider test_control.py local/test_local.py alternative
python -B paths_check/tests.py
python -B figures.py
~~~

Дополнительные проверки опубликованных матриц и сводок без обучения

~~~bash
python -B local/limit_check/areas.py
python -B local/limit_check/ellipses.py
python -B local/rotation_check/replay.py --tables
python -B local/rotation_check/sets.py
~~~

## Полный цикл E13–E22

Запускайте в отдельной рабочей копии, если нужно сохранить исходные таблицы для сравнения. Оценка перезаписывает соответствующие CSV. Число рабочих процессов можно уменьшить. Матрицы, веса и журналы записываются под `gram-vla-toy/runs/intervention_control/`, который исключён из Git. Готовые обучения повторно используются после проверки записи запуска. На другой платформе результаты могут отличаться из-за численных особенностей обучения. Хеш сериализованного файла сам по себе не является сравнением функций двух сетей.

~~~bash
python -B audit_data.py
python -B train_new.py --workers 3
python -B evaluate_new.py --workers 3
python -B metric.py --workers 3
python -B aggregate.py E13 E14 E15
python -B vision.py --workers 3
python -B rgb_evaluate.py --workers 3
python -B gates.py
python -B limit.py point --workers 2
python -B limit.py rgb --workers 2
python -B choice.py --workers 2
python -B rotation.py --workers 3
python -B rotation_summary.py
python -B remainder.py --workers 2
python -B decomposition.py --workers 2
python -B paths.py --workers 2
python -B dose.py --workers 2
~~~

В [реестре сцен](results/scenes.csv) 507 776 разных троек позиций после приведения к FP32. Это сумма по явно перечисленным наборам, включая прежние серии и дополнительные выборки E18. Скрипт проверяет равенство полных троек, без проверки похожих сцен и без утверждения о полноте всех прежних опытов. Три новых обучающих серии повторно используют сцены внутри разбиения, чтобы сравнения оставались парными.

## Проверки из весов

Следующие реализации используют разную степень независимости. Одни переиспользуют исходные модели и вычисляют метрики другим способом. Другие восстанавливают математические операции сети непосредственно по тензорам. Все используют те же обученные параметры. Проверки не создают независимых выборок из популяции роботов.

~~~bash
python -B local/verify_new.py
python -B visual_check/replay.py
python -B local/limit_check/audit.py point
python -B local/limit_check/audit.py rgb
python -B local/limit_check/areas.py --refresh
python -B local/limit_check/ellipses.py --refresh
python -B menu_check/check.py
python -B menu_check/pointwise.py
python -B menu_check/replicate.py
python -B menu_check/crosscheck.py
python -B menu_check/certificate.py
python -B local/rotation_check/replay.py
python -B local/rotation_check/sets.py --refresh
python -B remainder_check/audit.py
python -B decomposition_check/audit.py
python -B paths_check/verify.py
python -B paths_check/sweep.py
python -B figures.py
~~~

Для сверки с архивной E9 при отсутствии старых весов используются отдельные запуски. E13–E22 работают и без них.

~~~bash
python -B train_new.py --restore-e9 --workers 3
python -B local/local.py --source restored
python -B crosscheck_e9.py
~~~

Для A1–A3 см. [команды моделирования и обучения](alternative/README.md) и [вторую реализацию проверки A2](referee/README.md). Их можно выполнять независимо от TinyVLA.

## Организация данных

- [E13](results/E13/), [E14](results/E14/), [E15](results/E15/) и соответствующие подкаталоги [E16](results/E16/) и [E19](results/E19/) содержат `models.csv` с первичными агрегатами по модели, `pairs.csv` с парными отношениями, `splits.csv` по разбиениям, `effects.csv` с интервалами и `heads.csv` с абсолютными значениями. Из-за очередности агрегации отношение двух маргинальных медиан обычно отличается от опубликованного парного отношения. Поля `comparison=heads` и `comparison=vs_swap` обозначают разные базы.
- [E17](results/E17/) хранит устойчивость поиска и проверку линейного предела. [E18](results/E18/) сравнивает решения двух прогнозистов при фиксированной модели, [дополнительный повтор](menu_check/replication.csv) использует новые сцены.
- [E20](results/E20/) содержит покоординатно рассчитанные оценки в агрегатах по разбиениям. [E21](results/E21/) использует геометрическое среднее. В [E22](results/E22/) поля `remove_*` означают полную маску минус маска без данной ветви. Столбец `mask` — сумма 1, 2, 4 и 8 для активных ветвей внимания 3, MLP 3, внимания 4 и MLP 4 соответственно.
- Таблицы с отрицательными результатами и режимами вне основных порогов сохранены. Разделы о независимой проверке уточняют допуски и данные, которые общие для двух реализаций.
