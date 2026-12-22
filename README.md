# Практика №2. Влияние параметров обучения на поведение робота PandaPickCube

**Студент:** Дзюба Майя Дмитриевна  
**Вуз:** Московский авиационный институт (МАИ)  
**Группа:** М8О-406Б-23

## Цель исследования

Определить, как изменение параметров обучения PPO и весов функции награды влияет на фактическую способность манипулятора Franka Panda выполнять задачу PandaPickCube: приблизить захват к кубику, взять его и переместить в целевую позицию.

## Используемые технологии

Python, MuJoCo, MuJoCo Playground, PPO (RSL-RL), PyTorch, JAX, TensorBoard, Pandas, Matplotlib. Основное окружение обучения — Google Colab с GPU. Исходный код Практики №1 сохранён и расширяется, без замены PPO и без изменения физической модели робота.

Версии Colab-запуска: playground 0.1.0, JAX 0.6.2, MuJoCo 3.5.0, MuJoCo MJX 3.5.0, RSL-RL 5.0.1, PyTorch 2.8.0+cu128.

## Описание PandaPickCube

Политика Actor выдаёт действия по текущим наблюдениям. Среда возвращает новые наблюдения, награды и признаки завершения эпизода. PPO обновляет веса по собранным траекториям. Успех эпизода: итоговое евклидово расстояние между кубиком и целью строго меньше 0.05 м. Оценка каждой модели — 10 эпизодов.

## Исходные параметры

Фактические значения сняты `show_params.py` в Colab и записаны в `results/default_parameters.json` и `results/parameters.md`.

| Параметр | Файл / источник | Ключ конфигурации | Значение |
|---|---|---|---|
| learning_rate | PPO config | algorithm.learning_rate | 0.001 |
| learning_rate schedule | PPO config | algorithm.schedule | adaptive |
| num_envs | train.py | --num_envs | 4096 по умолчанию на GPU; в опытах 1024 |
| max_iters | train.py | --max_iters | 1001 |
| gripper_box | Environment config | reward_config.scales.gripper_box | 4.0 |
| box_target | Environment config | reward_config.scales.box_target | 8.0 |
| robot_target_qpos | Environment config | reward_config.scales.robot_target_qpos | 0.3 |
| no_floor_collision | Environment config | reward_config.scales.no_floor_collision | 0.25 |

## Условия экспериментов

Каждый опыт начинается с новой модели. Модифицированный запуск отличается от baseline ровно одним исследуемым параметром. Архитектура Actor/Critic и критерий успешности не меняются. Seed обучения = 1, seed оценки = 42..51. Во всех пяти опытах использовано `num_envs=1024`. Это адаптированный baseline, не стандартные 4096 сред.

## Пять экспериментов

| ID | Название | Что меняется | Статус |
|---|---|---|---|
| EXP-01 | `baseline` | стандартные параметры, `num_envs=1024` | завершён |
| EXP-02 | `max_iters_half` | `max_iters`: 1001 → 500 | завершён |
| EXP-03 | `box_target_strong` | `box_target`: 8.0 → 40.0 | завершён |
| EXP-04 | `qpos_strong` | `robot_target_qpos`: 0.3 → 30.0 | завершён |
| EXP-05 | `learning_rate_low` | `learning_rate`: 0.001 → 0.0003 | завершён |

## Самостоятельная гипотеза

Гипотеза EXP-05 записана в `results/hypothesis.md` до обучения: уменьшение начального learning rate может замедлить рост награды и снизить SR, зато обновления политики станут плавнее. PPO использует adaptive schedule, это учтено в анализе.

## Методика оценки

Для каждой модели: последний чекпоинт, 10 эпизодов инференса в исходной среде, одинаковый набор оценочных seed, Success Rate и среднее итоговое расстояние до цели. Mean Reward в сводной таблице — итоговая средняя награда обучения. При изменении весов награды абсолютные значения mean_reward не являются универсальной метрикой качества.

## Итоговая таблица

| Эксперимент | Mean Reward | SR (k/10) | Время, с | ΔReward | ΔSR, п.п. | Поведение |
|---|---|---|---|---|---|---|
| baseline | 691.24 | 0/10 | 1596.2 | — | — | Рука подходит к кубику, но не поднимает его |
| max_iters_half | 693.17 | 0/10 | 903.0 | 1.93 | 0.00 | Как baseline: кубик остаётся на столе |
| box_target_strong | 945.25 | 0/10 | 1643.8 | 254.01 | 0.00 | Рука подходит к кубику, подъёма нет |
| qpos_strong | 4527.69 | 0/10 | 1454.0 | 3836.45 | 0.00 | Рука почти не уходит от стартовой позы |
| learning_rate_low | 1093.23 | 4/10 | 1554.2 | 401.99 | 40.00 | Захват 10/10, успех 4/10 |

При изменении весов награды mean reward нельзя сравнивать как единую шкалу качества. Для `box_target_strong` и `qpos_strong` оценка шла в исходной среде.

Полная таблица: `results/experiments.csv`.

### Изменения в коде и команды запуска

Обучение шло в Colab: ячейка ноутбука вызывала `train.py` с флагами. Флаги весов награды выполняют присваивание до `registry.load(...)`, флаг `--learning_rate` — после `build_runner_cfg(...)` и до создания `OnPolicyRunner`. Общие настройки всех запусков: `NUM_ENVS = 1024`, `--seed 1`.

| Эксперимент | Изменения в коде | Команда запуска |
|---|---|---|
| baseline | — | `python3 train.py --exp_name baseline --num_envs 1024` |
| max_iters_half | — | `python3 train.py --exp_name max_iters_half --num_envs 1024 --max_iters 500` |
| box_target_strong | `env_cfg.reward_config.scales.box_target = 40.0` | `python3 train.py --exp_name box_target_strong --num_envs 1024 --box_target 40.0` |
| qpos_strong | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | `python3 train.py --exp_name qpos_strong --num_envs 1024 --robot_target_qpos 30.0` |
| learning_rate_low | `cfg_dict["algorithm"]["learning_rate"] = 0.0003` | `python3 train.py --exp_name learning_rate_low --num_envs 1024 --learning_rate 0.0003` |

Точные команды каждого запуска сохранены в `results/evidence/<experiment>/command.txt`.

## Графики

![Кривые обучения](results/plots/learning_curves.png)

![Success Rate](results/plots/success_rate.png)

![Время обучения](results/plots/training_time.png)

![Финальный Mean Reward](results/plots/mean_reward.png)

![Расстояние до цели](results/plots/target_distance.png)

## Сравнительный анализ

Полный разбор — в `results/analysis.md`.

Сокращение `max_iters` с 1001 до 500 уменьшило время обучения и почти не изменило mean reward и SR. Усиление `box_target` подняло награду обучения, но захвата и доставки не дало. Усиление `robot_target_qpos` дало самую высокую награду обучения при почти неподвижной руке и SR 0/10. В этой серии только `learning_rate_low` научился брать кубик.

Baseline при `num_envs=1024` завершился с SR 0/10. Это ограничение серии указано явно: сравнение идёт относительно адаптированного baseline.

**Вывод по четырём заданным запускам.** По SR ни одна из трёх модификаций не отличилась от baseline: все четыре запуска дали 0/10. По mean_reward сильнее всех выделяется `qpos_strong` (+3836.45), но это число нельзя сравнивать с baseline напрямую: при изменённых весах mean_reward считается по другой функции награды. Поэтому сильнее всего на поведение повлиял `qpos_strong`, и это видно по независимому признаку: среднее смещение суставов 0.024 рад против 0.840 рад у baseline, рука почти не двигается. Модификация масштаба изменила в основном время обучения, а `box_target_strong` поднял награду обучения без захвата кубика. Ответ на вопрос «что повлияло сильнее» зависит от метрики: по mean_reward — `qpos_strong`, по SR — различий нет, а реальное выполнение задачи показывает только SR.

## Итоговые выводы

Лучше всех поставленную задачу выполняет `learning_rate_low`: SR 4/10 и захваты 10/10. Сильнее всего на SR повлияло изменение learning rate. Большая награда не означает лучшее качество политики: у `qpos_strong` mean reward 4527.69 при SR 0/10. Усиление `robot_target_qpos` ухудшает поведение, потому что политика получает большую награду за близость к исходной позе. Уменьшение числа итераций вдвое оказалось несущественным для качества и сократило только время. Гипотеза EXP-05 по mean reward, SR и плавности обновлений не подтвердилась. Один seed и 10 эпизодов не доказывают статистическую значимость.

## Видео инференса

Видео первых двух оценочных эпизодов:

| Эксперимент | Видео | Метрики |
|---|---|---|
| `baseline` | [video.mp4](results/evidence/baseline/video.mp4) | [inference_metrics.json](results/evidence/baseline/inference_metrics.json) |
| `max_iters_half` | [video.mp4](results/evidence/max_iters_half/video.mp4) | [inference_metrics.json](results/evidence/max_iters_half/inference_metrics.json) |
| `box_target_strong` | [video.mp4](results/evidence/box_target_strong/video.mp4) | [inference_metrics.json](results/evidence/box_target_strong/inference_metrics.json) |
| `qpos_strong` | [video.mp4](results/evidence/qpos_strong/video.mp4) | [inference_metrics.json](results/evidence/qpos_strong/inference_metrics.json) |
| `learning_rate_low` | [video.mp4](results/evidence/learning_rate_low/video.mp4) | [inference_metrics.json](results/evidence/learning_rate_low/inference_metrics.json) |

Журналы, конфигурации и TensorBoard лежат в `results/evidence/<experiment>/`. Выполненный Colab-ноутбук: `notebooks/Practice_2_executed.ipynb`.

## Воспроизведение

Основной способ запуска — Google Colab:

1. Открыть `Practice_2.ipynb`.
2. Выбрать GPU: Runtime → Change runtime type → GPU.
3. В ячейке загрузки проекта выбрать файл `physical-ai-practice-2.zip`.
4. Выполнить ячейки сверху вниз.

В подготовленном GPU-окружении:

```bash
python3 show_params.py
python3 run_experiment.py --name baseline --num_envs 1024
python3 run_experiment.py --all --num_envs 1024
python3 summarize.py
pytest tests/ -v
```

Чекпоинты хранятся в `logs/` и на Google Drive, в Git не загружаются без необходимости.

Исходный проект: Практика №1 (`ap-physicalai-1`). Версии для Colab: `requirements-colab.txt`. Для своей GPU: `requirements-gpu.txt`.
