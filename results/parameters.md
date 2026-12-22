# Исходные параметры обучения

Значения сняты скриптом `show_params.py` из установленной версии библиотек.

| Параметр | Файл / источник | Ключ конфигурации | Значение |
|---|---|---|---|
| learning_rate | PPO config | algorithm.learning_rate | 0.001 |
| learning_rate schedule | PPO config | algorithm.schedule | adaptive |
| num_envs | train.py / device_utils.py | --num_envs | 4096 по умолчанию на GPU; во всех пяти опытах использовано 1024 |
| max_iters | train.py | --max_iters | 1001 |
| gripper_box | Environment config | reward_config.scales.gripper_box | 4.0 |
| box_target | Environment config | reward_config.scales.box_target | 8.0 |
| robot_target_qpos | Environment config | reward_config.scales.robot_target_qpos | 0.3 |
| no_floor_collision | Environment config | reward_config.scales.no_floor_collision | 0.25 |

Версии библиотек в Colab: playground 0.1.0, JAX 0.6.2, MuJoCo 3.5.0, MuJoCo MJX 3.5.0, RSL-RL 5.0.1, PyTorch 2.8.0+cu128. Полный список — в `requirements-colab.txt` и `results/default_parameters.json`.
