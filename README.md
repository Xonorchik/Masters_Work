# RL-управление квадрокоптером: практическая модель

Проект реализует упрощённую физическую модель квадрокоптера и собственный PPO
на PyTorch. Модель и эксперименты выполняются в Python/Gymnasium; Gazebo и
PyBullet не используются. Полное управление задаётся четырьмя виртуальными
действиями: суммарной тягой и тремя управляющими моментами.

## Состав проекта

- `quadcopter_env.py` — 12-состоянийная нелинейная модель и среда Gymnasium.
- `ppo_agent.py`, `train_ppo.py` — актёр-критик и цикл обучения PPO.
- `controller_baselines.py` — каскадный позиционный PD-регулятор для сравнения.
- `behavior_cloning.py` — поведенческая инициализация актёра по данным PD и
  DAgger для сбора меток на состояниях, посещаемых политикой.
- `evaluate_ppo.py`, `evaluate_baselines.py` — повторяемые оценки по seed.
- `RESULTS.md` — сводка измерений и ограничений.
- `THESIS_CHAPTERS_4_5_DRAFT.md` — черновик глав реализации и экспериментов.
- `results/full_state/` — сохранённые отчёты, кривые обучения и веса трёх
  проверенных политик.

Готовые RL-фреймворки, включая Stable-Baselines, не используются.

## Установка

Проверенная конфигурация: Python 3.14, версии пакетов из `requirements.txt`.

```powershell
python -m pip install -r requirements.txt
python test_env.py
```

## Полный эксперимент

Для воспроизведения запуска с seed 7:

```powershell
python train_ppo.py --task full_state_curriculum --timesteps 50000 --rollout-steps 1024 --eval-episodes 50 --eval-seed-start 20000 --eval-curriculum-level 1 --curriculum-max-level 1 --learning-rate 0.000001 --epochs 2 --bc-episodes 30 --bc-seed-start 50000 --bc-epochs 30 --bc-dagger-iterations 3 --bc-dagger-episodes 20 --bc-curriculum-level 1 --seed 7 --output-dir outputs/full_state_seed7
```

Три использованных запуска отличаются seed обучения и диапазоном seed оценки:

| Seed PPO | Seed данных BC/DAgger | Первый seed оценки |
| ---: | ---: | ---: |
| 7 | 50000 | 20000 |
| 13 | 70000 | 30000 |
| 29 | 90000 | 40000 |

Для оценки сохранённой политики и PD на одном наборе seed:

```powershell
python evaluate_ppo.py --checkpoint results/full_state/models/seed7_ppo.pt --task full_state_curriculum --curriculum-level 1 --episodes 50 --seed 20000 --output outputs/seed7_evaluation.json
python evaluate_baselines.py --task full_state_curriculum --curriculum-level 1 --episodes 50 --seed 20000 --output outputs/seed7_baselines.json
```

Все веса, CSV-кривые обучения и JSON-отчёты трёх запусков сохранены в
`results/full_state/`. `outputs/` используется для новых запусков и исключён из
Git.

## Постановка задачи

Наблюдение содержит положение, углы Эйлера, линейную скорость в связанной
системе и угловые скорости. Цель удержания — точка `(0, 0, 2 м)`. На уровне 1
начальные смещения по горизонтали и высоте не превосходят 0,5 м, крен и тангаж
— 0,15 рад, скорость тела — 0,5 м/с, угловые скорости — 0,2 рад/с. Начальный
курс выбирается в диапазоне ±0,3 рад. Шаг интегрирования равен 0,02 с, эпизод
длится не более 500 шагов.

Успех в таблицах означает отсутствие аварийного завершения и выполнение трёх
условий в конце эпизода: ошибка позиции меньше 0,5 м, норма линейной скорости
меньше 0,5 м/с и норма углов Эйлера меньше 0,25 рад. Этот критерий проверяет
удержание точки в симуляции и не подтверждает готовность к реальному полёту.

## Ограничения модели

- Действия виртуальные; отдельные двигатели, микшер, задержки и динамика
  приводов не моделируются.
- Нет сопротивления воздуха, ветра, шума датчиков и случайных возмущений.
- Ориентация задаётся углами Эйлера; кватернионная модель пока не реализована.
- Проверена только одна неподвижная цель. Слежение за траекториями не проверено.
- На более широком диапазоне стартов (уровень 2) успешность падает; численные
  значения приведены в `RESULTS.md`.

В уравнении (8) диссертации первый кориолисов член записан как `r*v - q*w`,
но в уравнениях (12) и (17.2) напечатано `p*v - q*w`. Код следует форме из
уравнения (8); эти места в тексте нужно согласовать.

## Git

Локальная история находится в `.gitmeta/`, удалённый репозиторий настроен на
`git@github.com:Xonorchik/Masters_Work.git`. Команды:

```powershell
git --git-dir=.gitmeta --work-tree=. status
git --git-dir=.gitmeta --work-tree=. add README.md RESULTS.md THESIS_CHAPTERS_4_5_DRAFT.md results behavior_cloning.py train_ppo.py evaluate_ppo.py evaluate_baselines.py tasks.py
git --git-dir=.gitmeta --work-tree=. commit -m "Add full-state PPO experiments and thesis draft"
git --git-dir=.gitmeta --work-tree=. push origin main
```
