<russian>
dino.py программа для игры на любое количество очков в dino-google (Если надо какое-то количество очков меняйте TARGET_SCORE на необходимое количество и для обучения меняйте кол-во эпизодов)
Сейчас он обучен на 16000
После запуска выберите необходимый режим:
1. Просто показ лучшего забега
2. Показ в текстовом виде
3. Обучение с нуля с перезаписыванием лучшего результата (Если он вам нужен)
4. Позволяет выбрать вес модели (Веса-- как она обучена)
0. Выход это выход
Файл написан на Double Dqn
Написано на Python данные хранятся на NumPy, Playwright управляет браузером.
Встроен JavaScript передаёт агенту состояние игры и выполняет его действия.
Веса хранятся в формате PyTorch (.pt).
Нынешние веса тестировались 12 раз среди них: 2 демонстрационных и 10 самостоятельных.
Библиотеки:
PyTorch (torch)	- Создаёт и обучает нейросеть Dueling Double DQN, сохраняет и загружает веса.
NumPy (numpy)	- Формирует входные данные для сети, хранит игровые переходы в массивах и выбирает из них случайные примеры для обучения.
Playwright (playwright) - Запускает Chromium и выполняет JavaScript, через который агент получает состояние игры и передаёт команды.
<english>
dino.py is a program for playing for any number of points in dino-google (If you need a specific number of points, change TARGET_SCORE to the required amount)
Currently, it’s trained to 16000.
After launching, select the required mode:
1. Just display the best run
2. Display in text form
3. Training from scratch, overwriting the best result (if you need it)
4. Allows you to select the model weight (weights — how it’s trained)
0. The output is the output
Written in Python, the data is stored in NumPy, Playwright manages the browser.
Embedded JavaScript transmits the game state to the agent and executes its actions.
Weights are stored in PyTorch (.pt) format.
The current weights have been tested 12 times, including 2 demonstration runs and 10 independent ones.
Libraries:
PyTorch (torch) — creates and trains the Dueling Double DQN neural network, saves and loads weights.
NumPy (numpy) - Generates input data for the network, stores game transitions in arrays, and selects random examples from them for training.
Playwright (playwright) - Launches Chromium and you
