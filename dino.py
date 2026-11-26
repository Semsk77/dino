"""Агент для Wayou T-Rex Runner на основе учебного шаблона dino.py.

python dino.py                  — меню режимов
python dino.py --play           — игра в окне браузера
python dino.py --evaluate       — быстрая проверка файла trex_v4_best.pt
python dino.py --train          — обучение с демонстрациями и своим опытом
python dino.py --train --train-episodes 1000 --model trex_1000.pt
python dino.py --evaluate --model other_weights.pt  — проверка другого файла весов
"""

import argparse
import secrets
import shutil
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from playwright.sync_api import Error as PlaywrightError, sync_playwright
from torch import nn
from torch.nn import functional as F


GAME_URL = "https://wayou.github.io/t-rex-runner/"
TARGET_SCORE = 16_000
EPISODES = 1
TRAIN_EPISODES = 10
MODEL_FILE = Path(__file__).with_name("trex_v4_best.pt")
MODEL_VERSION = 4
STATE_DIM = 12
ACTION_DIM = 6
# Действия демонстратора для обучения. При проверке действует нейросеть.
DEMO = (3, 3, 3, 3, 3, 3, 3, 1, 0)

# Движок Wayou выполняет каждый кадр, проверяет столкновения и считает очки.
# В быстром режиме шаг 1/60 с игрового времени проходит без ожидания.
DRIVER = r"""
({realtime, target}) => {
    const game = Runner.instance_;
    const rex = game.tRex;
    const dt = game.msPerFrame;
    const nativeRAF = requestAnimationFrame.bind(window);
    const jumpLeads = [5, 8, 11, 14];
    let clock = dt, frames = 0, nextPaint = 0, obstacle = null;

    cancelAnimationFrame(game.raqId);
    game.raqId = 0;
    game.updatePending = false;
    game.scheduleNextUpdate = () => {};
    game.onVisibilityChange = () => {};
    Object.defineProperty(performance, 'now', {value: () => clock});

    let obstacleRandom = Math.random;
    const addObstacle = game.horizon.addNewObstacle;
    game.horizon.addNewObstacle = function (speed) {
        const saved = Math.random;
        Math.random = obstacleRandom;
        try {
            return addObstacle.call(this, speed);
        } finally {
            Math.random = saved;
        }
    };

    const key = keyCode => ({
        keyCode, type: 'keydown', target: document.body, preventDefault() {},
    });
    const space = key(32);
    const down = key(40);
    const score = () => game.distanceMeter.getActualDistance(Math.ceil(game.distanceRan));
    const done = () => game.crashed || score() >= target;
    const position = o => o.xPos - rex.xPos - rex.config.WIDTH;
    const ahead = o => o.xPos + o.width > rex.xPos + 1;
    const speed = o => Math.max(1, Math.floor(game.currentSpeed + (o.speedOffset || 0) + 1e-8));

    function kind(o) {
        if (o.typeConfig.type === 'CACTUS_SMALL') return o.size - 1;
        if (o.typeConfig.type === 'CACTUS_LARGE') return o.size + 2;
        if (o.typeConfig.type === 'PTERODACTYL') {
            if (o.yPos === 100) return 6;
            if (o.yPos === 75) return 7;
            if (o.yPos === 50) return 8;
        }
        throw Error('Неизвестный тип препятствия Wayou');
    }

    function tick() {
        clock += dt;
        game.update();
        frames++;
    }

    function pace() {
        return new Promise(resolve => {
            const wait = timestamp => {
                if (timestamp + 1 < nextPaint) {
                    nativeRAF(wait);
                    return;
                }
                nextPaint = Math.max(timestamp, nextPaint) + dt;
                resolve();
            };
            nativeRAF(wait);
        });
    }

    function read() {
        return {
            kind: obstacle ? kind(obstacle) : -1,
            x: obstacle ? position(obstacle) : 0,
            obstacleSpeed: obstacle ? speed(obstacle) : 0,
            speed: game.currentSpeed,
            score: score(),
            frames,
            crashed: game.crashed,
            reached: score() >= target,
        };
    }

    async function seek() {
        obstacle = null;
        while (!done()) {
            const closest = game.horizon.obstacles.find(ahead);
            if (closest && !rex.jumping && position(closest) <= 18 * speed(closest)) {
                obstacle = closest;
                return;
            }
            if (realtime) await pace();
            tick();
        }
    }

    async function reset(seed) {
        let rng = (seed + 0x9e3779b9) >>> 0;
        obstacleRandom = () => {
            rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
            return rng / 4294967296;
        };
        if (!game.activated) {
            game.time = clock;
            document.body.dispatchEvent(new KeyboardEvent('keydown', {
                key: ' ', code: 'Space', keyCode: 32, bubbles: true, cancelable: true,
            }));
            for (let i = 0; i < 180 && !game.activated; i++) tick();
            if (!game.activated) throw Error('Wayou Runner не запустился');
            for (let i = 0; i < Math.round(400 / dt); i++) tick();
            game.startGame();
        }
        clock = dt;
        game.horizon.obstacleHistory.length = 0;
        game.restart();
        frames = 0;
        nextPaint = 0;
        await seek();
        return read();
    }

    async function step(action) {
        if (!obstacle) throw Error('Эпизод завершён');
        const current = obstacle;
        let jumped = false;
        while (ahead(current) && !done()) {
            const lead = position(current) / speed(current);
            if (action >= 2 && !jumped && lead <= jumpLeads[action - 2]) {
                game.onKeyDown(space);
                jumped = true;
            }
            if (action === 1 && !rex.ducking && lead <= 2) game.onKeyDown(down);
            if (realtime) await pace();
            tick();
        }
        if (!done()) {
            if (rex.ducking) game.onKeyUp(down);
            if (rex.jumping) game.onKeyDown(down);
            await seek();
            game.onKeyUp(down);
        }
        return read();
    }

    window.trexAgent = {reset, step};
}
"""


class DuelingQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(STATE_DIM, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
        )
        self.value = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.advantage = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, ACTION_DIM),
        )

    def forward(self, state):
        features = self.features(state)
        advantage = self.advantage(features)
        return self.value(features) + advantage - advantage.mean(dim=-1, keepdim=True)

    @torch.inference_mode()
    def choose_action(self, state):
        return self(torch.from_numpy(state)).argmax().item()


def get_state(info):
    state = np.zeros(STATE_DIM, dtype=np.float32)
    if info["kind"] >= 0:
        state[info["kind"]] = 1
        state[-3:] = (
            info["speed"] / 13,
            info["obstacleSpeed"] / 14,
            info["x"] / (18 * info["obstacleSpeed"]),
        )
    return state


class Replay:
    def __init__(self, capacity=32_768):
        self.capacity = capacity
        self.states = np.empty((capacity, STATE_DIM), dtype=np.float32)
        self.following = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminal = np.empty(capacity, dtype=np.bool_)
        self.count = 0

    def add(self, state, action, reward, next_state, terminal):
        row = self.count % self.capacity
        self.states[row] = state
        self.actions[row] = action
        self.rewards[row] = reward
        self.following[row] = next_state
        self.terminal[row] = terminal
        self.count += 1

    def sample(self, rng, count):
        indices = rng.integers(min(self.count, self.capacity), size=count)
        return [array[indices] for array in (
            self.states, self.actions, self.rewards, self.following, self.terminal,
        )]


class DoubleDQN:
    def __init__(self, seed):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.online = DuelingQ()
        self.target = DuelingQ().eval().requires_grad_(False)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=0.001)
        self.demo = Replay()
        self.experience = Replay()
        self.updates = 0

    def learn(self, updates):
        for _ in range(updates):
            demo_count = 64 if self.experience.count else 128
            batch = self.demo.sample(self.rng, demo_count)
            if self.experience.count:
                own = self.experience.sample(self.rng, 128 - demo_count)
                batch = [np.concatenate((a, b)) for a, b in zip(batch, own)]
            states, actions, rewards, following, terminal = map(torch.from_numpy, batch)

            all_q = self.online(states)
            chosen_q = all_q.gather(1, actions[:, None]).squeeze(1)
            with torch.no_grad():
                next_actions = self.online(following).argmax(dim=1, keepdim=True)
                next_q = self.target(following).gather(1, next_actions).squeeze(1)
                targets = rewards + 0.92 * next_q.masked_fill(terminal, 0)

            td_loss = F.smooth_l1_loss(chosen_q, targets)
            margin = 0.9 * (1 - F.one_hot(actions[:demo_count], ACTION_DIM))
            demo_loss = ((all_q[:demo_count] + margin).amax(1) - chosen_q[:demo_count]).mean()
            loss = td_loss + 1.2 * demo_loss
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.online.parameters(), 5)
            self.optimizer.step()
            self.updates += 1
            if self.updates % 80 == 0:
                self.target.load_state_dict(self.online.state_dict())


def start_game(page, seed):
    return page.evaluate("seed => trexAgent.reset(seed)", seed % 2**32)


def run_game(page, seed, policy, replay=None):
    info = start_game(page, seed)
    while not (info["crashed"] or info["reached"]):
        state = get_state(info)
        action = policy(state, info)
        next_info = page.evaluate("action => trexAgent.step(action)", action)
        if replay is not None and not next_info["reached"]:
            gain = next_info["score"] - info["score"]
            crashed = next_info["crashed"]
            reward = -8.0 if crashed else 0.5 + gain / 30
            replay.add(state, action, reward, get_state(next_info), crashed)
        info = next_info
    return info


def evaluate(page, model, seed, count):
    model.eval()
    results = []
    for index in range(count):
        episode_seed = (seed + index) % 2**32
        print(f"Запускаем игру №{index + 1}, seed={episode_seed}", flush=True)
        result = run_game(page, episode_seed, lambda state, _: model.choose_action(state))
        status = "цель достигнута" if result["reached"] else "столкновение"
        print(
            f"Игровой счёт: {result['score']} очков | "
            f"Кадры: {result['frames']} | {status}",
            flush=True,
        )
        results.append(result)
    print(f"Цель достигнута в {sum(r['reached'] for r in results)}/{count} игр.", flush=True)
    return results


def train(page, args):
    agent = DoubleDQN(args.seed)
    started = time.perf_counter()
    for index in range(2):
        result = run_game(page, args.seed + index, lambda _, info: DEMO[info["kind"]], agent.demo)
        print(f"Демонстрация {index + 1}: {result['score']} очков", flush=True)
    if agent.demo.count == 0:
        raise RuntimeError("Увеличьте --target-score для сбора переходов")

    agent.learn(500)
    for index in range(args.train_episodes):
        epsilon = max(0.015, 0.06 * (1 - index / args.train_episodes))

        def explore(state, _):
            if agent.rng.random() < epsilon:
                return int(agent.rng.integers(ACTION_DIM))
            return agent.online.choose_action(state)

        result = run_game(page, args.seed + 10_000 + index, explore, agent.experience)
        agent.learn(45)
        print(f"Обучение {index + 1}/{args.train_episodes}: {result['score']} очков", flush=True)

    print(f"Обучение заняло {time.perf_counter() - started:.1f} с.", flush=True)
    results = evaluate(page, agent.online, args.seed + 1_000_000, args.eval_episodes or 3)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.model.with_suffix(args.model.suffix + ".tmp")
    torch.save({
        "version": MODEL_VERSION,
        "model": agent.online.state_dict(),
        "validation_scores": [game["score"] for game in results],
    }, temporary)
    temporary.replace(args.model)
    print(f"Веса сохранены в {args.model}", flush=True)
    return results


def open_game(browser):
    page = browser.new_page(viewport={"width": 1000, "height": 700})
    page.route("https://fonts.googleapis.com/**", lambda route: route.abort())

    def fetch(route):
        with urlopen(route.request.url, timeout=15) as response:
            route.fulfill(
                status=response.status,
                content_type=response.headers.get("Content-Type", "application/octet-stream"),
                body=response.read(),
            )

    page.route(GAME_URL + "**", fetch)
    response = page.goto(GAME_URL, wait_until="load", timeout=30_000)
    if response is not None and not response.ok:
        raise RuntimeError(f"Wayou Runner вернул HTTP {response.status}")
    page.wait_for_function(
        "window.Runner?.instance_?.distanceMeter && Runner.imageSprite?.naturalWidth"
    )
    return page


def load_model(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Файл весов {path} не найден. Положите trex_v4_best.pt рядом с dino.py "
            "или запустите python dino.py --train."
        )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != MODEL_VERSION:
        raise ValueError("Для этого агента требуются веса v4")
    model = DuelingQ()
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def build_parser():
    parser = argparse.ArgumentParser(description="Dueling Double DQN для Wayou T-Rex Runner")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Обучить новую сеть")
    mode.add_argument("--evaluate", action="store_true", help="Быстрая проверка без окна")
    mode.add_argument("--play", action="store_true", help="Показать игру в браузере")
    parser.add_argument(
        "--model", type=Path, default=MODEL_FILE, help="Путь к весам для чтения или записи"
    )
    parser.add_argument("--target-score", type=int, default=TARGET_SCORE)
    parser.add_argument(
        "--train-episodes", type=int, default=TRAIN_EPISODES,
        help="Число обучающих забегов агента после двух демонстраций",
    )
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--seed", type=int, help="Задать воспроизводимую серию препятствий")
    return parser


def menu_arguments():
    print(
        "\nT-Rex Runner\n"
        "1. Смотреть игру в браузере\n"
        "2. Быстро проверить trex_v4_best.pt\n"
        "3. Обучить с нуля и сохранить trex_v4_best.pt\n"
        "4. Быстро проверить другой файл весов\n"
        "0. Выход"
    )
    modes = {"1": "--play", "2": "--evaluate"}
    while True:
        choice = input("Выберите режим: ").strip()
        if choice == "0":
            return None
        if choice in modes:
            return [modes[choice]]
        if choice == "3":
            while True:
                entered = input(f"Обучающих эпизодов [{TRAIN_EPISODES}]: ").strip()
                try:
                    count = int(entered or TRAIN_EPISODES)
                except ValueError:
                    count = 0
                if count > 0:
                    return ["--train", "--train-episodes", str(count)]
                print("Введите положительное целое число.")
        if choice == "4":
            path = input("Путь к файлу .pt (Enter — назад): ").strip()
            if len(path) >= 2 and path[0] == path[-1] and path[0] in {"'", '"'}:
                path = path[1:-1]
            if path:
                return ["--evaluate", f"--model={path}"]
        else:
            print("Введите 0, 1, 2, 3 или 4.")


def run_mode(parser, args):
    if args.seed is None:
        args.seed = 42 if args.train else secrets.randbits(32)
    if not 1 <= args.target_score <= 99_999 or not 0 <= args.seed < 2**32:
        parser.error("Укажите игровой порог от 1 до 99999 и seed от 0 до 2³²−1")
    if args.train_episodes < 1:
        parser.error("--train-episodes должно быть положительным")
    if args.eval_episodes is not None and args.eval_episodes < 1:
        parser.error("--eval-episodes должно быть положительным")

    visible = not (args.train or args.evaluate)
    torch.set_num_threads(1)
    print(f"Открываем Wayou T-Rex Runner. Цель — {args.target_score} игровых очков.", flush=True)
    try:
        model = None if args.train else load_model(args.model)
        with sync_playwright() as playwright:
            chromium = playwright.chromium
            executable = None
            channel = None
            if not Path(chromium.executable_path).is_file():
                executable = shutil.which("chromium") or shutil.which("chromium-browser")
                if executable is None:
                    channel = "chrome"
            browser = chromium.launch(
                headless=not visible,
                executable_path=executable,
                channel=channel,
                args=["--mute-audio"],
            )
            try:
                page = open_game(browser)
                page.evaluate(DRIVER, {"realtime": visible, "target": args.target_score})
                if args.train:
                    results = train(page, args)
                else:
                    results = evaluate(page, model, args.seed, args.eval_episodes or EPISODES)
                    if visible:
                        page.wait_for_timeout(3_000)
            finally:
                browser.close()
    except (PlaywrightError, OSError, RuntimeError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr, flush=True)
        return 1
    return 0 if all(game["reached"] for game in results) else 2


def main():
    parser = build_parser()
    try:
        if sys.argv[1:]:
            return run_mode(parser, parser.parse_args())

        while True:
            arguments = menu_arguments()
            if arguments is None:
                return 0
            run_mode(parser, parser.parse_args(arguments))
    except EOFError:
        return 0
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
