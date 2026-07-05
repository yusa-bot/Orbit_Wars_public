"""run_match.py — 提出エージェントのデモ対戦を1コマンドで実行し、replay.html を出力する。

usage:
    python scripts/run_match.py                     # 2P self-play, seed 42
    python scripts/run_match.py --mode 4p --seed 7  # 4P self-play
    python scripts/run_match.py --out my_replay.html

公式環境 (kaggle-environments の orbit_wars) 上で submission/ のエージェント同士を
対戦させ、ブラウザで開けるリプレイ HTML を書き出す。
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "submission"))

from kaggle_environments import make   # noqa: E402

import main as submission              # noqa: E402  (submission/main.py)


def run(mode, seed, out_path):
    n_agents = 2 if mode == "2p" else 4
    # actTimeout はローカル実行の揺らぎ対策で公式既定(1s)より緩める (推論は通常 <0.3s)
    env = make("orbit_wars",
               configuration={"seed": seed, "actTimeout": 5})
    print(f"running {mode} self-play (seed={seed}) ...")
    t0 = time.time()
    env.run([submission.agent] * n_agents)
    steps = len(env.steps)
    rewards = [s["reward"] for s in env.steps[-1]]
    print(f"done: {steps} steps, rewards={rewards}, {time.time() - t0:.1f}s")

    html = env.render(mode="html")
    with open(out_path, "w") as f:
        f.write(html)
    print("replay written to:", os.path.abspath(out_path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["2p", "4p"], default="2p")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="replay.html")
    args = ap.parse_args()
    run(args.mode, args.seed, args.out)
