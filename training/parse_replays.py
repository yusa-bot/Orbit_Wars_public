"""parse_replays.py — リプレイ JSON → 学習シャード (.npz)。

対象チームの**勝ち試合のみ**、その席の (盤面, 手) を BC ラベルに変換する。
特徴抽出は submission/features.py をそのまま import して使う (学習/推論で完全一致)。

出力 .npz のフィールド:
  state [N, 2385] / fire [N] / target [N] / amount [N] / mask [N, 60]
  mode [N] (2 or 4) / sub [N] (教師 submission ID — persona 条件付け用)

ラベル化:
  - fire=1: 教師がその惑星から発射したターン。発射角を候補 60 惑星に snap
    (未来位置比較・許容 15°)。候補外なら snap-fail としてサンプル破棄
    (率を報告。候補枠 20/24/16 で ~数%)。
  - amount ラベル = 実発射数 / 発射元在庫 の最近接ビン (在庫割合の座標系)。
  - fire=0: 発射しなかった所有惑星 (target=-1 / amount=0)。--nofire-keep で
    サブサンプル可 (fire:nofire の不均衡は学習側の pos_weight が補正)。

off-by-one 注意: kaggle リプレイは steps[t].observation が action[t] **適用後**の
盤面。意思決定時の盤面は steps[t-1].observation (t-1 対応なら「発射数 ≤ 在庫」が
100% 成立することで検証済み。破れた件数を align_bad として報告)。

usage:
  python training/parse_replays.py \
      --episodes episodes_data/53204000,episodes_data/53203890 \
      --team "Isaiah @ Tufa Labs" --out shards/old7.npz --shard-size 500000
"""
import os
import sys
import json
import glob
import math
import random
import argparse

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "submission"))

import features as feat                                              # noqa: E402
import physics as phys                                               # noqa: E402

# 教師発射角がどの候補狙いかを判定する許容ズレ
ANGLE_SNAP_THRESHOLD = math.radians(15.0)


def snap_angle_to_target(move_angle, sx, sy, candidates, obs, num):
    """教師の発射 angle を candidates のどれかに snap。候補外は -1。
    各候補の未来位置 (実発射数 num の艦隊速度での到達時刻) と比較する。"""
    speed = phys.get_fleet_speed(num)
    best_idx = -1
    best_diff = ANGLE_SNAP_THRESHOLD
    for i, c in enumerate(candidates):
        if c["is_padding"]:
            continue
        d = math.hypot(c["x"] - sx, c["y"] - sy)
        tt = d / max(speed, 0.1)
        fut = phys.predict_future_position(c["planet_id"], tt, obs)
        tx, ty = (c["x"], c["y"]) if fut is None else fut
        ta = math.atan2(ty - sy, tx - sx)
        diff = abs(math.atan2(math.sin(move_angle - ta),
                              math.cos(move_angle - ta)))
        if diff < best_diff:
            best_diff = diff
            best_idx = i
    return best_idx


def amount_to_class(ratio):
    """ratio (= 実発射数 / 在庫) を AMOUNT_VALUES の最近接ビン index に。"""
    r = max(0.0, min(float(feat.AMOUNT_VALUES[-1]), float(ratio)))
    return int(np.argmin(np.abs(feat.AMOUNT_VALUES - r)))


def make_target_mask(candidates):
    """候補の有効性マスク (1.0=valid, 0.0=padding)。"""
    return np.array([0.0 if c["is_padding"] else 1.0 for c in candidates],
                    dtype=np.float32)


def _flush(buf, a, st):
    """buf を1シャードとして書き出し → クリア。
    --shard-size > 0 なら .partNNN.npz 分割、それ以外は単一 .npz。
    --fp16-state で state を float16 保存 (容量半減。学習は autocast が扱う)。"""
    n = len(buf["state"])
    if n == 0:
        return
    st_dtype = np.float16 if a.fp16_state else np.float32
    path = (f"{a.out_base}.part{st['idx']:03d}.npz"
            if a.shard_size > 0 else a.out)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(
        path,
        state=np.asarray(buf["state"], dtype=st_dtype),
        fire=np.asarray(buf["fire"], dtype=np.float32),
        target=np.asarray(buf["target"], dtype=np.int64),
        amount=np.asarray(buf["amount"], dtype=np.int64),
        mask=np.asarray(buf["mask"], dtype=np.float32),
        mode=np.asarray(buf["mode"], dtype=np.int64),
        sub=np.asarray(buf["sub"], dtype=np.int64))
    st["idx"] += 1
    st["written"] += n
    print(f"[parse] shard {st['idx']-1}: {n} samples -> {os.path.basename(path)}")
    for k in buf:
        buf[k].clear()


def main(a):
    a.out_base = a.out[:-4] if a.out.endswith(".npz") else a.out
    shard_state = {"idx": 0, "written": 0}
    files = []
    for d in a.episodes.split(","):
        files += sorted(glob.glob(os.path.join(d, "*.json")))
    files = files[:a.max_eps]
    buf = {k: [] for k in ("state", "fire", "target", "amount", "mask",
                           "mode", "sub")}
    rng = random.Random(a.seed)
    used = drop_snap = kept = nofire = align_bad = 0
    n2 = n4 = 0
    for fp in files:
        sub_id = os.path.basename(os.path.dirname(fp))
        try:
            d = json.load(open(fp))
        except Exception:
            continue
        rewards = d.get("rewards") or []
        npl = len(rewards)
        if npl not in (2, 4):
            continue
        tn = (d.get("info") or {}).get("TeamNames") or []
        if a.team not in tn:
            continue
        seat = tn.index(a.team)
        steps = d.get("steps") or []
        rmax = max((r for r in rewards if isinstance(r, (int, float))),
                   default=None)
        won = (isinstance(rewards[seat], (int, float)) and rmax is not None
               and rewards[seat] == rmax)
        if not won:                       # 勝ち試合のみ (win-only filter)
            continue
        used += 1
        if npl == 2:
            n2 += 1
        else:
            n4 += 1
        for t in range(1, len(steps)):
            # 意思決定時の盤面 = steps[t-1].observation (off-by-one)
            obs = steps[t - 1][seat].get("observation") or {}
            if not obs.get("planets"):
                continue
            action = steps[t][seat].get("action") or []
            moves_dict = {m[0]: m for m in action
                          if isinstance(m, list) and len(m) == 3}
            me = obs.get("player", seat)
            cids = set(obs.get("comet_planet_ids") or [])
            try:
                ctx = feat.build_turn_context(obs, me, cids)
            except Exception:
                continue
            for p in obs["planets"]:
                if p[1] != me or p[5] < 1:
                    continue
                is_fire = p[0] in moves_dict
                if (not is_fire) and a.nofire_keep < 1.0 \
                        and rng.random() >= a.nofire_keep:
                    continue
                res = feat.extract_state(obs, p[0], cids, ctx)
                if res is None:
                    continue
                vec, cands = res
                mask = make_target_mask(cands)
                sx, sy, src_ships = p[2], p[3], p[5]
                if is_fire:
                    mv = moves_dict[p[0]]
                    anum = mv[2]
                    if anum > src_ships:    # 正対応なら起きない (対応ズレ検知)
                        align_bad += 1
                    tidx = snap_angle_to_target(mv[1], sx, sy, cands,
                                                obs=obs, num=anum)
                    if tidx < 0:
                        drop_snap += 1
                        continue
                    buf["fire"].append(1.0)
                    buf["target"].append(tidx)
                    buf["amount"].append(amount_to_class(
                        anum / feat.amount_base(src_ships)))
                    kept += 1
                else:
                    buf["fire"].append(0.0)
                    buf["target"].append(-1)   # 学習側 CE で masked out
                    buf["amount"].append(0)    # fire=0 は amount loss に寄与しない
                    nofire += 1
                buf["state"].append(vec)
                buf["mask"].append(mask)
                buf["mode"].append(npl)
                buf["sub"].append(int(sub_id) if sub_id.isdigit() else 0)
        if a.shard_size > 0 and len(buf["state"]) >= a.shard_size:
            _flush(buf, a, shard_state)
    if len(buf["state"]) > 0 or shard_state["idx"] == 0:
        _flush(buf, a, shard_state)
    n_total = shard_state["written"]
    tot = kept + drop_snap
    sf = drop_snap / tot * 100.0 if tot else 0.0
    print(f"[parse] team='{a.team}' 使用episode={used} (2P={n2}/4P={n4}, 勝ちのみ)")
    print(f"[parse] samples={n_total} kept(fire)={kept} "
          f"drop(snap-fail)={drop_snap}({sf:.1f}%) nofire={nofire} "
          f"shards={shard_state['idx']} fp16={a.fp16_state}")
    print(f"[parse] 対応ズレ検知(num>在庫): {align_bad} (正対応なら0)")
    if n_total == 0:
        print("[parse] サンプル0 — episodes/team名を確認")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True,
                    help="エピソードdir (カンマ区切りで複数可。dir名=submission ID)")
    ap.add_argument("--team", required=True, help="対象チームの表示名 (TeamNames)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nofire-keep", type=float, default=1.0,
                    help="nofire サンプルの保持率 (1.0=全部)")
    ap.add_argument("--shard-size", type=int, default=0,
                    help=">0 で N サンプル毎に .partNNN.npz へ分割 (RAM 上限対策)")
    ap.add_argument("--fp16-state", action="store_true",
                    help="state を float16 で保存 (容量半減)")
    ap.add_argument("--max-eps", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
