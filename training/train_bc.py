"""train_bc.py — 13チーム混合リプレイの joint BC 学習 (共有trunk + 2P/4P別head)。

parse_replays.py の .npz を読み、EntityTFNetDual を学習する。
モデル/特徴の定義は submission/ を import (学習と推論で完全に同一のコード)。

学習ループの要点:
- 2P/4P バッチを交互 (順序シャッフル) に投げる = trunk 共有のマルチタスク。
  trunk は両モードの勾配で更新、各 head は自モードの勾配のみで更新。
- loss = fire BCE (mode別 pos_weight で不均衡補正) + target CE + amount CE (等重み)。
  target/amount の CE は fire=1 サンプルのみ。padding 候補は -1e9 マスク。
  loss は fp32 で計算 (-1e9 マスクが fp16 でオーバーフローするため)。
- persona 条件付け: 各サンプルの教師 sub ID を埋め込み index にして流す。
- best 保存はサンプル数加重の合算 val loss。加えて **mode別 best** も保存
  (2P と 4P で最良 epoch が違うため。提出は各 mode の best を採用した)。

データ供給は2経路:
  --data-cache <npz>  : 単一 npz を全 RAM に載せる (小〜中規模)
  --shard-dir <dir>   : .partNNN.npz を逐次読み (RAM 超過時。dataset.py)

usage (最終提出とほぼ同レシピ):
  python training/train_bc.py --shard-dir shards/ \
      --epochs 25 --batch 1024 --lr 3e-4 --clip 1.0 \
      --device cuda --amp --best-out out/joint13_d384_best.pth
"""
import os
import sys
import gc
import math
import random
import argparse
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_REPO, "submission"))

import features as feat                                              # noqa: E402
import dataset as DS                                                 # noqa: E402
from model import EntityTFNetDual, SUB_EMBED_IDS                     # noqa: E402


@dataclass
class Cfg:
    epochs: int = 25
    batch: int = 1024
    lr: float = 3e-4
    warmup_epochs: int = 3
    weight_decay: float = 0.0
    clip: float = 1.0           # 勾配ノルムクリップ (D384 + 高lr の NaN 対策)
    val_frac: float = 0.03
    seed: int = 0
    device: str = "cpu"
    amp: bool = False           # fp16 mixed precision (cuda のみ)
    gpu_resident: bool = False  # 学習データを GPU に常駐 (per-batch 転送を消す)
    resident_fp16: bool = False  # 常駐 state を半精度に (VRAM 半減)
    data_cache: str = ""
    shard_dir: str = ""
    best_out: str = ""
    outdir: str = "outputs"
    won_only: bool = True       # won フィールド持ちデータは勝ち試合の行のみ使う


def bc_loss(out, fire_target, target_idx, amount_target, target_mask,
            fire_pos_weight=1.0):
    """loss = fire BCE(pos_weight) + target CE + amount CE (等重み)。
    返り: (total, bce, ce_target, ce_amount, fire_acc, target_acc)。"""
    nt = feat.N_TARGETS
    nb = feat.N_AMOUNT_BINS
    fire_logit = out[:, 0]
    target_logits = out[:, 1:1 + nt]
    amount_logits = out[:, 1 + nt:1 + nt + nb]

    # 1) fire BCE (全サンプル) — pos_weight で fire:nofire の不均衡を補正
    pos_weight = torch.tensor(fire_pos_weight, device=fire_target.device)
    bce = F.binary_cross_entropy_with_logits(
        fire_logit, fire_target, pos_weight=pos_weight)

    # 2) target CE (fire=1 ∧ target>=0 のみ、padding 候補は -1e9 マスク)
    valid_target = (fire_target > 0.5) & (target_idx >= 0)
    n_valid = valid_target.sum().clamp(min=1.0)
    masked_logits = target_logits.masked_fill(target_mask < 0.5, -1e9)
    safe_idx = target_idx.clone()
    safe_idx[~valid_target] = 0
    ce_per = F.cross_entropy(masked_logits, safe_idx, reduction="none")
    ce_target = (ce_per * valid_target.float()).sum() / n_valid

    # 3) amount CE (fire=1 のみ)
    n_fire = fire_target.sum().clamp(min=1.0)
    amt_per = F.cross_entropy(amount_logits, amount_target, reduction="none")
    ce_amount = (amt_per * fire_target).sum() / n_fire

    total = bce + ce_target + ce_amount
    with torch.no_grad():
        fire_acc = ((torch.sigmoid(fire_logit) > 0.5).float()
                    == fire_target).float().mean()
        tpred = masked_logits.argmax(dim=1)
        target_acc = ((tpred == target_idx).float()
                      * valid_target.float()).sum() / n_valid
    return total, bce.detach(), ce_target.detach(), ce_amount.detach(), \
        fire_acc, target_acc


class _GatherLoader:
    """RAM/GPU 常駐用ローダ: 基底テンソルを複製せず、バッチ毎に index gather。
    TensorDataset(states[sel]) は部分集合コピーで RAM が倍増するのを避ける。"""

    def __init__(self, tensors, sel, batch, shuffle):
        self.t = tensors            # (s, f, t, a, mk, sb) 全長
        self.sel = sel              # この mode の行 index (基底と同 device)
        self.batch = batch
        self.shuffle = shuffle

    def __len__(self):
        return (len(self.sel) + self.batch - 1) // self.batch

    def __iter__(self):
        n = len(self.sel)
        if self.shuffle:
            order = self.sel[torch.randperm(n, device=self.sel.device)]
        else:
            order = self.sel
        for i in range(0, n, self.batch):
            idx = order[i:i + self.batch]
            yield tuple(t[idx] for t in self.t)


def _eval_mode(model, dl, pw, dev, mode):
    model.eval()
    vt = vf = vtg = vamt = 0.0
    nb = 0
    with torch.no_grad():
        for s, f, t, a, m, sb in dl:
            s, f, t, a, m = (s.to(dev), f.to(dev), t.to(dev),
                             a.to(dev), m.to(dev))
            s = s.float()       # 評価は autocast なし = fp16 保存 state を fp32 化
            o = model(s, m, mode, sb.to(dev))
            tot, _, _, cea, fa, ta = bc_loss(o, f, t, a, m, fire_pos_weight=pw)
            vt += tot.item(); vf += fa.item()
            vtg += ta.item(); vamt += cea.item()
            nb += 1
    nb = max(1, nb)
    return vt / nb, vf / nb, vtg / nb, vamt / nb


def train(cfg: Cfg):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    dev = cfg.device
    sub_lut = {sid: i for i, sid in enumerate(SUB_EMBED_IDS)}

    # ===== データ供給 =====
    streaming = bool(cfg.shard_dir)
    if streaming:
        paths = DS.find_shards(cfg.shard_dir)
        assert paths, f"shard が無い: {cfg.shard_dir}"
        assert not cfg.gpu_resident, "--shard-dir は gpu_resident 非対応"
        print(f"[shard-stream] {len(paths)} shards from {cfg.shard_dir} "
              f"(won_only={cfg.won_only})")
        stream = DS.ShardStream(paths, sub_lut, cfg.val_frac, cfg.seed,
                                cfg.batch, won_only=cfg.won_only)
        pw, tr_cnt, val_cnt, val_t = stream.scan()
        n2, n4 = tr_cnt[2], tr_cnt[4]
        n_tr = n2 + n4
        n_val = sum(val_cnt.values())
        pin = (dev != "cpu")
        va = {}
        for m in (2, 4):
            if val_t[m] is None:
                va[m] = None
                continue
            va[m] = DataLoader(TensorDataset(*val_t[m]), batch_size=cfg.batch,
                               shuffle=False, pin_memory=pin)
        tr = None
        gc.collect()
    else:
        stream = None
        assert cfg.data_cache and os.path.exists(cfg.data_cache), \
            "--data-cache <npz> か --shard-dir <dir> が必要"
        z = np.load(cfg.data_cache)
        # 使用行の選別 (shard-stream 経路と同条件):
        #   won フィールド持ちの npz は勝ち試合の行のみ / 語彙外 sub の行は警告して除外
        keep = (z["won"] > 0.5) if (cfg.won_only and "won" in z.files) \
            else np.ones(len(z["mode"]), dtype=bool)
        known = np.isin(z["sub"], np.array(sorted(sub_lut), dtype=np.int64))
        if not known.all():
            bad = sorted(set(int(v) for v in np.unique(z["sub"][~known])))
            print(f"[skip] 語彙外subの {int((~known).sum())} 行を除外 (subs: {bad[:6]})")
        keep &= known
        if not keep.all():
            print(f"[won-only/skip] {len(keep) - int(keep.sum())} 行を除外 "
                  f"({int(keep.sum())}/{len(keep)} 行を使用)")
        n = int(keep.sum())
        assert n > 0, "使用可能な行が0 (won-onlyフィルタ/語彙外sub除外の結果を確認)"
        states = torch.from_numpy(np.ascontiguousarray(z["state"][keep]))
        fires = torch.from_numpy(np.ascontiguousarray(z["fire"][keep], dtype=np.float32))
        targets = torch.from_numpy(np.ascontiguousarray(z["target"][keep], dtype=np.int64))
        amounts = torch.from_numpy(np.ascontiguousarray(z["amount"][keep], dtype=np.int64))
        masks = torch.from_numpy(np.ascontiguousarray(z["mask"][keep], dtype=np.float32))
        modes = z["mode"][keep]
        subs = torch.tensor([sub_lut[int(v)] for v in z["sub"][keep]],
                            dtype=torch.long)
        idx = np.arange(n)
        np.random.shuffle(idx)
        nv = max(1, int(n * cfg.val_frac))
        vi, ti = idx[:nv], idx[nv:]

        resident = cfg.gpu_resident and dev != "cpu"
        pin = (not resident) and dev != "cpu"
        if resident:
            st_dt = torch.float16 if cfg.resident_fp16 else torch.float32
            states = states.to(dev, dtype=st_dt)
            fires = fires.to(dev); targets = targets.to(dev)
            amounts = amounts.to(dev); masks = masks.to(dev)
            subs = subs.to(dev)
        tensors = (states, fires, targets, amounts, masks, subs)

        def _loaders(ix, shuffle):
            out = {}
            for m in (2, 4):
                sel = ix[modes[ix] == m]
                if len(sel) == 0:
                    out[m] = None
                    continue
                sel_t = torch.as_tensor(sel, dtype=torch.long,
                                        device=states.device)
                out[m] = _GatherLoader(tensors, sel_t, cfg.batch, shuffle)
            return out
        tr = _loaders(ti, True)
        va = _loaders(vi, False)

        pw = {}
        for m in (2, 4):
            sel = ti[modes[ti] == m]
            if len(sel) == 0:
                pw[m] = 1.0
                continue
            pos = max(1, int(fires[sel].sum().item()))
            pw[m] = (len(sel) - pos) / pos
        n2 = int((modes[ti] == 2).sum())
        n4 = int((modes[ti] == 4).sum())
        n_tr = len(ti)
        n_val = len(vi)
        val_cnt = {m: int((modes[vi] == m).sum()) for m in (2, 4)}

    # ===== モデル / 最適化 =====
    model = EntityTFNetDual().to(dev)
    opt = optim.Adam(model.parameters(), lr=cfg.lr,
                     weight_decay=cfg.weight_decay)
    use_amp = cfg.amp and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def lr_lambda(ep):
        if ep < cfg.warmup_epochs:
            return (ep + 1) / max(1, cfg.warmup_epochs)
        prog = (ep - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"samples: train={n_tr}[2P={n2}/4P={n4}] val={n_val} "
          f"pw2={pw[2]:.2f} pw4={pw[4]:.2f} STATE_DIM={feat.STATE_DIM}")
    print(f"model=EntityTFNetDual params={n_params:,} dev={dev} "
          f"lr={cfg.lr} clip={cfg.clip} amp={use_amp}")

    os.makedirs(cfg.outdir, exist_ok=True)
    run = f"joint_bc_{datetime.now():%Y%m%d_%H%M%S}"
    bpath = os.path.join(cfg.outdir, f"{run}_best.pth")
    mode_out = {}
    if cfg.best_out:
        stem, ext = os.path.splitext(cfg.best_out)
        mode_out = {m: f"{stem}_{m}pbest{ext}" for m in (2, 4)}
    best = float("inf")
    best_mode = {2: float("inf"), 4: float("inf")}
    best_mode_ep = {2: -1, 4: -1}

    for ep in range(cfg.epochs):
        model.train()

        def _step(m, batch):
            s, f, t, a, mk, sb = batch
            s = s.to(dev, non_blocking=pin); f = f.to(dev, non_blocking=pin)
            t = t.to(dev, non_blocking=pin); a = a.to(dev, non_blocking=pin)
            mk = mk.to(dev, non_blocking=pin); sb = sb.to(dev, non_blocking=pin)
            if not use_amp:
                s = s.float()   # autocast なしは fp16 入力不可 → fp32 化
            opt.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(s, mk, m, sb)
            # loss は fp32 (-1e9 マスクの fp16 オーバーフロー回避)
            loss = bc_loss(out.float(), f, t, a, mk,
                           fire_pos_weight=pw[m])[0]
            scaler.scale(loss).backward()
            if cfg.clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            scaler.step(opt)
            scaler.update()
            return loss.item()

        trn = 0.0
        ntb = 0
        if streaming:
            for m, batch in stream.epoch_batches(random):
                trn += _step(m, batch)
                ntb += 1
        else:
            # 2P/4P バッチを交互 (順序シャッフル) = trunk 共有マルチタスク
            seq = []
            for m in (2, 4):
                if tr[m] is not None:
                    seq += [m] * len(tr[m])
            random.shuffle(seq)
            iters = {m: iter(tr[m]) for m in (2, 4) if tr[m] is not None}
            for m in seq:
                trn += _step(m, next(iters[m]))
                ntb += 1
        sched.step()
        trn /= max(1, ntb)

        # val 頻度: 学習の 60% までは 4ep 毎、以降は毎 ep (best は後半に出る)
        do_val = (ep >= int(cfg.epochs * 0.6) or ep % 4 == 0
                  or ep == cfg.epochs - 1)
        if not do_val:
            print(f"ep {ep+1:3d} | lr {opt.param_groups[0]['lr']:.1e} "
                  f"| train {trn:.4f} | (val skip)")
            continue

        msg = []
        wsum = wtot = 0.0
        permode = {}
        for m in (2, 4):
            if va[m] is None:
                continue
            vt, vf, vtg, vamt = _eval_mode(model, va[m], pw[m], dev, m)
            cnt = val_cnt[m]
            permode[m] = vt
            wsum += vt * cnt
            wtot += cnt
            msg.append(f"{m}P[val {vt:.3f} fire {vf:.3f} tgt {vtg:.3f} "
                       f"amt {vamt:.3f}]")
        comb = wsum / max(1.0, wtot)
        tag = ""
        if comb < best:
            best = comb
            torch.save(model.state_dict(), bpath)
            tag = " <- BEST"
            if cfg.best_out:
                os.makedirs(os.path.dirname(cfg.best_out) or ".", exist_ok=True)
                torch.save(model.state_dict(), cfg.best_out)
        # mode別 best (各 mode の val 最小点)。提出は 2pbest/4pbest を採用した
        for m in (2, 4):
            if m in permode and permode[m] < best_mode[m]:
                best_mode[m] = permode[m]
                best_mode_ep[m] = ep + 1
                if mode_out:
                    torch.save(model.state_dict(), mode_out[m])
                tag += f" <-{m}Pbest"
        print(f"ep {ep+1:3d} | lr {opt.param_groups[0]['lr']:.1e} "
              f"| train {trn:.4f} | comb_val {comb:.4f} | "
              + " ".join(msg) + tag)

    print(f"\ndone. best comb_val={best:.4f} -> {bpath}")
    for m in (2, 4):
        if best_mode_ep[m] > 0:
            print(f"[mode-best] {m}P: val={best_mode[m]:.4f} @ep{best_mode_ep[m]}"
                  + (f" -> {mode_out[m]}" if mode_out else ""))
    return bpath


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--gpu-resident", action="store_true")
    ap.add_argument("--resident-fp16", action="store_true")
    ap.add_argument("--data-cache", default="", help="単一 npz (全RAM)")
    ap.add_argument("--shard-dir", default="", help=".partNNN.npz を逐次読み")
    ap.add_argument("--best-out", default="",
                    help="best 更新の度ここにも保存 (+ mode別 _2pbest/_4pbest)")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--include-losses", dest="won_only", action="store_false",
                    help="won フィールド持ちデータの負け行も学習に使う (既定=勝ちのみ)")
    a = ap.parse_args()
    train(Cfg(epochs=a.epochs, batch=a.batch, lr=a.lr, clip=a.clip,
              weight_decay=a.weight_decay, val_frac=a.val_frac, seed=a.seed,
              device=a.device, amp=a.amp, gpu_resident=a.gpu_resident,
              resident_fp16=a.resident_fp16, data_cache=a.data_cache,
              shard_dir=a.shard_dir, best_out=a.best_out, outdir=a.outdir,
              won_only=a.won_only))
