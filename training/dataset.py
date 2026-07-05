"""dataset.py — シャード逐次データ供給 (巨大データを RAM に乗せられない時用)。

背景: 教師データ全体 (7.19M turn) の state は fp32 で数十GB になり、1本の RAM
配列に結合できない環境がある。そこで parse_replays.py --shard-size の出力
(.partNNN.npz) を1個ずつ読み、train 行を mode 別バッチで供給する。

設計:
- val (既定 数%) は最初の1スキャンで RAM へ集約 → 学習中は再読み込みしない。
  train/val の行割当はシャード index と seed から決定的 (再実行で不変)。
- fire pos_weight / 件数も同じスキャンで集計。
- train は epoch ごとにシャード順をシャッフルし、各シャードの train 行を
  mode 別バッチで yield。次シャードは別スレッドで先読み (prefetch, queue=1)。
- state は保存 dtype (fp16可) のまま yield。学習側が autocast / .float() で扱う。
"""
import glob
import os
import queue
import threading

import numpy as np
import torch


def find_shards(shard_dir):
    """shard_dir 配下の *.part*.npz を再帰収集 (無ければ *.npz)。ソート安定。"""
    fs = sorted(glob.glob(os.path.join(shard_dir, "**", "*.part*.npz"),
                          recursive=True))
    if not fs:
        fs = sorted(glob.glob(os.path.join(shard_dir, "**", "*.npz"),
                              recursive=True))
    return fs


def _val_mask(n, val_frac, seed, shard_ix):
    """シャード内の各行を train/val に分ける決定的マスク (同seed・同shardで不変)。"""
    rng = np.random.RandomState((seed * 100003 + shard_ix) & 0x7FFFFFFF)
    return rng.random(n) < val_frac


class ShardStream:
    def __init__(self, paths, sub_lut, val_frac, seed, batch, prefetch=True,
                 won_only=True):
        assert paths, "shard が空"
        self.paths = list(paths)
        self.sub_lut = sub_lut          # {raw_sub_id: 埋め込みindex}
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.batch = int(batch)
        self.prefetch = prefetch
        # won_only: won フィールドを持つ shard から勝ち試合の行だけを使う (既定)。
        # 公開データセットには負け試合込みで parse した shard (old7wl 等) が
        # 含まれるため、最終モデルと同じ「勝ちのみ」条件をロード時に揃える。
        self.won_only = bool(won_only)
        self._keys = np.array(sorted(sub_lut), dtype=np.int64)
        self._vals = np.array([sub_lut[int(k)] for k in self._keys],
                              dtype=np.int64)

    def _map_sub(self, sub_raw):
        """raw sub ID → 埋め込み index (ベクトル化)。既知 sub のみ渡すこと。"""
        idx = np.searchsorted(self._keys, sub_raw)
        idx = np.clip(idx, 0, len(self._keys) - 1)
        assert np.all(self._keys[idx] == sub_raw), \
            "shard に SUB_EMBED_IDS 未登録の sub がある"
        return self._vals[idx]

    def _sub_known(self, sub_raw):
        """sub が埋め込み語彙 (SUB_EMBED_IDS) にある行のマスク。"""
        idx = np.searchsorted(self._keys, sub_raw)
        idx = np.clip(idx, 0, len(self._keys) - 1)
        return self._keys[idx] == sub_raw

    def _keep_mask(self, z, path=""):
        """使用行マスク: won_only 時は勝ち行のみ + 語彙に無い sub の行を除外。
        (公開データセットには最終学習で使わなかった sub の行が混在しうるため、
        クラッシュせず警告付きでスキップする)"""
        n = len(z["mode"])
        keep = np.ones(n, dtype=bool)
        if self.won_only and "won" in z.files:
            keep &= z["won"] > 0.5
        known = self._sub_known(z["sub"])
        if not known.all() and path:        # 報告は scan の1回のみ (path指定時)
            bad = sorted(set(int(v) for v in np.unique(z["sub"][~known])))
            print(f"[skip] {os.path.basename(path)}: 語彙外subの "
                  f"{int((~known).sum())} 行を除外 "
                  f"(subs: {bad[:6]}{'...' if len(bad) > 6 else ''})")
        return keep & known

    def _load_shard(self, ix, want_train):
        """shard ix を読み、want_train(True=train行/False=val行) を mode別 dict で返す。
        返り: {2: dict(s,f,t,a,mk,sb) or None, 4: ...}。s は保存 dtype 保持。"""
        z = np.load(self.paths[ix])
        modes = z["mode"]
        vm = _val_mask(len(modes), self.val_frac, self.seed, ix)
        split = ((~vm) if want_train else vm) & self._keep_mask(z)
        st = z["state"]
        fi = z["fire"]
        tg = z["target"]
        am = z["amount"]
        mk = z["mask"]
        out = {}
        for m in (2, 4):
            sel = split & (modes == m)
            if not sel.any():
                out[m] = None
                continue
            # sub の index 化は選別後の行のみ (語彙外subの行は split で除外済み)
            sb = self._map_sub(z["sub"][sel])
            out[m] = dict(
                s=torch.from_numpy(np.ascontiguousarray(st[sel])),
                f=torch.from_numpy(np.ascontiguousarray(fi[sel]).astype(np.float32)),
                t=torch.from_numpy(np.ascontiguousarray(tg[sel]).astype(np.int64)),
                a=torch.from_numpy(np.ascontiguousarray(am[sel]).astype(np.int64)),
                mk=torch.from_numpy(np.ascontiguousarray(mk[sel]).astype(np.float32)),
                sb=torch.from_numpy(np.ascontiguousarray(sb)),
            )
        return out

    def scan(self):
        """1パス: pos_weight / train 件数を集計し、val 行を RAM に集約。
        返り: (pw{m:float}, tr_cnt{m:int}, val_cnt{m:int}, val_t{m:tuple or None})。
        val_t[m] = (s,f,t,a,mk,sb) の連結 CPU テンソル。"""
        pos = {2: 0, 4: 0}
        cnt = {2: 0, 4: 0}
        vbuf = {m: {k: [] for k in ("s", "f", "t", "a", "mk", "sb")}
                for m in (2, 4)}
        for ix in range(len(self.paths)):
            z = np.load(self.paths[ix])
            modes = z["mode"]
            fires = z["fire"]
            vm = _val_mask(len(modes), self.val_frac, self.seed, ix)
            tr = (~vm) & self._keep_mask(z, self.paths[ix])
            for m in (2, 4):
                seltr = tr & (modes == m)
                cnt[m] += int(seltr.sum())
                pos[m] += int(fires[seltr].sum())
            vd = self._load_shard(ix, want_train=False)
            for m in (2, 4):
                if vd[m] is not None:
                    for k in vbuf[m]:
                        vbuf[m][k].append(vd[m][k])
        assert sum(cnt.values()) > 0, \
            "使用可能な行が0 (won-onlyフィルタ/語彙外sub除外の結果を確認)"
        pw = {m: ((cnt[m] - max(1, pos[m])) / max(1, pos[m]))
              if cnt[m] > 0 else 1.0 for m in (2, 4)}
        val_t = {}
        val_cnt = {}
        for m in (2, 4):
            if vbuf[m]["s"]:
                val_t[m] = tuple(torch.cat(vbuf[m][k])
                                 for k in ("s", "f", "t", "a", "mk", "sb"))
                val_cnt[m] = len(val_t[m][0])
            else:
                val_t[m] = None
                val_cnt[m] = 0
        return pw, cnt, val_cnt, val_t

    def epoch_batches(self, py_rng):
        """1 epoch 分の train バッチを (mode, (s,f,t,a,mk,sb)) で yield。
        py_rng: random.Random (シャード順 / バッチ順のシャッフルに使用)。"""
        order = list(range(len(self.paths)))
        py_rng.shuffle(order)

        if self.prefetch:
            q = queue.Queue(maxsize=1)

            def _producer():
                for ix in order:
                    q.put(self._load_shard(ix, want_train=True))
                q.put(None)

            threading.Thread(target=_producer, daemon=True).start()

            def _shards():
                while True:
                    s = q.get()
                    if s is None:
                        break
                    yield s
            shard_iter = _shards()
        else:
            shard_iter = (self._load_shard(ix, want_train=True) for ix in order)

        for shard in shard_iter:
            per = {}
            seq = []
            for m in (2, 4):
                d = shard[m]
                if d is None:
                    continue
                n = len(d["s"])
                perm = torch.randperm(n)
                per[m] = (d, perm)
                nb = (n + self.batch - 1) // self.batch
                seq += [m] * nb
            py_rng.shuffle(seq)
            ptr = {m: 0 for m in per}
            for m in seq:
                d, perm = per[m]
                i = ptr[m]
                idx = perm[i:i + self.batch]
                ptr[m] = i + self.batch
                yield m, (d["s"][idx], d["f"][idx], d["t"][idx],
                          d["a"][idx], d["mk"][idx], d["sb"][idx])
