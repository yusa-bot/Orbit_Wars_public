# Orbit Wars — Imitation Learning of 13 Top Teams

Kaggle コンペ [Orbit Wars](https://www.kaggle.com/competitions/orbit-wars/overview) のソリューションリポジトリです。
最終順位: **151 / 4,730**。<br>
Write-up 本文: [Imitation Learning of 13 Teams — a First-Timer's Solution and Lessons](https://www.kaggle.com/competitions/orbit-wars/discussion/719001)<br>
解法に至るまでの実験の全遍歴(何を試し、何が失敗し、何を学んだか): [docs/EXP_SUMMARY.md](docs/EXP_SUMMARY.md)

![game screenshot](assets/example.png)

Orbit Wars は、太陽の周りを公転する公転惑星や停止惑星を奪い合うリアルタイム戦略ゲームです。各惑星は駐留艦数(円内の数字)と生産力(緑の `+N`)を持ち、プレイヤーは自惑星から任意の角度・艦数で艦隊を発射して、中立惑星の占領や敵惑星への攻撃、味方惑星への増援を行います。艦隊は直線移動ではなく到達までの時間がかかり、狙う惑星自体も公転で動き続けるため、迎撃には「相手が到着する頃にその惑星がどこにあるか」を予測した先読みの照準が必要です。太陽に入る軌道は艦隊が消滅するため回避も要ります。対戦は 2P・4P の2モードがあり、最終的な艦数・惑星数で勝敗が決まります。


提出したエージェントは、LB 上位 13 チームの勝ちリプレイを模倣学習(BC)した単一の **7.2M パラメータ entity transformer** で、**persona(教師ID)条件付け**を行っています。推論では、最も強い教師IDを指定し、行動の癖を固定します。軌道上の未来位置予測・迎撃解・太陽遮蔽といった物理は全てルールで precompute し、モデルは「撃つか・どの惑星へ・何隻送るか」という価値判断だけを学習します。

## Quick start

学習済み重みを同梱しているため(`submission/weights/`, 約55MB)、デモはそのまま動きます:

```sh
pip install -e .                        # torch, numpy, kaggle-environments
python scripts/run_match.py             # 公式env上で2P self-play -> replay.html
python scripts/run_match.py --mode 4p   # 4P self-play
```

`replay.html` をブラウザで開くとゲームを観戦できます。

## How it works

### Data

- 上位13チームの**勝ちリプレイのみ**(総ゲームターン数 7.19M)、参加者は全員レート1400以上。
- チームのデータセットは、JS ダイバージェンス / SMACOF による行動マップ(チーム別の fire 率・標的タイプ比・標的距離・送艦量の分布)で挙動の互換性を確認してからマージしています:

![2P team behavior map](assets/team_2p_smacof_pub.png)

- 2P モデルは13チームのデータセット、4P モデルは11チームを使用 — クラスタから大きく外れた挙動のチームは、除外する方が追加データの利得より勝りました(正確な構成は `training/configs/joint13.yaml` を参照)。

### Features (`submission/features.py`)

- token は**惑星のみ**。艦隊・彗星・時間は特徴量に畳み込みます。発射元惑星ごとの入力は `GLOBAL[45] + 候補60惑星 × [39] = 2,385` 次元。
- **回転不変設計**: 方向は「発射元→太陽」軸を基準にした相対量で表現し、絶対座標・絶対 player 番号は使いません。
- 物理はルールで precompute(`submission/physics.py`): 未来位置予測、迎撃解(不動点反復+二分法フォールバック)、太陽遮蔽判定。

### Model (`submission/model.py`)

```
obs --(per owned planet)--► x[2385] = GLOBAL[45] + 60 candidates x [39]
                                          |
                    +---------------------+-------------------+
              GLOBAL [45]                    candidates [60x39]
                    |                                  |
             ctx_proj 45-►384                   cand_proj 39-►384
             + persona sub_emb                         |
                    |                                  |
             ctx token [1x384]               cand tokens [60x384]
                    +---------------+------------------+
                                    ▼  61 tokens
                  Transformer Encoder x6  (d=384, 8 heads, FF 768)
                  shared 2P/4P trunk  = 98.5% of 7.21M params
                                    |
                     +--------------+--------------+
          [ctx_out || mean(cand_out)] = [768]   cand_out [60x384]
                     |                             |
              fire_head -► 1                target_head -► 60
              amount_head -► 8 bins                |
              (per-mode heads '2'/'4' = 0.2% of params)
                     +--------------+--------------+
                                    ▼
              greedy decode: fire if σ(fire) > 0.9 -► target argmax -► amount argmax
                                    ▼
              physics rules: intercept solve + atan2 + sun mask
                                    ▼
              move = [from_planet_id, angle, num_ships]
```

- **共有 2P/4P trunk + mode別 head**: 物理・幾何の理解は両モード共通なので trunk は全データで学習し、戦略の価値づけは敵1体/3体で異なるため head をモード別に分離しています。
- **persona 条件付け**: 全153の教師 submission に ID embedding を割り当て、文脈トークンに加算します。チームごとに矛盾するラベル(同じ盤面で違う手)を平均せず、チーム別の条件付き方策として学習するためです。推論時は最も強かった教師の ID を固定します(学習されたプロンプト)。

### What didn't work

BC の上に PPO で RL を試しましたが、手元の計算資源では出発点(BC)を上回れませんでした。1実験あたりの測定ノイズ(±15pp)が、狙っていた改善幅より大きかったためです。「まずシミュレーションのスループットを確保し、そのあとで報酬設計を反復すべきだった」という順序の教訓は、write-up の *"What didn't work: RL"* 節で詳しく書いています。

## Repository structure

```
├── submission/            # 提出したエージェント本体 (清書済み・動作確認済み)
│   ├── main.py            #   エントリ: 2P/4P自動判定、重みロード
│   ├── model.py           #   entity transformer + persona sub_emb + greedy agent
│   ├── features.py        #   特徴抽出 (2,385次元)
│   ├── physics.py         #   純物理: 未来位置 / 迎撃解 / 太陽マスク
│   └── weights/           #   学習済みcheckpoint (2P best / 4P best)
├── scripts/
│   └── run_match.py       # デモ: 公式env上でself-play -> replay.html
├── training/              # 参照用の学習パイプライン (読める状態)
│   ├── parse_replays.py   #   リプレイJSON -> 学習シャード (公開データセットの生成元)
│   ├── dataset.py         #   シャード逐次ローダ (won-onlyフィルタ / 語彙外sub除外)
│   ├── train_bc.py        #   2P/4P joint BC学習ループ
│   └── configs/joint13.yaml  # 最終runの設定と使用データの記録
├── docs/
│   ├── EXP_SUMMARY.md     # 実験の全遍歴 (試行錯誤の過程と教訓)
│   └── rule_ja.md         # ゲームルールの日本語まとめ
└── assets/                # README用画像
```

**動作保証の境界**: `submission/` と `scripts/run_match.py` はテスト済みでそのまま動作します。`training/` は実際のパイプラインを清書した参照用コードです(ローダ・学習ループは小規模データで動作確認済み)。最終学習run は G4 GPU 1枚で約13時間かかりました。

## Training pipeline (reference)

parse 済みの学習データセットを Kaggle Datasets で公開しています:
[ow-bc-lbtop-datasets](https://www.kaggle.com/datasets/yusaaihara/ow-bc-lbtop-datasets)(約38GB。`training/parse_replays.py` で公開リプレイから生成したシャード群)

```sh
# 1. parse済みデータセットを取得 (~38GB, 要Kaggle API認証)
kaggle datasets download yusaaihara/ow-bc-lbtop-datasets -p data/ --unzip

# 2. 最終モデルの構成に合わせてチームdirを選ぶ (対応表: configs/joint13.yaml)
#    データセットは最終学習で除外したチーム (audun / hober / flg新世代) も収録している
mkdir shards
cp -r data/tops/old7wl_parts data/tops/new7_parts data/tops/jake_parts ... shards/

# 3. 学習 (最終runのレシピ。約13時間)
python training/train_bc.py --shard-dir shards/ \
    --epochs 25 --batch 1024 --lr 3e-4 --clip 1.0 \
    --device cuda --amp --best-out out/joint13_d384_best.pth
```

- 一部の dir(`old7wl_parts`)は負け試合込みで parse されていますが、ローダが既定で**勝ち試合の行のみ**を使います(`--include-losses` で解除可)。モデルの語彙(153 sub)に無い sub の行も警告付きで自動スキップされるため、余剰チームを混ぜてもクラッシュはしません。
- 学習は mode 別の best checkpoint(`*_2pbest.pth` / `*_4pbest.pth`)を保存し、提出には各 mode の best epoch を採用しています。
- チーム名→データセット内 dir の対応と最終runの設定は [`training/configs/joint13.yaml`](training/configs/joint13.yaml) に記録しています。

## License

[MIT](LICENSE)
