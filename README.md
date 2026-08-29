# MP-ASL_DANTE: MRIによるCBF測定法のPython実装

以下の論文で用いられている、マルチパラメトリックASL(MP-ASL_DANTE)によるMRI脳血流(CBF)測定法のPython実装です。

> Ishida S, Kimura H, Isozaki M, et al.
> **Comparison between multiparametric arterial spin labeling and [15O]H2O positron emission tomography in patients with moyamoya disease.**
> *Magn Reson Med.* 2026;95:506–516. doi:[10.1002/mrm.70045](https://doi.org/10.1002/mrm.70045)

CBF に加えて、動脈血液量 CBVa、動脈通過時間 ATT、組織通過時間 TTT、および微小血管コンパートメント滞留時間 ΔTT(= TTT − ATT)を推定します。

## 手法の概要

### 撮像(論文 Figure 1A)

MP-ASL_DANTE は 3 つの pCASL 撮像(3D FSE stack-of-spiral 読み出し)から成ります。

| 撮像 | LD / PLD (s) | DANTE |
|---|---|---|
| Hadamardエンコード(3サブボーラス+全ボーラスの追加エンコード) | 0.96/0.70, 1.13/1.66, 1.91/2.79, 4.00/0.70 | なし |
| 同上 | 同上 | **あり** |
| Long-label long-delay (LLLD) | 4.00/3.00 | なし |

→ ボクセルあたり **9 個の信号** [DANTEなしHE×4, LLLD×1, DANTEありHE×4] が測定されます。

DANTE パルス(血管クラッシャー)は微小血管コンパートメントの信号を消去するため、DANTEなしの信号は「微小血管+組織」、DANTEありの信号は「組織のみ」を反映します。

### 2コンパートメントモデル(論文 式1–7)

ラベル効率 α=0.85、背景抑制効率 β=0.75、血液分配係数 λ=0.9、T1a=1.66 s、T1t=1.2 s として、

- ΔM_total = ΔM_mv + ΔM_tissue (式1)
- 微小血管信号 ΔM_mv:式2(τ+w < δt)/式3(δt ≤ τ+w)
- 組織信号 ΔM_tissue:式4(τ+w < δt では 0)/式5(δt ≤ τ+w)
- ΔTT = TTT − ATT (式6)、CBVa = CBF·ΔTT (式7)

(τ: LD、w: PLD、δa: ATT、δt: TTT。流出・逆流・漏出なしのプラグフローを仮定。)

### パラメータ推定(論文 Section 2.3)

シミュレーション信号(CBF 0–150 mL/100 g/min、CBVa 0.2–4.0 mL/100 g、ATT 200–3000 ms、TTT は式6–7から導出、Rician ノイズ SD 0–0.5 %M0 の51段階)で教師あり学習した 4 つの DNN が、9 信号から各パラメータを推定します。

| パラメータ | 隠れ層数 | ニューロン数 |
|---|---|---|
| CBF | 6 | 64 |
| CBVa | 2 | 256 |
| ATT | 5 | 512 |
| TTT | 5 | 512 |

活性化関数 ELU、損失 MSE、最適化 Adam、He 初期化。論文のデータセット規模は学習 15,300,000 / 検証 102,000 / テスト 510,000 サンプル。

本実装では DNN 推定(論文の手法)に加えて、同じモデルをボクセルごとに非線形最小二乗フィッティングする参照実装(`method="lsq"`、PyTorch 不要)も提供します。

## インストール

```bash
pip install numpy scipy            # コア(モデル・シミュレーション・最小二乗推定)
pip install torch                  # DNN 推定を使う場合
pip install nibabel                # NIfTI 入出力を使う場合
```

## 使い方

### 信号シミュレーション

```python
import numpy as np
from mp_asl_dante import simulate_signals, ttt_from_cbva

cbf, att, cbva = 60.0, 0.7, 1.0          # mL/100g/min, s, mL/100g
ttt = ttt_from_cbva(cbf, att, cbva)      # = att + 60*cbva/cbf [s]
signals = simulate_signals(cbf, att, ttt)  # shape (9,), M0 単位
```

### デモ(数値ファントム)

```bash
python scripts/demo_simulation.py                 # 最小二乗推定
python scripts/demo_simulation.py --models models # DNN 推定も併用
```

### DNN の学習

```bash
python scripts/train_dnns.py --out models/                # 既定 100万サンプル
python scripts/train_dnns.py --out models/ --paper-sizes  # 論文と同規模
```

### 実測データからのマップ推定

差分画像(control − label)9 ボリュームと M0 画像(NIfTI)から CBF/CBVa/ATT/TTT/ΔTT マップを生成します。

```bash
python scripts/estimate_maps.py \
    --asl asl_4d.nii.gz --m0 m0.nii.gz --mask brainmask.nii.gz \
    --out maps/ --method dnn --models models/
```

`--method lsq` を指定すると PyTorch なしで最小二乗推定を行います。出力はいずれも `cbf.nii.gz`(mL/100 g/min)、`cbva.nii.gz`(mL/100 g)、`att.nii.gz`・`ttt.nii.gz`・`dtt.nii.gz`(秒)です。

## パッケージ構成

```
mp_asl_dante/
  model.py       # 2コンパートメントモデル(式1–7)とシーケンスタイミング
  simulation.py  # 学習データ生成(一様サンプリング+Ricianノイズ)
  networks.py    # 4つの推定DNN(PyTorch)
  training.py    # 学習ループ(MSE + Adam)・モデル保存/読込
  fitting.py     # ボクセル単位の非線形最小二乗フィッティング(参照実装)
  estimation.py  # マップ推定とNIfTI入出力
scripts/         # デモ・学習・マップ推定のCLI
tests/           # 数値積分との照合を含む単体テスト
```

## 実装上の注意

- 論文の式2, 3, 5 は、pCASL の一般動態モデル(プラグフロー)から導出した符号順で実装しています(誌面の PDF からの機械抽出では項順が崩れるため)。ラベル到達前(τ+w ≤ δa)は信号を 0 とします。
- TTT の真値は CBF・ATT・CBVa から導出しますが、CBF→0 で TTT が発散するため、既定では CBF ≥ 1 mL/100 g/min でサンプリングし、TTT > 6 s のサンプルは棄却・再抽出します(`ParameterRanges` で変更可能)。
- DNN の学習ターゲットは各パラメータの範囲で [0, 1] に正規化しています。
- ATT が最短 PLD(0.70 s)より短い場合、すべての読み出し時点でラベルが微小血管コンパートメントに完全に到達しているため、式2–3 は ATT に依存しなくなります。この領域の ATT はどの推定法でも原理的に同定できません(モデル固有の性質)。
- SPM12 による位置合わせ・空間正規化や PET-CVR 解析(論文 Section 2.4–2.6)は本実装の範囲外です。
