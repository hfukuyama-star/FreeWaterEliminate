# EOAD 関連皮質 → 白質線維束と FLAIR 白質高信号（1例パイロット）

頭頂・側頭・頭頂葉内側面・海馬に端点をもつ線維束を本人の全脳 tractogram から取り出し、
FLAIR 白質高信号がそれらの線維束にどれだけ乗っているかを、対照の線維束（中心前回・V1）と比べる。

## 必要なもの
- FreeSurfer（recon-all 済みの被験者）、FSL、MRtrix3
- python3: `pip install nibabel numpy scipy matplotlib`
- 入力: FA, MD, 平均 b0, 全脳 tractogram (.tck)、（任意）SIFT2 の重み、FLAIR

## 実行
1. `config.sh` のパスを書き換える
2. `bash run_pilot.sh config.sh`

## 処理の流れ
| 段階 | 内容 |
|---|---|
| 1 | b0 と FLAIR をそれぞれ FreeSurfer の T1 に bbregister で位置合わせ |
| 2 | aparc+aseg を DWI 空間へ写し、6群 × 左右の seed ROI を作る |
| 3 | `tckedit -include ROI -ends_only` で端点が ROI にある線維を抽出し、`tckmap` で TDI を作る |
| 4 | FLAIR の脳抽出とバイアス補正（bet, fast） |
| 5 | TDI・FA・MD・aparc+aseg を FLAIR 空間へ |
| 6 | 白質アトラス（既定: JHU ICBM-DTI-81）を FA→FMRIB58 の逆変換で FLAIR 空間へ |
| 7 | 白質高信号の抽出、線維束ごとの定量、アトラスのラベル番号別の集計、作図 |

## seed 群（Desikan-Killiany）
- 外側頭頂: inferiorparietal, superiorparietal, supramarginal
- 外側側頭: superiortemporal, middletemporal, inferiortemporal, bankssts
- 頭頂葉内側: precuneus, posteriorcingulate, isthmuscingulate
- 海馬: aseg 17 / 53
- 対照: precentral（運動）, pericalcarine（V1）

## 出力 (`$OUT/results`)
- `tract_wmh_summary.csv` — 線維束ごとの体積、白質高信号の体積と割合（TDI 重み付きも）、NAWM と高信号内の FA・MD
- `tract_by_atlas_label.csv` — 各線維束が通る白質アトラスのラベル番号と TDI 割合、その中の白質高信号の体積
- `wmh_by_tract.png` — 線維束ごとの白質高信号割合（対照と大脳白質全体との比較）
- `tract_wmh_montage.png` — 軸位断で線維密度（色）と白質高信号（赤線）を重ねた図
- `wmh_mask.nii.gz`, `tract_*.nii.gz` — fsleyes 等での確認用

## 確認すべき点
- 位置合わせ: 実行の最後に表示される `tkregister2` コマンドで目視確認
- 白質高信号の自動抽出は簡易な閾値法（`WMH_K`）。過不足があれば `WMH_K` を調整するか、
  手作業や LST などで作ったマスクを `WMH_MASK` に指定する
- 線維束の範囲は `TRACT_THR` に依存する（0.02〜0.1 程度で結果が安定するか確認）
- 病変部では追跡が途切れるため、本人の線維束は病変を避けて描かれることがある
- アトラスのラベル番号と名前の対応は使用するアトラスの表で確認する
  （FSL の JHU XML は index = 画像値として読む）
