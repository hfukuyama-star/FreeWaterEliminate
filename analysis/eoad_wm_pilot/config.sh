# ===== 1例目の入力（ご自身のパスに書き換えてください） =====
# 拡散系（FA, MD, B0, TCK）はすべて同じ DWI 空間のもの。

SUBJECTS_DIR=/path/to/freesurfer/subjects  # FreeSurfer の SUBJECTS_DIR
SUBJ=subject01                             # その中の被験者名（recon-all 済み）

FA=/path/to/subject/dti_FA.nii.gz          # dtifit の FA
MD=/path/to/subject/dti_MD.nii.gz          # dtifit の MD
B0=/path/to/subject/b0_mean.nii.gz         # 平均 b0（位置合わせ用）
TCK=/path/to/subject/tracks.tck            # 全脳 tractogram（MRtrix3）
SIFT2_WEIGHTS=""                           # SIFT2 の重み (.txt)。無ければ空のまま
FLAIR=/path/to/subject/FLAIR.nii.gz        # FLAIR（元の空間）

# 既に白質高信号のマスク（FLAIR 空間）があれば指定。空なら自動抽出（閾値法）
WMH_MASK=""

# 白質アトラス（MNI 空間のラベル画像）と、そのラベル名の表
#  既定: FSL 付属の JHU ICBM-DTI-81（Mori/Oishi ら）。Eve アトラス (WMPM Type-II) 等に差し替え可
#  空にするとアトラス集計は行わない
WM_ATLAS='${FSLDIR}/data/atlases/JHU/JHU-ICBM-labels-1mm.nii.gz'
WM_ATLAS_LUT='${FSLDIR}/data/atlases/JHU-labels.xml'

# 出力先
OUT=/path/to/subject/eoad_wm_pilot_out

# ===== 解析パラメータ =====
ROI_DILATE=1        # seed ROI を何ボクセル膨張させて線維端点を拾うか
WMH_K=3.0           # 自動抽出: 白質内 FLAIR の median + k×(1.4826×MAD) を閾値に
WMH_MIN_MM3=20      # 自動抽出: これより小さい塊は除外
TRACT_THR=0.05      # 線維束マスク: TDI がその束の99パーセンタイル値×この値以上
