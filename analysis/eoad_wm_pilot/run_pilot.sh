#!/usr/bin/env bash
# EOAD 関連皮質から白質への線維束と FLAIR 白質高信号の重なりを調べる 1例パイロット
# 必要: FreeSurfer (recon-all 済み), FSL, MRtrix3, python3 (nibabel numpy scipy matplotlib)
# 使い方: bash run_pilot.sh config.sh
set -euo pipefail

CFG=${1:-"$(dirname "$0")/config.sh"}
source "$CFG"
export SUBJECTS_DIR
HERE="$(cd "$(dirname "$0")" && pwd)"
FS="$SUBJECTS_DIR/$SUBJ"
[ -f "$FS/mri/aparc+aseg.mgz" ] || { echo "aparc+aseg.mgz が見つかりません: $FS"; exit 1; }

mkdir -p "$OUT"/{reg,roi_dwi,tracts,flair,qc,results}
cd "$OUT"
log() { echo "[$(date +%H:%M:%S)] $*"; }

# ---------- 1. DWI(b0) と FLAIR を FreeSurfer の T1 に位置合わせ (bbregister) ----------
if [ ! -f reg/dwi2fs.lta ]; then
  log "1a. b0 → T1 (bbregister --dti)"
  bbregister --s "$SUBJ" --mov "$B0" --reg reg/dwi2fs.lta --dti --init-coreg
fi
if [ ! -f reg/flair2fs.lta ]; then
  log "1b. FLAIR → T1 (bbregister --t2)"
  bbregister --s "$SUBJ" --mov "$FLAIR" --reg reg/flair2fs.lta --t2 --init-coreg
fi
# DWI → FLAIR の直接変換を合成
mri_concatenate_lta -invert2 reg/dwi2fs.lta reg/flair2fs.lta reg/dwi2flair.lta

# ---------- 2. aparc+aseg を DWI 空間へ写し、seed ROI を作成 ----------
log "2. aparc+aseg を DWI 空間へ変換し seed ROI を作成"
mri_vol2vol --mov "$B0" --targ "$FS/mri/aparc+aseg.mgz" --lta reg/dwi2fs.lta \
            --inv --interp nearest --o roi_dwi/aparc+aseg.nii.gz
python3 "$HERE/pilot_analysis.py" rois --aparc roi_dwi/aparc+aseg.nii.gz --out roi_dwi

# ---------- 3. 各 ROI に端点をもつ線維を抽出し、線維密度マップ (TDI) を作成 ----------
log "3. 線維抽出と TDI 作成"
for f in roi_dwi/seed_*.nii.gz; do
  n=$(basename "$f" .nii.gz); n=${n#seed_}
  maskfilter "$f" dilate -npass "$ROI_DILATE" tracts/"$n"_roi.nii.gz -force -quiet
  if [ -n "$SIFT2_WEIGHTS" ]; then
    tckedit "$TCK" tracts/"$n".tck -include tracts/"$n"_roi.nii.gz -ends_only \
            -tck_weights_in "$SIFT2_WEIGHTS" -tck_weights_out tracts/"$n"_w.txt -force -quiet
    tckmap tracts/"$n".tck -template "$FA" -tck_weights_in tracts/"$n"_w.txt \
           tracts/"$n"_tdi.nii.gz -force -quiet
  else
    tckedit "$TCK" tracts/"$n".tck -include tracts/"$n"_roi.nii.gz -ends_only -force -quiet
    tckmap tracts/"$n".tck -template "$FA" tracts/"$n"_tdi.nii.gz -force -quiet
  fi
  echo "   $n: $(tckinfo -count tracts/"$n".tck | awk '/actual count/{print $NF}') streamlines"
done

# ---------- 4. FLAIR のバイアス補正 ----------
log "4. FLAIR の脳抽出・バイアス補正"
bet "$FLAIR" flair/flair_brain -f 0.4 -R -m
fast -t 2 -n 3 -B -o flair/flair flair/flair_brain     # → flair/flair_restore

# ---------- 5. TDI・FA・MD・aseg を FLAIR 空間へ ----------
log "5. 各マップを FLAIR 空間へ変換"
REF=flair/flair_restore.nii.gz
for f in tracts/*_tdi.nii.gz; do
  mri_vol2vol --mov "$f" --targ $REF --lta reg/dwi2flair.lta --trilin --o flair/$(basename "$f")
done
mri_vol2vol --mov "$FA" --targ $REF --lta reg/dwi2flair.lta --trilin --o flair/FA.nii.gz
mri_vol2vol --mov "$MD" --targ $REF --lta reg/dwi2flair.lta --trilin --o flair/MD.nii.gz
mri_vol2vol --mov "$FLAIR" --targ "$FS/mri/aparc+aseg.mgz" --lta reg/flair2fs.lta \
            --inv --interp nearest --o flair/aparc+aseg.nii.gz

# ---------- 6. 白質アトラス (MNI) を FLAIR 空間へ（FA → FMRIB58 の非線形変換経由） ----------
ATLAS_ARGS=()
if [ -n "${WM_ATLAS:-}" ]; then
  WM_ATLAS=$(eval echo "$WM_ATLAS"); WM_ATLAS_LUT=$(eval echo "${WM_ATLAS_LUT:-}")
  log "6. 白質アトラスを FLAIR 空間へ変換: $(basename "$WM_ATLAS")"
  if [ ! -f reg/std2fa_warp.nii.gz ]; then
    flirt -in "$FA" -ref "$FSLDIR/data/standard/FMRIB58_FA_1mm" -omat reg/fa2std.mat -dof 12
    fnirt --in="$FA" --aff=reg/fa2std.mat --config=FA_2_FMRIB58_1mm \
          --cout=reg/fa2std_warp --iout=qc/fa_in_mni
    invwarp -w reg/fa2std_warp -r "$FA" -o reg/std2fa_warp
  fi
  applywarp -i "$WM_ATLAS" -r "$FA" -w reg/std2fa_warp --interp=nn -o roi_dwi/wm_atlas
  mri_vol2vol --mov roi_dwi/wm_atlas.nii.gz --targ $REF --lta reg/dwi2flair.lta \
              --interp nearest --o flair/wm_atlas.nii.gz
  ATLAS_ARGS=(--atlas flair/wm_atlas.nii.gz --atlas-lut "$WM_ATLAS_LUT")
fi

# ---------- 7. 白質高信号の抽出・定量・作図 ----------
log "7. 定量と作図"
python3 "$HERE/pilot_analysis.py" analyze --dir "$OUT" ${ATLAS_ARGS[@]+"${ATLAS_ARGS[@]}"} \
  ${WMH_MASK:+--wmh-mask "$WMH_MASK"} \
  --wmh-k "$WMH_K" --wmh-min-mm3 "$WMH_MIN_MM3" --tract-thr "$TRACT_THR"

log "完了: $OUT/results を確認してください"
echo "位置合わせの確認: tkregister2 --mov $FLAIR --reg $OUT/reg/flair2fs.lta --surf"
echo "                  tkregister2 --mov $B0 --reg $OUT/reg/dwi2fs.lta --surf"
