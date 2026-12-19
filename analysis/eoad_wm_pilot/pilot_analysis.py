#!/usr/bin/env python3
"""EOAD 関連皮質 → 白質線維束と FLAIR 白質高信号の重なり（1例パイロット）

サブコマンド
  rois     : DWI 空間の aparc+aseg から seed ROI（群 × 左右）を作る
  analyze  : FLAIR 空間で白質高信号を抽出し、線維束ごとに定量・作図する
"""
import argparse
import csv
import os
import sys

import numpy as np
import nibabel as nib
from scipy import ndimage

# ---- seed 群の定義（Desikan-Killiany の番号。左 = 1000+, 右 = 2000+） ----
DK = dict(bankssts=1, inferiorparietal=8, inferiortemporal=9, isthmuscingulate=10,
          middletemporal=15, pericalcarine=21, posteriorcingulate=23, precentral=24,
          precuneus=25, superiorparietal=29, superiortemporal=30, supramarginal=31)

GROUPS = {  # name: (表示名, 色, 種別, {hemi: [labels]})
    "latParietal": ("外側頭頂 (上・下頭頂小葉, 縁上回)", "#3cc0dc", "target",
                    ["inferiorparietal", "superiorparietal", "supramarginal"]),
    "latTemporal": ("外側側頭 (上・中・下側頭回, STS)", "#e8c33c", "target",
                    ["superiortemporal", "middletemporal", "inferiortemporal", "bankssts"]),
    "medParietal": ("頭頂葉内側 (楔前部, 後帯状回, 峡部)", "#3a9a96", "target",
                    ["precuneus", "posteriorcingulate", "isthmuscingulate"]),
    "hippocampus": ("海馬", "#d6477e", "target", "HIPPO"),
    "ctrlMotor":   ("対照: 中心前回", "#f08c28", "control", ["precentral"]),
    "ctrlVisual":  ("対照: 鳥距溝周囲 (V1)", "#9b59b6", "control", ["pericalcarine"]),
}
HIPPO = {"L": [17], "R": [53]}
WM_LABELS = [2, 41, 77, 251, 252, 253, 254, 255]   # 大脳白質 + WM hypointensities + 脳梁


def group_labels(spec, hemi):
    if spec == "HIPPO":
        return HIPPO[hemi]
    base = 1000 if hemi == "L" else 2000
    return [base + DK[n] for n in spec]


# ------------------------------------------------------------------ rois
def cmd_rois(a):
    img = nib.load(a.aparc)
    lab = np.asarray(img.dataobj).astype(np.int32)
    os.makedirs(a.out, exist_ok=True)
    for g, (_, _, _, spec) in GROUPS.items():
        for h in ("L", "R"):
            m = np.isin(lab, group_labels(spec, h))
            if m.sum() == 0:
                print(f"  警告: {g}_{h} の ROI が空です", file=sys.stderr)
            nib.save(nib.Nifti1Image(m.astype(np.uint8), img.affine), f"{a.out}/seed_{g}_{h}.nii.gz")
            print(f"  seed_{g}_{h}: {int(m.sum())} voxels")


# ------------------------------------------------------------------ analyze
def load(path, ref=None):
    img = nib.as_closest_canonical(nib.load(path))
    d = np.asarray(img.dataobj, dtype=np.float32)
    if ref is not None and d.shape != ref.shape:
        sys.exit(f"形状が一致しません: {path} {d.shape} vs {ref.shape}")
    return img, d


def auto_wmh(flair, wm, k, min_vox):
    v = flair[wm & (flair > 0)]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    thr = med + k * mad
    wmh = wm & (flair > thr)
    lab, n = ndimage.label(wmh)
    if n:
        sizes = ndimage.sum(wmh, lab, range(1, n + 1))
        wmh = np.isin(lab, np.where(sizes >= min_vox)[0] + 1)
    return wmh, thr


def cmd_analyze(a):
    D = a.dir
    fimg, flair = load(f"{D}/flair/flair_restore.nii.gz")
    _, aseg = load(f"{D}/flair/aparc+aseg.nii.gz", flair)
    _, FA = load(f"{D}/flair/FA.nii.gz", flair)
    _, MD = load(f"{D}/flair/MD.nii.gz", flair)
    vox_ml = float(np.prod(fimg.header.get_zooms()[:3])) / 1000.0
    wm = np.isin(aseg.astype(np.int32), WM_LABELS)

    if a.wmh_mask:
        _, wmh = load(a.wmh_mask, flair)
        wmh = (wmh > 0.5) & wm
        how = f"指定マスク {a.wmh_mask}"
    else:
        wmh, thr = auto_wmh(flair, wm, a.wmh_k, max(1, int(round(a.wmh_min_mm3 / (vox_ml * 1000)))))
        how = f"自動 (閾値 {thr:.1f}, k={a.wmh_k})"
    out = f"{D}/results"
    os.makedirs(out, exist_ok=True)
    nib.save(nib.Nifti1Image(wmh.astype(np.uint8), fimg.affine), f"{out}/wmh_mask.nii.gz")
    print(f"白質高信号: {wmh.sum() * vox_ml:.2f} ml  [{how}]")

    rows, tdis = [], {}
    def metrics(name, label, kind, mask, w=None):
        r = dict(tract=name, label=label, kind=kind,
                 tract_ml=mask.sum() * vox_ml, wmh_ml=(mask & wmh).sum() * vox_ml)
        r["wmh_pct"] = 100 * r["wmh_ml"] / r["tract_ml"] if r["tract_ml"] else np.nan
        r["wmh_pct_tdi_weighted"] = (100 * (w * wmh).sum() / w.sum()) if w is not None and w.sum() else r["wmh_pct"]
        naw = mask & ~wmh
        r["FA_nawm"] = float(FA[naw].mean()) if naw.any() else np.nan
        r["MD_nawm"] = float(MD[naw].mean()) if naw.any() else np.nan
        r["FA_wmh"] = float(FA[mask & wmh].mean()) if (mask & wmh).any() else np.nan
        r["MD_wmh"] = float(MD[mask & wmh].mean()) if (mask & wmh).any() else np.nan
        rows.append(r)

    for g, (label, _, kind, _) in GROUPS.items():
        for h in ("L", "R"):
            p = f"{D}/flair/{g}_{h}_tdi.nii.gz"
            if not os.path.exists(p):
                print(f"  見つかりません: {p}", file=sys.stderr); continue
            _, t = load(p, flair)
            t = np.clip(t, 0, None) * wm
            nz = t[t > 0]
            mask = t >= a.tract_thr * np.percentile(nz, 99) if nz.size else np.zeros_like(wm)
            mask &= wm
            tdis[(g, h)] = t / (np.percentile(nz, 99) if nz.size else 1)
            nib.save(nib.Nifti1Image(mask.astype(np.uint8), fimg.affine), f"{out}/tract_{g}_{h}.nii.gz")
            metrics(f"{g}_{h}", f"{label} {'左' if h == 'L' else '右'}", kind, mask, t)
    metrics("allWM", "大脳白質全体", "reference", wm)

    keys = list(rows[0].keys())
    with open(f"{out}/tract_wmh_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(f"  {r['tract']:<15} 束 {r['tract_ml']:7.1f} ml  WMH {r['wmh_ml']:6.2f} ml "
              f"({r['wmh_pct']:5.2f}%, TDI重み {r['wmh_pct_tdi_weighted']:5.2f}%)  "
              f"NAWM FA {r['FA_nawm']:.3f}")
    if a.atlas:
        atlas_table(out, a.atlas, a.atlas_lut, flair, wmh, tdis, a.tract_thr, vox_ml)
    figures(out, flair, wm, wmh, tdis, rows)
    print(f"出力: {out}")


# ------------------------------------------------------------------ atlas
def read_lut(path):
    """ラベル番号 → 名前。FSL の atlas XML か「番号 名前」形式のテキスト。"""
    if not path or not os.path.exists(path):
        return {}
    if path.endswith(".xml"):
        import xml.etree.ElementTree as ET
        labs = ET.parse(path).getroot().iter("label")
        labs = [(int(l.get("index")), (l.text or "").strip()) for l in labs]
        # JHU の XML は index 0 = Unclassified で 値 = index。そうでなければ 値 = index + 1
        off = 0 if labs and labs[0][0] == 0 and "unclass" in labs[0][1].lower() else 1
        return {i + off: n for i, n in labs}
    lut = {}
    for line in open(path, encoding="utf-8", errors="ignore"):
        s = line.strip().split(None, 1)
        if len(s) == 2 and s[0].isdigit():
            lut[int(s[0])] = s[1]
    return lut


def atlas_table(out, atlas_path, lut_path, flair, wmh, tdis, thr, vox_ml):
    _, at = load(atlas_path, flair)
    at = np.rint(at).astype(np.int32)
    lut = read_lut(lut_path)
    rows = []
    for (g, h), t in tdis.items():
        mask = t >= thr
        tot = t[mask].sum()
        for lab in np.unique(at[mask]):
            if lab == 0:
                continue
            m = mask & (at == lab)
            rows.append(dict(tract=f"{g}_{h}", label_no=int(lab), label_name=lut.get(int(lab), ""),
                             voxels_ml=round(m.sum() * vox_ml, 3),
                             pct_of_tract_tdi=round(float(100 * t[m].sum() / tot), 2) if tot else 0.0,
                             wmh_ml=round((m & wmh).sum() * vox_ml, 3)))
    rows.sort(key=lambda r: (r["tract"], -r["pct_of_tract_tdi"]))
    with open(f"{out}/tract_by_atlas_label.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["tract"])
        w.writeheader(); w.writerows(rows)
    print("\n各線維束が通る白質アトラスのラベル（TDI 割合の上位5）")
    for tr in dict.fromkeys(r["tract"] for r in rows):
        top = [r for r in rows if r["tract"] == tr][:5]
        print(f"  {tr:<15} " + ", ".join(f"{r['label_no']}({r['label_name'] or '-'}) {r['pct_of_tract_tdi']}%"
                                         for r in top))


# ------------------------------------------------------------------ figures
def figures(out, flair, wm, wmh, tdis, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN",
                                   "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]

    # 1) 棒グラフ: TDI 重み付き WMH 割合
    tr = [r for r in rows if r["kind"] != "reference"]
    ref = [r for r in rows if r["kind"] == "reference"][0]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(tr))
    cols = [GROUPS[r["tract"][:-2]][1] for r in tr]
    ax.bar(x, [r["wmh_pct_tdi_weighted"] for r in tr], color=cols,
           hatch=["//" if r["kind"] == "control" else "" for r in tr], edgecolor="k", lw=.5)
    ax.axhline(ref["wmh_pct"], ls="--", c="k", lw=1, label=f"大脳白質全体 {ref['wmh_pct']:.2f}%")
    ax.set_xticks(x, [r["tract"].replace("_", "\n") for r in tr], fontsize=9)
    ax.set_ylabel("線維束内の白質高信号の割合 (%)\n(TDI 重み付き)")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("各線維束に含まれる FLAIR 白質高信号（斜線 = 対照）")
    fig.tight_layout(); fig.savefig(f"{out}/wmh_by_tract.png", dpi=200); plt.close(fig)

    # 2) 軸位断モンタージュ: 群ごとの線維密度 + WMH 輪郭
    zs = np.where(wm.any(axis=(0, 1)))[0]
    sl = np.linspace(zs[0] + .25 * (zs[-1] - zs[0]), zs[0] + .85 * (zs[-1] - zs[0]), 6).astype(int)
    lo, hi = np.percentile(flair[flair > 0], [1, 99.5])
    names = list(GROUPS)
    fig, axs = plt.subplots(len(names), len(sl), figsize=(2.3 * len(sl), 2.6 * len(names)))
    for i, g in enumerate(names):
        label, color, kind, _ = GROUPS[g]
        dens = np.maximum(tdis.get((g, "L"), 0 * flair), tdis.get((g, "R"), 0 * flair))
        for j, z in enumerate(sl):
            ax = axs[i, j]
            base = np.clip((flair[:, :, z] - lo) / (hi - lo), 0, 1)
            rgb = np.repeat(base[..., None], 3, -1)
            al = np.clip(dens[:, :, z], 0, 1)[..., None] * .85
            rgb = rgb * (1 - al) + np.array(to_rgb(color)) * al
            ax.imshow(np.clip(rgb[::-1].transpose(1, 0, 2), 0, 1), origin="lower")       # 放射線学的表示
            if wmh[:, :, z].any():
                ax.contour(wmh[::-1, :, z].T, levels=[.5], colors="red", linewidths=.7)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(f"z = {z}", fontsize=9)
            if j == 0:
                ax.set_ylabel(label, fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle("線維密度（色）と FLAIR 白質高信号（赤線）  ※向かって左が右半球", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(f"{out}/tract_wmh_montage.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("rois"); r.add_argument("--aparc", required=True); r.add_argument("--out", required=True)
    an = sp.add_parser("analyze")
    an.add_argument("--dir", required=True)
    an.add_argument("--wmh-mask", default="")
    an.add_argument("--wmh-k", type=float, default=3.0)
    an.add_argument("--wmh-min-mm3", type=float, default=20)
    an.add_argument("--tract-thr", type=float, default=0.05)
    an.add_argument("--atlas", default="", help="FLAIR 空間に写した白質アトラス（ラベル画像）")
    an.add_argument("--atlas-lut", default="", help="ラベル名の表（FSL XML か『番号 名前』テキスト）")
    a = p.parse_args()
    {"rois": cmd_rois, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
