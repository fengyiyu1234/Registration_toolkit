"""Carry a guide mask drawn on an OLD stitched stack over to a NEW stitched stack.

Why this exists: the old stacks were downsampled 4x in x, y AND z (2.6, 2.6,
32 um); the new ones only in x/y (2.6, 2.6, 8 um), from a different stitching
run, so the canvas origin also moved by some tens of pixels. The new grid is
therefore (to first order) the old one with z stretched 4x plus a rigid
(z, y, x) translation. This script measures that translation from the images
themselves and moves the guide's hand-drawn keyframe planes accordingly.

What is moved (paint_mask's guide-mode resume only ever reads these):
  * the guide volume -- ONLY its annotated keyframe planes, each old plane k to
    a single new plane round(4k + b); xy shifted by (dy, dx). It stays sparse:
    planes are NOT replicated in z, re-interpolation happens on export.
  * <stem>.regions.json / <stem>.annotated_slices.json -- plane numbers remapped.
  * optional reposition plan (<stem>_fragments.nii.gz + <stem>.reposition.json):
    fragment planes moved the same way; plan keyframe z remapped; each pivot
    (center_um) shifted by the xy translation, which leaves every pose intact
    because a pose is p' = R(p - c) + c + t.

Alignment:
  1. coarse  -- 3D phase correlation of both stacks block-averaged 8x in xy
                (old repeated 4x in z so both are on 8 um planes).
  2. fine    -- for a spread of old planes: pick the best-matching new plane
                near the coarse prediction (normalised cross-correlation), then
                full-resolution 2D phase correlation for the xy shift.
                b = median(best_z - 4k); (dy, dx) = median of the fine shifts.
  Residuals are reported: a large spread means the new stitch is not a pure
  translation of the old one and the migrated planes need more hand fixing.

    python tools/migrate_guide_mask.py --old-image OLD.tif --old-mask OLD_guide.nii.gz \
        --new-image NEW.tif --out-dir X:/Fengyi/registration/TSC10 --name TSC10
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import tifffile
from skimage.registration import phase_cross_correlation

Z_FACTOR = 4          # old z spacing / new z spacing (32 um / 8 um)
COARSE_XY = 8         # xy block size for the coarse 3D correlation
NEW_VOXEL_UM = (2.6, 2.6, 8.0)


def _stem(path):
    p = Path(path)
    name = p.name
    for ext in (".nii.gz", ".nii", ".tif", ".tiff"):
        if name.endswith(ext):
            return p.with_name(name[: -len(ext)])
    return p.with_suffix("")


def _block_mean_xy(plane, f):
    h, w = (plane.shape[0] // f) * f, (plane.shape[1] // f) * f
    return plane[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3), dtype=np.float32)


def _norm(a):
    a = np.log1p(a.astype(np.float32))
    a -= a.mean()
    sd = a.std()
    return a / sd if sd > 0 else a


def _pad_to(a, shape):
    out = np.zeros(shape, dtype=a.dtype)
    out[tuple(slice(0, n) for n in a.shape)] = a
    return out


def _ncc_shifted(ref, mov, dy, dx):
    """NCC of ref vs mov translated by (dy, dx) (ref[y, x] ~ mov[y-dy, x-dx]), on the overlap."""
    H, W = ref.shape
    h, w = mov.shape
    y0, y1 = max(0, dy), min(H, h + dy)
    x0, x1 = max(0, dx), min(W, w + dx)
    if y1 - y0 < 16 or x1 - x0 < 16:
        return -1.0
    a = ref[y0:y1, x0:x1].ravel()
    b = mov[y0 - dy:y1 - dy, x0 - dx:x1 - dx].ravel()
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else -1.0


def measure_shift(old, new, sample_planes, log=print):
    """Return dict(b, dy, dx, ...) with new_z = 4k + b, new_yx = old_yx + (dy, dx)."""
    t0 = time.time()
    log(f"[coarse] block-averaging {COARSE_XY}x in xy: old {old.shape}, new {new.shape}")
    old_ds = np.stack([_block_mean_xy(old[k], COARSE_XY) for k in range(old.shape[0])])
    new_ds = np.empty((new.shape[0],) + _block_mean_xy(new[0], COARSE_XY).shape, np.float32)
    for z in range(new.shape[0]):
        new_ds[z] = _block_mean_xy(new[z], COARSE_XY)
        if z % 100 == 0:
            log(f"  new plane {z}/{new.shape[0]}  ({time.time() - t0:.0f}s)")
    old_up = np.repeat(old_ds, Z_FACTOR, axis=0)
    shape = tuple(max(a, b) * 2 for a, b in zip(old_up.shape, new_ds.shape))
    shift, err, _ = phase_cross_correlation(_pad_to(_norm(new_ds), shape),
                                            _pad_to(_norm(old_up), shape),
                                            normalization=None)
    cz, cy, cx = (int(round(s)) for s in shift)
    log(f"[coarse] shift (new planes, ds px): dz={cz} dy={cy} dx={cx}  "
        f"-> full-res dy~{cy * COARSE_XY} dx~{cx * COARSE_XY}  err={err:.3f}")

    # Fine, per old plane.
    rows = []
    for k in sample_planes:
        ref_old = _norm(old[k])
        # old plane k spans new planes 4k+cz .. 4k+cz+3 in the coarse frame
        centre = Z_FACTOR * k + cz + (Z_FACTOR - 1) / 2
        cand = [z for z in range(int(np.floor(centre)) - 5, int(np.ceil(centre)) + 6)
                if 0 <= z < new.shape[0]]
        if not cand:
            continue
        # z: score each candidate on 4x-downsampled planes with the coarse xy shift
        f = 4
        o4 = _block_mean_xy(ref_old, f)
        scores = [(_ncc_shifted(_block_mean_xy(_norm(new[z]), f), o4,
                                round(cy * COARSE_XY / f), round(cx * COARSE_XY / f)), z)
                  for z in cand]
        best_score, best_z = max(scores)
        # xy: full-resolution phase correlation against the best plane
        nz = _norm(new[best_z])
        shp = tuple(max(a, b) for a, b in zip(nz.shape, ref_old.shape))
        (dy, dx), _, _ = phase_cross_correlation(_pad_to(nz, shp), _pad_to(ref_old, shp),
                                                 normalization=None, upsample_factor=1)
        dy, dx = int(round(dy)), int(round(dx))
        ncc = _ncc_shifted(nz, ref_old, dy, dx)
        rows.append(dict(k=int(k), best_z=int(best_z), b=float(best_z - Z_FACTOR * k),
                         dy=dy, dx=dx, ncc=round(ncc, 3)))
        log(f"  old {k:4d} -> new {best_z:4d} (b={best_z - Z_FACTOR * k:+d})  "
            f"dy={dy:+d} dx={dx:+d}  ncc={ncc:.3f}")

    good = [r for r in rows if r["ncc"] > 0.2] or rows
    b = float(np.median([r["b"] for r in good]))
    dy = int(np.median([r["dy"] for r in good]))
    dx = int(np.median([r["dx"] for r in good]))
    ks = np.array([r["k"] for r in good], float)
    zs = np.array([r["best_z"] for r in good], float)
    slope = float(np.polyfit(ks, zs, 1)[0]) if len(good) >= 3 else float("nan")
    spread = dict(
        b_mad=float(np.median(np.abs(np.array([r["b"] for r in good]) - b))),
        dy_mad=float(np.median(np.abs(np.array([r["dy"] for r in good]) - dy))),
        dx_mad=float(np.median(np.abs(np.array([r["dx"] for r in good]) - dx))),
        fitted_slope=slope)
    log(f"[fine] new_z = 4*k + {b:+.1f}   dy={dy:+d} dx={dx:+d}   spread {spread}   "
        f"({len(good)}/{len(rows)} planes used, {time.time() - t0:.0f}s)")
    return dict(coarse=dict(dz=cz, dy=cy * COARSE_XY, dx=cx * COARSE_XY),
                b=b, dy=dy, dx=dx, spread=spread, planes=rows)


def map_z(k, b, nz):
    z = int(round(Z_FACTOR * k + b))
    return z if 0 <= z < nz else None


def move_planes(vol_old, planes, b, dy, dx, new_shape, log=print):
    """Sparse copy: only `planes` of vol_old, each to its single new plane, xy-shifted."""
    out = np.zeros(new_shape, dtype=vol_old.dtype)
    H, W = new_shape[1:]
    h, w = vol_old.shape[1:]
    y0, y1 = max(0, dy), min(H, h + dy)
    x0, x1 = max(0, dx), min(W, w + dx)
    zmap, lost = {}, 0
    for k in sorted(set(planes)):
        z = map_z(k, b, new_shape[0])
        if z is None:
            log(f"  WARNING: old plane {k} maps outside the new stack, dropped")
            continue
        src = vol_old[k]
        lost += int(np.count_nonzero(src)) - int(np.count_nonzero(
            src[y0 - dy:y1 - dy, x0 - dx:x1 - dx]))
        out[z, y0:y1, x0:x1] = src[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
        zmap[int(k)] = z
    if lost:
        log(f"  WARNING: {lost} mask voxels fell off the new canvas edge")
    return out, zmap


def merge_labels(guide, annotated, regions, slices, args, log=print):
    """Fold several brush labels into the first one, in place.

    Every voxel of a merged label becomes the target label. The target's
    keyframe planes are the UNION of the sources' planes, and on each of them
    the whole merged region is kept -- including the parts that were the
    export's interpolation of a source on a plane that was not that source's
    own keyframe. Keeping only the hand-drawn sources would leave a keyframe
    with, say, the midbrain cut out of a "brain stem" plane, which the next
    interpolation would then faithfully shrink towards.
    """
    labels = [int(v) for v in args.merge.split(",")]
    target, sources = labels[0], labels[1:]
    missing = [l for l in labels if l not in annotated]
    if missing:
        sys.exit(f"--merge: labels {missing} are not in the mask ({sorted(annotated)})")
    for lab in sources:
        guide[guide == lab] = target
    planes = sorted({z for l in labels for z in annotated[l]})
    for lab in sources:
        del annotated[lab]
    annotated[target] = planes

    ids = [int(v) for v in args.merge_ids.split(",")] if args.merge_ids else None
    names = [s.strip() for s in args.merge_names.split(";")] if args.merge_names else None
    for key, value in (("region_ids", ids), ("regions", names)):
        table = dict(regions.get(key) or {})
        merged = value if value is not None else list(dict.fromkeys(
            v for l in labels for v in table.get(str(l), [])))
        for lab in sources:
            table.pop(str(lab), None)
        table[str(target)] = merged
        regions[key] = table
    regions["annotated_slices"] = {str(l): p for l, p in sorted(annotated.items())}
    if slices is not None and "regions" in slices:
        slices["regions"] = regions["regions"]
    log(f"[merge] labels {sources} -> {target}: {len(planes)} keyframe planes, "
        f"names {regions['regions'][str(target)]}, ids {regions['region_ids'][str(target)]}")


def _write_like_paint_mask(arr, path):
    # paint_mask writes with the raw tif's own header: spacing 1, origin 0.
    sitk.WriteImage(sitk.GetImageFromArray(arr), str(path), True)


def migrate(args, log=print):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mask = out_dir / f"{args.name}_guide_migrated.nii.gz"
    out_stem = _stem(out_mask)

    old_stem = _stem(args.old_mask)
    regions_old = json.loads(Path(f"{old_stem}.regions.json").read_text())
    slices_file = Path(f"{old_stem}.annotated_slices.json")
    slices_old = json.loads(slices_file.read_text()) if slices_file.exists() else None
    annotated = {int(l): list(p) for l, p in (regions_old.get("annotated_slices") or {}).items()}
    all_planes = sorted({z for p in annotated.values() for z in p})
    log(f"[mask] {args.old_mask}: labels {sorted(annotated)}, {len(all_planes)} keyframe planes")

    old = tifffile.memmap(args.old_image)
    new = tifffile.memmap(args.new_image)
    guide_old = sitk.GetArrayFromImage(sitk.ReadImage(str(args.old_mask)))
    if guide_old.shape != old.shape:
        sys.exit(f"old mask {guide_old.shape} != old image {old.shape}")

    if args.merge:
        regions_old = dict(regions_old)
        merge_labels(guide_old, annotated, regions_old, slices_old, args, log=log)

    # Fine alignment on the keyframes themselves plus an even spread.
    spread = np.linspace(2, old.shape[0] - 3, 12).round().astype(int).tolist()
    sample = sorted(set(all_planes) | set(spread))
    shift = measure_shift(old, new, sample, log=log)
    b, dy, dx = shift["b"], shift["dy"], shift["dx"]

    guide_new, zmap = move_planes(guide_old, all_planes, b, dy, dx, new.shape, log=log)
    _write_like_paint_mask(guide_new, out_mask)
    log(f"Wrote {out_mask}")

    regions_new = dict(regions_old)
    regions_new["annotated_slices"] = {
        str(l): sorted(zmap[k] for k in p if k in zmap) for l, p in sorted(annotated.items())}
    if "total_z" in regions_new:
        regions_new["total_z"] = int(new.shape[0])
    if "image_path" in regions_new:
        regions_new["image_path"] = str(args.new_image)
    Path(f"{out_stem}.regions.json").write_text(json.dumps(regions_new, indent=2))
    log(f"Wrote {out_stem}.regions.json")
    if slices_old is not None:
        slices_new = dict(slices_old)
        slices_new["hand_drawn_slices"] = sorted(zmap[k] for k in slices_old.get(
            "hand_drawn_slices", all_planes) if k in zmap)
        slices_new["total_z"] = int(new.shape[0])
        Path(f"{out_stem}.annotated_slices.json").write_text(json.dumps(slices_new, indent=2))
        log(f"Wrote {out_stem}.annotated_slices.json")

    # Reposition plan, if the old guide has one.
    plan_path = Path(f"{old_stem}.reposition.json")
    frag_path = Path(f"{old_stem}_fragments.nii.gz")
    if plan_path.exists() and frag_path.exists():
        plan = json.loads(plan_path.read_text())
        frags_old = sitk.GetArrayFromImage(sitk.ReadImage(str(frag_path)))
        fplanes = [int(z) for z in np.flatnonzero(frags_old.reshape(frags_old.shape[0], -1).any(1))]
        frags_new, fzmap = move_planes(frags_old, fplanes, b, dy, dx, new.shape, log=log)
        new_frag = Path(f"{out_stem}_fragments.nii.gz")
        _write_like_paint_mask(frags_new, new_frag)
        vx, vy = NEW_VOXEL_UM[0], NEW_VOXEL_UM[1]
        for frag in plan.get("fragments", []):
            for kf in frag.get("keyframes", []):
                z = map_z(kf["z"], b, new.shape[0])
                kf["z"] = z
                if kf.get("center_um") is not None:
                    kf["center_um"] = [kf["center_um"][0] + dx * vx, kf["center_um"][1] + dy * vy]
                # dz_planes counts planes: stretch with the grid
                kf["dz_planes"] = int(kf.get("dz_planes", 0)) * Z_FACTOR
            frag["keyframes"] = [kf for kf in frag.get("keyframes", []) if kf["z"] is not None]
        plan["image_shape_zyx"] = list(new.shape)
        plan["voxel_size_um"] = list(NEW_VOXEL_UM)
        plan["labels_path"] = str(new_frag)
        if plan.get("image_path"):
            plan["image_path"] = str(args.new_image)
        Path(f"{out_stem}.reposition.json").write_text(json.dumps(plan, indent=2))
        log(f"Wrote {new_frag}\nWrote {out_stem}.reposition.json")

    record = dict(old_image=str(args.old_image), old_mask=str(args.old_mask),
                  new_image=str(args.new_image), old_shape=list(old.shape),
                  new_shape=list(new.shape),
                  merge=(dict(labels=args.merge, ids=args.merge_ids, names=args.merge_names)
                         if args.merge else None),
                  mapping="new_z = 4*old_z + b; new_yx = old_yx + (dy, dx)",
                  **shift, plane_map={str(k): v for k, v in zmap.items()})
    Path(f"{out_stem}.migration.json").write_text(json.dumps(record, indent=2))
    log(f"Wrote {out_stem}.migration.json")

    if not args.no_qc:
        qc_png(old, new, guide_old, zmap, dy, dx, Path(f"{out_stem}.migration_qc.png"))
        log(f"Wrote {out_stem}.migration_qc.png")


def qc_png(old, new, guide_old, zmap, dy, dx, path, n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    ks = sorted(zmap)
    ks = [ks[i] for i in np.linspace(0, len(ks) - 1, min(n, len(ks))).round().astype(int)]
    fig, axes = plt.subplots(2, len(ks), figsize=(5 * len(ks), 16), squeeze=False)
    f = 4
    for j, k in enumerate(ks):
        z = zmap[k]
        for i, (img, title) in enumerate(((old[k], f"OLD plane {k}"), (new[z], f"NEW plane {z}"))):
            im = _block_mean_xy(np.asarray(img), f)
            lo, hi = np.percentile(im, (1, 99.5))
            ax = axes[i, j]
            ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
            m = guide_old[k]
            if i == 1:   # shift the outline into the new frame
                sh = np.zeros(new.shape[1:], m.dtype)
                H, W = sh.shape
                h, w = m.shape
                y0, y1, x0, x1 = max(0, dy), min(H, h + dy), max(0, dx), min(W, w + dx)
                sh[y0:y1, x0:x1] = m[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
                m = sh
            edge = find_boundaries(m[::f, ::f], mode="inner")
            yy, xx = np.nonzero(edge)
            ax.scatter(xx, yy, s=0.3, c="red")
            ax.set_title(title)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-image", required=True)
    ap.add_argument("--old-mask", required=True)
    ap.add_argument("--new-image", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True, help="sample name used for output file names")
    ap.add_argument("--merge", help="comma list of labels to fold into the FIRST one, e.g. 4,5,7")
    ap.add_argument("--merge-ids", help="ontology ids for the merged label, e.g. 343,512,960 "
                                        "(default: union of the merged labels' ids)")
    ap.add_argument("--merge-names", help="';'-separated region names for the merged label")
    ap.add_argument("--no-qc", action="store_true")
    migrate(ap.parse_args())


if __name__ == "__main__":
    main()
