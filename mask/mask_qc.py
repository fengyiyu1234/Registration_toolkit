"""Pre-registration checks for a hand-painted guide mask -- run BEFORE export.

Why this exists (Registration_ants PROGRESS_LOG, 2026-12-09 / 12-10): several
TSC guide masks went through a ~1.3 h registration before anyone noticed that
the mask itself was broken in ways that were visible from the keyframes alone:

  * a region vanished for 100 planes because, in mode: labels, a plane edited
    for ONE region is a whole-plane keyframe for ALL of them, and the other
    regions were not on it (FF11 L1/L2 around three L3-only planes);
  * two consecutive keyframes of a region did not overlap enough for the
    signed-distance interpolation to bridge them, so the planes between came
    out empty (FW2 L2 418 -> 548);
  * the first keyframes of the brain were too far apart, so the interpolated
    outline was too small and the dorsal cortex was registered onto
    background (FF8 9 -> 132, FF19 10 -> 117, ...);
  * a stray 21-pixel dab of a label on a plane far from the rest of it;
  * two editors open on the same sample, the older one able to overwrite the
    newer export.

Everything here works on the KEYFRAME planes only (the planes the user painted
or edited), so it takes seconds where the export's interpolation takes
minutes. The interpolation check simulates the real one (mask_utils'
signed-distance blend) on downsampled planes.

GUI-free on purpose: paint_mask.py calls check_keyframes() from its Check
button and before every export; the command line checks a mask that was
already exported:

    python mask/mask_qc.py X:/Fengyi/registration/TSC_FF8/TSC_FF8_guide.nii.gz
    python mask/mask_qc.py --selftest
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

FILL_LABEL = 255          # paint_mask's missing-tissue label: not a region, not checked as one

FAIL, WARN, INFO = "FAIL", "WARN", "INFO"
_ORDER = {FAIL: 0, WARN: 1, INFO: 2}

# Thresholds. Named so the report can quote them.
DIP_FAIL = 0.5            # interpolated area < 50% of the straight-line expectation ...
DIP_HARD = 0.1            # ... FAIL even at a region's own first/last pair below 10%
JUMP_RATIO = 10.0         # area change between consecutive keyframes of a label
STRAY_FRACTION = 0.01     # keyframe area < 1% of the label's median keyframe area ...
STRAY_END_FRACTION = 0.001  # ... or < 0.1% on its first/last keyframe, where it starts small anyway
GAP_INFO = 30             # keyframes this far apart are listed
END_WINDOW = 60           # the first / last planes of the labelled span ...
END_GAP = 20              # ... should have keyframes at most this far apart
MAX_SIDE = 768            # planes are downsampled to this for the interpolation simulation


def _finding(severity, kind, message, label=None, planes=()):
    return SimpleNamespace(severity=severity, kind=kind, label=label,
                           planes=list(planes), message=message)


def _name(label, names):
    n = (names or {}).get(label)
    if isinstance(n, (list, tuple)):
        n = ", ".join(str(x) for x in n)
    return f"L{label} ({n})" if n else f"L{label}"


def _runs(zs):
    """[3,4,5,9] -> '3-5, 9'"""
    out, start, prev = [], None, None
    for z in zs:
        if start is None:
            start = prev = z
        elif z == prev + 1:
            prev = z
        else:
            out.append((start, prev))
            start = prev = z
    if start is not None:
        out.append((start, prev))
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in out)


def _sdf(binary):
    """Signed distance, negative inside (mask_utils._signed_distance), with an
    empty region far outside everywhere instead of edt's edge case."""
    if not binary.any():
        return np.full(binary.shape, 1e6, dtype=np.float32)
    if binary.all():
        return np.full(binary.shape, -1e6, dtype=np.float32)
    return (ndimage.distance_transform_edt(~binary)
            - ndimage.distance_transform_edt(binary)).astype(np.float32)


def _downsample(plane, step):
    return plane[::step, ::step] if step > 1 else plane


def _simulate_pair(small0, small1, labels, whole_plane, ts=(0.25, 0.5, 0.75)):
    """Interpolated area of each label at fractions `ts` between two keyframe
    planes, the way the export does it.

    whole_plane (mode: labels): every label id on either plane -- background 0
    included -- gets an SDF, and each pixel goes to the most negative blend
    (mask_utils.interpolate_sparse_label_correction). Otherwise (mode: guide)
    each label is blended on its own (interpolate_sparse_mask)."""
    out = {lab: [] for lab in labels}
    if whole_plane:
        ids = sorted(set(np.unique(small0)) | set(np.unique(small1)))
        s0 = {i: _sdf(small0 == i) for i in ids}
        s1 = {i: _sdf(small1 == i) for i in ids}
        for t in ts:
            best = np.full(small0.shape, np.inf, dtype=np.float32)
            win = np.zeros(small0.shape, dtype=np.int64)
            for i in ids:
                blend = (1 - t) * s0[i] + t * s1[i]
                take = blend < best
                best = np.where(take, blend, best)
                win = np.where(take, i, win)
            inside = best <= 0
            for lab in labels:
                out[lab].append(int(np.count_nonzero(inside & (win == lab))))
    else:
        for lab in labels:
            a, b = _sdf(small0 == lab), _sdf(small1 == lab)
            for t in ts:
                out[lab].append(int(np.count_nonzero((1 - t) * a + t * b <= 0)))
    return out


def check_keyframes(planes, total_z, whole_plane, names=None, skip_labels=(FILL_LABEL,)):
    """Check a set of keyframe planes; returns a list of findings, worst first.

    planes: {z: 2D integer array} -- the planes the user painted (mode: guide)
        or edited (mode: labels), each the full plane as it will be exported.
    total_z: number of planes in the stack.
    whole_plane: True for mode: labels, where every keyframe defines every
        label on it (a label absent from a keyframe is absent THERE).
    names: {label: name or [names]} for the report.
    """
    findings = []
    zs = sorted(int(z) for z in planes)
    if not zs:
        return [_finding(INFO, "empty", "No keyframes painted yet -- nothing to check.")]

    shape = np.asarray(planes[zs[0]]).shape
    step = max(1, math.ceil(max(shape) / MAX_SIDE))
    small = {z: _downsample(np.asarray(planes[z]), step) for z in zs}

    area = {}                                    # label -> {z: px} on the keyframes that carry it
    for z in zs:
        ids, counts = np.unique(np.asarray(planes[z]), return_counts=True)
        for lab, n in zip(ids.tolist(), counts.tolist()):
            if lab and lab not in skip_labels:
                area.setdefault(int(lab), {})[z] = int(n)
    labels = sorted(area)

    # -- span of the labelled planes -----------------------------------------------
    first, last = zs[0], zs[-1]
    findings.append(_finding(
        INFO, "span",
        f"Keyframes span planes {first}..{last} of {total_z}: nothing is labelled on the first "
        f"{first} and the last {total_z - 1 - last} planes. Make sure there is no tissue there.",
        planes=[first, last]))

    # -- sparse keyframes at the two ends of the brain -----------------------------
    for where, window in (("start", [z for z in zs if z <= first + END_WINDOW]),
                          ("end", [z for z in zs if z >= last - END_WINDOW])):
        gaps = [(a, b) for a, b in zip(window[:-1], window[1:]) if b - a > END_GAP]
        if gaps:
            findings.append(_finding(
                WARN, "sparse_" + where,
                f"Sparse keyframes at the {where} of the brain: "
                + ", ".join(f"{a}->{b} ({b - a} planes)" for a, b in gaps)
                + f". The outline changes fast there; keyframes more than {END_GAP} planes apart "
                f"interpolate to an outline that is too small (the dorsal-cortex miss of "
                f"FF8/FF19/FF11/FF9). Add a keyframe in each gap.",
                planes=[z for g in gaps for z in g]))

    def _gap_line(seq, who):
        gaps = [(a, b) for a, b in zip(seq[:-1], seq[1:]) if b - a >= GAP_INFO]
        if gaps:
            findings.append(_finding(
                INFO, "gap", f"{who}: keyframes {GAP_INFO}+ planes apart: "
                + ", ".join(f"{a}->{b} ({b - a})" for a, b in gaps)
                + ". Fine where the outline barely changes; add one where it does.",
                planes=[z for g in gaps for z in g]))

    if whole_plane:                              # one keyframe list shared by every region
        _gap_line(zs, "All regions (whole-plane keyframes)")

    for lab in labels:
        own = sorted(area[lab])
        nm = _name(lab, names)
        if not whole_plane:
            _gap_line(own, nm)

        if len(own) == 1:
            findings.append(_finding(
                WARN, "single", f"{nm} is on one keyframe only (plane {own[0]}, "
                f"{area[lab][own[0]]} px): it cannot be interpolated. A stray stroke, or a region "
                f"that still needs its other planes?", label=lab, planes=own))
            continue

        med = float(np.median(list(area[lab].values())))
        tips = set(own[:2]) | set(own[-2:])     # where the region starts / ends small anyway
        tiny = [z for z in own
                if area[lab][z] < (STRAY_END_FRACTION if z in tips else STRAY_FRACTION) * med]

        # -- mode: labels -- a keyframe inside the label's span that lacks the label.
        # The span ignores stray dabs (reported below on their own): a 21-px dab of
        # brainstem on plane 69 would otherwise make every keyframe between it and the
        # real brainstem a "missing" FAIL -- the same mistake reported twice (FF8).
        if whole_plane:
            real = [z for z in own if z not in tiny] or own
            missing = [z for z in zs if real[0] < z < real[-1] and z not in area[lab]]
            if missing:
                findings.append(_finding(
                    FAIL, "missing",
                    f"{nm} is NOT on keyframe plane(s) {_runs(missing)}, but is on the keyframes "
                    f"before and after them. Every edited plane is a whole-plane keyframe, so {nm} "
                    f"is interpolated down to nothing around those planes. Paint {nm} on them too "
                    f"(every region present on a plane you edit).",
                    label=lab, planes=missing))

        # -- stray dabs: a keyframe with a tiny fraction of the label's usual area
        if tiny:
            findings.append(_finding(
                WARN, "stray",
                f"{nm} is tiny on plane(s) {', '.join(f'{z} ({area[lab][z]} px)' for z in tiny)} "
                f"vs a median {int(med)} px on its keyframes. A stray stroke? Erase it, or draw "
                f"the region properly there.", label=lab, planes=tiny))

        # -- consecutive keyframe pairs as the export interpolates them
        if whole_plane:
            seq = [z for z in zs if own[0] <= z <= own[-1]]
            pairs = [(a, b) for a, b in zip(seq[:-1], seq[1:]) if a in area[lab] and b in area[lab]]
        else:
            pairs = list(zip(own[:-1], own[1:]))

        for a, b in pairs:
            na, nb = area[lab][a], area[lab][b]
            # A region's own first / last pair is where it legitimately starts small and
            # grows fast (cortex at the top of the brain, the olfactory bulb coming in).
            at_end = a == own[0] or b == own[-1] or min(na, nb) < 0.05 * med
            if (max(na, nb) > JUMP_RATIO * max(min(na, nb), 1) and min(na, nb) >= STRAY_FRACTION * med
                    and not at_end):
                findings.append(_finding(
                    WARN, "jump", f"{nm}: area jumps {na} px (plane {a}) -> {nb} px (plane {b}), "
                    f"x{max(na, nb) / max(min(na, nb), 1):.0f}. Is one of the two outlines wrong or "
                    f"unfinished?", label=lab, planes=[a, b]))
            if b - a <= 1:
                continue
            got = _simulate_pair(small[a], small[b], [lab], whole_plane)[lab]
            sa = int(np.count_nonzero(small[a] == lab))
            sb = int(np.count_nonzero(small[b] == lab))
            ratios = [g / max((1 - t) * sa + t * sb, 1)
                      for g, t in zip(got, (0.25, 0.5, 0.75))]
            worst = int(np.argmin(ratios))
            if ratios[worst] < DIP_FAIL:
                zmid = a + round((b - a) * (0.25, 0.5, 0.75)[worst])
                findings.append(_finding(
                    FAIL if (ratios[worst] < DIP_HARD or not at_end) else WARN, "break",
                    f"{nm}: between keyframes {a} and {b} the interpolated outline shrinks to "
                    f"{ratios[worst]:.0%} of what it should be (around plane {zmid}). The two "
                    f"outlines do not overlap enough to blend; add a keyframe in between.",
                    label=lab, planes=[a, b]))

    findings.sort(key=lambda f: (_ORDER[f.severity], f.label if f.label is not None else -1,
                                 f.planes[0] if f.planes else -1))
    return findings


def other_editors(config_path):
    """Other running paint_mask.py processes on the same config file (an older
    window exporting later overwrites a newer export). Best effort: [] if
    psutil is missing."""
    try:
        import psutil
    except ImportError:
        return []
    want = Path(config_path).name.lower()
    # This window, and the shells that launched it (cmd /c ... wraps the python).
    mine = {os.getpid()}
    try:
        mine |= {p.pid for p in psutil.Process().parents()}
    except psutil.Error:
        pass
    found = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        try:
            args = p.info["cmdline"] or []
            name = (p.info["name"] or "").lower()
        except (psutil.Error, TypeError):
            continue
        # The editor itself only: a python running paint_mask.py with this config as an
        # argument -- not its cmd.exe wrapper, not some other command mentioning the name.
        if (p.info["pid"] in mine or not name.startswith("python")
                or not any(a.replace("\\", "/").endswith("paint_mask.py") for a in args)
                or not any(Path(a).name.lower() == want for a in args)):
            continue
        found.append((p.info["pid"], p.info["create_time"]))
    return found


def editor_findings(config_path):
    import datetime
    out = []
    for pid, created in other_editors(config_path):
        when = datetime.datetime.fromtimestamp(created).strftime("%m-%d %H:%M")
        out.append(_finding(
            FAIL, "editors",
            f"Another paint_mask window is open on the same config ({Path(config_path).name}, "
            f"pid {pid}, opened {when}). If that one exports later it overwrites this one's "
            f"export. Close it without exporting."))
    return out


def format_report(findings, title):
    n = {s: sum(f.severity == s for f in findings) for s in (FAIL, WARN, INFO)}
    verdict = ("REDRAW before registering" if n[FAIL] else
               "look at the warnings before registering" if n[WARN] else "OK to register")
    lines = ["=" * 78, f"Mask check: {title}",
             f"{n[FAIL]} FAIL, {n[WARN]} WARN, {n[INFO]} INFO  ->  {verdict}", "-" * 78]
    for f in findings:
        lines.append(f"[{f.severity}] {f.message}")
    lines.append("=" * 78)
    return "\n".join(lines)


def summary_line(findings):
    n = {s: sum(f.severity == s for f in findings) for s in (FAIL, WARN)}
    if n[FAIL]:
        return f"{n[FAIL]} FAIL, {n[WARN]} WARN -- redraw (see terminal)"
    if n[WARN]:
        return f"{n[WARN]} WARN -- see terminal"
    return "no problems found"


# ------------------------------------------------------------------------------
# command line: check a mask that was already exported
# ------------------------------------------------------------------------------
def _exported_keyframes(guide_path):
    """(keyframe planes, whole_plane, names) from an exported guide and its sidecars.

    mode: labels writes <dense>.keyframes.json whose guide_path is this guide and
    whose hand_drawn_slices are the whole-plane keyframes; mode: guide only has
    the per-label annotated_slices in <guide>.regions.json. In both, the guide
    volume holds the keyframe planes verbatim."""
    import SimpleITK as sitk
    guide_path = Path(guide_path)
    stem = guide_path.name[:-len(".nii.gz")] if guide_path.name.endswith(".nii.gz") else guide_path.stem
    regions = json.loads((guide_path.parent / f"{stem}.regions.json").read_text())
    names = {int(k): v for k, v in regions.get("regions", {}).items()}

    whole_plane, zs = False, None
    for side in guide_path.parent.glob("*.keyframes.json"):
        try:
            meta = json.loads(side.read_text())
        except (OSError, ValueError):
            continue
        if Path(str(meta.get("guide_path", ""))).name == guide_path.name and "hand_drawn_slices" in meta:
            whole_plane, zs = True, [int(z) for z in meta["hand_drawn_slices"]]
            break
    if zs is None:
        zs = sorted({int(z) for v in regions.get("annotated_slices", {}).values() for z in v})

    img = sitk.ReadImage(str(guide_path))   # keep a reference: the view below does not own its memory
    vol = sitk.GetArrayViewFromImage(img)
    planes = {z: np.array(vol[z]) for z in zs}
    return planes, whole_plane, names, int(vol.shape[0])


def selftest():
    print("mask_qc selftests")
    shape = (40, 60)

    def box(y0, y1, x0, x1, lab, base=None):
        p = np.zeros(shape, np.uint8) if base is None else base.copy()
        p[y0:y1, x0:x1] = lab
        return p

    # 1. a clean whole-plane sequence has no FAIL/WARN beyond the span note
    two = box(5, 35, 5, 30, 1, box(5, 35, 30, 55, 2))
    clean = {z: two for z in (0, 10, 20, 30)}
    f = check_keyframes(clean, 31, True)
    assert all(x.severity == INFO for x in f), [x.message for x in f]

    # 2. mode labels: L1 missing on a keyframe between two that have it -> FAIL missing
    holed = dict(clean)
    holed[20] = box(5, 35, 30, 55, 2)
    f = check_keyframes(holed, 31, True)
    miss = [x for x in f if x.kind == "missing"]
    assert miss and miss[0].label == 1 and miss[0].planes == [20], [x.message for x in f]
    # ...the same planes in mode guide are only per-label keyframes: no "missing"
    assert not [x for x in check_keyframes(holed, 31, False) if x.kind == "missing"]

    # 3. non-overlapping outlines -> FAIL break
    jumpy = {0: box(2, 10, 2, 10, 1), 20: box(30, 38, 50, 58, 1)}
    f = check_keyframes(jumpy, 21, False)
    assert [x for x in f if x.kind == "break"], [x.message for x in f]

    # 4. overlapping outlines of similar size -> no break
    ok = {0: box(5, 30, 5, 40, 1), 20: box(8, 33, 10, 45, 1)}
    assert not [x for x in check_keyframes(ok, 21, False) if x.kind == "break"]

    # 5. stray dab and single-plane label
    big = box(5, 35, 5, 55, 1)
    dab = np.zeros(shape, np.uint8)
    dab[0, 0] = 1
    f = check_keyframes({0: big, 5: dab, 10: big, 15: box(0, 2, 0, 2, 3, big)}, 16, False)
    assert [x for x in f if x.kind == "stray" and x.planes == [5]], [x.message for x in f]
    assert [x for x in f if x.kind == "single" and x.label == 3], [x.message for x in f]

    # 5b. mode labels: a stray dab of L2 before L2 really starts must not make the
    #     keyframes in between "missing" L2 (FF8 L2: 21 px on 69, real from 132)
    l1 = np.zeros((100, 120), np.uint8)
    l1[10:90, 5:60] = 1
    both = l1.copy()
    both[10:90, 60:115] = 2                 # 4400 px of L2: one pixel is < 0.1%
    dabbed = l1.copy()
    dabbed[0, 119] = 2
    f = check_keyframes({0: l1, 4: dabbed, 8: l1, 12: both, 16: both}, 17, True)
    assert not [x for x in f if x.kind == "missing"], [x.message for x in f]
    assert [x for x in f if x.kind == "stray" and x.planes == [4]], [x.message for x in f]

    # 6. sparse start -> WARN sparse_start; fill label ignored
    sparse = {0: big, 40: big, 45: big, 50: box(0, 3, 0, 3, FILL_LABEL, big)}
    f = check_keyframes(sparse, 60, False)
    assert [x for x in f if x.kind == "sparse_start"], [x.message for x in f]
    assert not [x for x in f if x.label == FILL_LABEL]

    print(format_report(check_keyframes(holed, 31, True, names={1: ["Isocortex"], 2: "Brain stem"}),
                        "selftest example"))
    print("mask_qc selftests ok")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("guide", nargs="*", help="exported <sample>_guide.nii.gz file(s)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.guide:
        ap.error("give at least one guide .nii.gz, or --selftest")
    worst = 0
    for g in a.guide:
        planes, whole_plane, names, total_z = _exported_keyframes(g)
        f = check_keyframes(planes, total_z, whole_plane, names=names)
        mode = "labels (whole-plane keyframes)" if whole_plane else "guide (per-label keyframes)"
        print(format_report(f, f"{g}  [{mode}, {len(planes)} keyframes]"))
        worst = max(worst, 2 if any(x.severity == FAIL for x in f) else 0)
    return worst


if __name__ == "__main__":
    sys.exit(main())
