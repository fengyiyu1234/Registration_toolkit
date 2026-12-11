"""Smoke tests for the Qt/napari wiring the other tests cannot reach.

Everything else in tests/ (and every `--selftest` in this repo) is deliberately
headless: pure numpy in, pure numpy out. That covers the export maths well and
the panels not at all -- whether picking a region in the ontology tree actually
highlights it and recollapses the paint layer, whether the Export button writes
its five files, whether the fill/outline
checkbox reaches the layers it is supposed to. Those are exactly the parts that
break when napari changes, so they get a test that really builds the windows.

No display needed to RUN it: with no $DISPLAY this re-execs itself under
xvfb-run (installed on the Linux box the tools are used from). Without either,
it skips with a message rather than failing -- a checkout on a machine with no
GUI stack should not report a red test for something it cannot run.

    conda activate antsreg
    python tests/test_gui_smoke.py

All-synthetic, like the other tests here: the ontology, the atlas annotation,
the raw stack and the registration output are all built below, so nothing
depends on ../Registration_ants/atlas/ being present.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _ensure_display():
    """True if a GUI can be opened, re-execing under xvfb-run if that is what
    it takes. False means "skip", not "fail".

    On Linux a local Xvfb is preferred even when $DISPLAY is already set,
    which is the opposite of what it looks like it should do. The reason is
    the normal way these tools get used: over ssh with X11 forwarding, where
    $DISPLAY is something like localhost:10.0 and OpenGL is tunnelled back to
    the client. That display advertises GL 1.4 and napari's shaders do not
    compile against it -- the process dies in vispy with "Shader compilation
    error", nowhere near anything this test is checking. Xvfb + llvmpipe
    gives GL 2.1+ locally, and since nothing here ever LOOKS at the window,
    an invisible working context beats a visible broken one.

    Set GUI_SMOKE_USE_DISPLAY=1 to force the current $DISPLAY instead (for
    watching the windows, or on a machine whose GL is fine).
    """
    if os.environ.get("_GUI_SMOKE_UNDER_XVFB") or os.environ.get("GUI_SMOKE_USE_DISPLAY"):
        return bool(os.environ.get("DISPLAY")) or sys.platform in ("win32", "darwin")
    if sys.platform.startswith("linux"):
        xvfb = shutil.which("xvfb-run")
        if xvfb:
            # -a picks a free server number, so parallel runs don't collide.
            os.execve(xvfb, [xvfb, "-a", "-s", "-screen 0 1280x1024x24", sys.executable,
                             str(Path(__file__).resolve())],
                      dict(os.environ, _GUI_SMOKE_UNDER_XVFB="1"))
        return False
    return bool(os.environ.get("DISPLAY")) or sys.platform in ("win32", "darwin")


# =====================================================================================
# synthetic inputs
# =====================================================================================
# The shape that matters is CCFv3's: several levels deep, and only the LEAVES
# carry voxels in the annotation. That is what makes a fully-expanded parent's
# atlas side come out empty, which Partition.empty_atlas_side exists to catch.
_ONTOLOGY = {"msg": [{
    "id": 997, "name": "root", "acronym": "root", "children": [{
        "id": 8, "name": "Basic cell groups and regions", "acronym": "grey", "children": [
            {"id": 567, "name": "Cerebrum", "acronym": "CH", "children": [
                {"id": 688, "name": "Cerebral cortex", "acronym": "CTX", "children": [
                    {"id": 695, "name": "Cortical plate", "acronym": "CTXpl", "children": [
                        {"id": 315, "name": "Isocortex", "acronym": "Isocortex", "children": []},
                        {"id": 1089, "name": "Hippocampal formation", "acronym": "HPF",
                         "children": [
                             {"id": 1080, "name": "Hippocampal region", "acronym": "HIP",
                              "children": []},
                             {"id": 822, "name": "Retrohippocampal region", "acronym": "RHP",
                              "children": []}]}]},
                    {"id": 703, "name": "Cortical subplate", "acronym": "CTXsp",
                     "children": []}]}]},
            {"id": 1129, "name": "Interbrain", "acronym": "IB", "children": []}]}]}]}

# Grid geometry copied from the real s12t case, just small: the registration
# runs on an isotropic 25 um grid, the raw stack is 2.6 um in plane and 32 um
# along z. z COARSER and x/y much finer is the direction that catches an axis
# mix-up in the regrid, so it is worth keeping in a toy.
# Only leaves carry voxels, as in a real annotation.
LEAF_IDS = (315, 1080, 822, 703, 1129)

RAW_SHAPE = (8, 200, 220)          # (z, y, x)
RAW_UM = [2.6, 2.6, 32.0]          # (x, y, z) microns, as a real raw stack has
RAW_VOXEL_UM = [2.6, 2.6, 32.0]    # (x, y, z), as the pipeline config states it
LABELS_SHAPE = (11, 22, 24)
LABELS_VOXEL_UM = [25.0, 25.0, 25.0]


def _write_inputs(tmp):
    import SimpleITK as sitk
    import tifffile

    ontology = tmp / "ontology.json"
    ontology.write_text(json.dumps(_ONTOLOGY), encoding="utf-8")

    # Annotation: leaves only, in slabs, so every group has voxels to find.
    # Written as NIfTI, not TIFF: shared.atlas_reference reads through
    # SimpleITK, and a 3D uint32 TIFF written by tifffile does NOT survive
    # that round trip (verified -- it comes back as thousands of garbage
    # ids). Real atlases are fine either way; a toy one has to be checked,
    # which is what _assert_annotation_loaded below does.
    annotation = np.zeros((40, 40, 40), dtype=np.uint32)
    for i, leaf in enumerate(LEAF_IDS):
        annotation[i * 8:(i + 1) * 8] = leaf
    annotation_path = tmp / "annotation.nii.gz"
    sitk.WriteImage(sitk.GetImageFromArray(annotation), str(annotation_path))

    raw_path = tmp / "sample_registration.tif"
    rng = np.random.default_rng(0)
    tifffile.imwrite(str(raw_path), (rng.random(RAW_SHAPE) * 1000).astype(np.uint16))

    # The "registration output": the same leaves, in slabs along z, so the
    # collapsed canvas has several groups on most planes.
    labels = np.zeros(LABELS_SHAPE, dtype=np.uint32)
    for i, leaf in enumerate(LEAF_IDS):
        labels[:, :, i * 4:(i + 1) * 4] = leaf
    labels_sitk = sitk.GetImageFromArray(labels)
    # Microns directly, which is what this codebase's own outputs carry (see
    # paint_mask.labels_voxel_size_um) -- NOT the NIfTI millimetre convention.
    labels_sitk.SetSpacing(tuple(LABELS_VOXEL_UM))
    labels_path = tmp / "sample_labels_in_sample.nii.gz"
    sitk.WriteImage(labels_sitk, str(labels_path))

    partition_path = tmp / "seed.regions.json"
    partition_path.write_text(json.dumps({
        "region_ids": {"1": [688], "2": [1129]},
        "regions": {"1": ["Cerebral cortex"], "2": ["Interbrain"]},
    }), encoding="utf-8")

    return SimpleNamespace(ontology=ontology, annotation=annotation_path, raw=raw_path,
                           labels=labels_path, partition=partition_path)


def _assert_annotation_loaded(inputs):
    """The toy atlas must come back with exactly the ids it was written with.

    Without this the suite can pass on a misread annotation: a garbled one
    still happens to contain a few of the right ids, so the partition still
    expands, and the only visible sign is a nonsense count in the [atlas]
    line nobody reads.
    """
    from shared import atlas_reference
    atlas = atlas_reference.load_atlas_reference(
        atlas_reference.atlas_reference_config({
            "atlas_annotation_path": str(inputs.annotation),
            "ontology_path": str(inputs.ontology),
            "atlas_resolution_um": 25}), include_template=False)
    got = {int(i) for i in atlas.present_ids} - {0}
    assert got == set(LEAF_IDS), (
        f"the toy annotation did not survive the SimpleITK round trip: wrote {LEAF_IDS}, "
        f"read back {sorted(got)[:12]}{'...' if len(got) > 12 else ''}")
    assert len(atlas.structures) == 11, len(atlas.structures)


def _widget(viewer, name_fragment):
    """The inner widget of the dock whose name contains `name_fragment`."""
    docks = viewer.window._dock_widgets
    matches = [k for k in docks if name_fragment in k]
    assert matches, f"no dock matching {name_fragment!r}; have {sorted(docks)}"
    return docks[matches[0]].widget()


def _button(widget, text_fragment):
    from mask import paint_mask as pm
    matches = [b for b in widget.findChildren(pm.QPushButton) if text_fragment in b.text()]
    assert matches, f"no button matching {text_fragment!r}"
    return matches[0]


def _tree_item(tree, structure_id):
    """The ontology tree's row for one structure id.

    By id, not by name: the row text carries the acronym and the voxel count
    too, and matching on a name substring is exactly the ambiguity the whole
    ids-not-names convention exists to avoid.
    """
    from mask import paint_mask as pm
    stack = [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
    while stack:
        item = stack.pop()
        if item.data(0, pm.Qt.UserRole) == structure_id:
            return item
        stack += [item.child(i) for i in range(item.childCount())]
    raise AssertionError(f"no tree row for structure {structure_id}")


# =====================================================================================
# paint_mask.py -- mode: guide
# =====================================================================================
def test_guide_mode_window(tmp, inputs):
    print("1. paint_mask mode: guide -- window, fill/outline switch, export...")
    import napari
    from mask import paint_mask as pm

    from shared import atlas_reference

    out = tmp / "guide.nii.gz"
    # With an atlas, so _add_ontology_picker really builds the "Atlas /
    # Ontology" dock -- the panel this covers is the one that gets used, and
    # atlas=None quietly skips it.
    pm._run_guide(SimpleNamespace(
        image_path=str(inputs.raw), output_path=str(out), existing_mask_path=None, damage_labels=[], fill_labels=[],
        region_labels={1: ["Isocortex"]}, region_ids={}, voxel_size_um=None,
        atlas=atlas_reference.atlas_reference_config({
            "atlas_annotation_path": str(inputs.annotation),
            "ontology_path": str(inputs.ontology),
            "atlas_resolution_um": 25})))
    viewer = napari.current_viewer()
    try:
        paint = viewer.layers["guide outline (paint here)"]
        # The two painting layers come first and in this order; the Reposition
        # section's three follow, hidden, and are asserted by name rather than
        # by an exact list so adding a panel layer is not a test edit.
        names = [l.name for l in viewer.layers]
        assert names[:2] == ["sample", "guide outline (paint here)"], names
        assert set(names[2:]) == {pm.FILL_LAYER_NAME, pm._REPOSITION_FRAGMENTS_LAYER,
                                  pm._REPOSITION_GHOST_LAYER}, names
        assert not any(viewer.layers[n].visible for n in names[2:] if n != pm.FILL_LAYER_NAME), \
            "reposition layers must start hidden -- most samples never cracked"
        assert viewer.layers.selection == {viewer.layers["guide outline (paint here)"]}, \
            "the region brush stays selected, not the fragments layer added after it"
        assert any("Ontology" in k for k in viewer.window._dock_widgets), \
            "the ontology picker did not build its panel"

        tools = _widget(viewer, "Export & tools")
        # WHICH sample is open, on screen rather than only in the config: the
        # window title carries its name, and the banner pinned above the tools
        # sections carries the paths behind it (with the full path as the
        # tooltip, since the dock is narrower than they are).
        assert "sample_registration" in viewer.title, viewer.title
        banner = [(l.text(), l.toolTip()) for l in tools.findChildren(pm.QLabel)]
        assert ("sample_registration", str(inputs.raw)) in banner, banner
        assert any(text.startswith("image:") and tip == str(inputs.raw)
                   for text, tip in banner), banner
        assert any(text.startswith("export:") and tip == str(out)
                   for text, tip in banner), banner
        assert not any(text.startswith("resume:") for text, _ in banner), \
            "no existing_mask_path was given, so that row must be dropped, not shown empty"

        # Regions are FILLED by default in both modes -- napari's own default,
        # never overridden here, and the thing single_sample.py was changed to
        # agree with.
        checkbox = [b for b in tools.findChildren(pm.QCheckBox)
                    if "outline only" in b.text()][0]
        assert paint.contour == 0, "a region layer must start filled, not as an outline"
        checkbox.setChecked(True)
        assert paint.contour == 1, "the outline switch did not reach the paint layer"
        checkbox.setChecked(False)
        assert paint.contour == 0

        paint.data[2, 40:120, 40:120] = 1
        paint.data[6, 60:140, 60:140] = 1
        paint.refresh()
        _button(_widget(viewer, "Export & tools"), "Export Outline").click()

        assert out.exists(), "Export Outline wrote no volume"
        sidecar = json.loads((tmp / "guide.regions.json").read_text())
        assert sidecar["annotated_slices"] == {"1": [2, 6]}, sidecar["annotated_slices"]
        assert sidecar["fill_labels"] == [], sidecar

        # Missing tissue: the button, its own layer, out as FILL_LABEL. Defect 1
        # spans a region keyframe (2, 6 lie in 1..7) and covers region paint;
        # defect 2 sits elsewhere.
        _widget(viewer, "Ontology").findChild(pm.QPushButton, "partition_fill").click()
        fill = viewer.layers[pm.FILL_LAYER_NAME]
        assert viewer.layers.selection == {fill} and fill.selected_label == 1
        for z in (1, 7):
            fill.data[z, 70:90, 70:90] = 1
        for z in (3, 5):
            fill.data[z, 150:170, 10:30] = 2
        drawn, holes = paint.data.copy(), fill.data.copy()
        _button(tools, "Export Outline").click()
        sidecar = json.loads((tmp / "guide.regions.json").read_text())
        assert sidecar["fill_labels"] == [pm.FILL_LABEL], sidecar
        assert sidecar["annotated_slices"] == {"1": [2, 6], "255": [1, 3, 5, 7]}, sidecar
        import SimpleITK as sitk
        volume = sitk.GetArrayFromImage(sitk.ReadImage(str(out)))
        assert (volume[4, 72:88, 72:88] == pm.FILL_LABEL).all() and volume[2, 80, 80] == pm.FILL_LABEL
    finally:
        viewer.close()

    # Reopened: regions AND defects exactly as drawn, nothing lost under the hole.
    pm._run_guide(SimpleNamespace(
        image_path=str(inputs.raw), output_path=str(out), existing_mask_path=str(out),
        damage_labels=[], fill_labels=[], region_labels={}, region_ids={}, voxel_size_um=None,
        atlas=atlas_reference.atlas_reference_config({
            "atlas_annotation_path": str(inputs.annotation),
            "ontology_path": str(inputs.ontology),
            "atlas_resolution_um": 25})))
    viewer = napari.current_viewer()
    try:
        assert np.array_equal(viewer.layers["guide outline (paint here)"].data, drawn)
        fill = viewer.layers[pm.FILL_LAYER_NAME]
        assert np.array_equal(fill.data, holes)
        # Every defect erased: a re-export forgets them.
        fill.data[:] = 0
        _button(_widget(viewer, "Export & tools"), "Export Outline").click()
        assert json.loads((tmp / "guide.regions.json").read_text())["fill_labels"] == []
        assert not (tmp / "guide_fill_keyframes.npz").exists()
    finally:
        viewer.close()
    print("   OK")


# =====================================================================================
# paint_mask.py -- mode: labels
# =====================================================================================
def test_labels_mode_window(tmp, inputs):
    print("2. paint_mask mode: labels -- raw-grid canvas, partition panel, export...")
    import napari
    import SimpleITK as sitk
    from mask import paint_mask as pm
    from shared import atlas_reference, hover_bar

    out = tmp / "corrected_guide.nii.gz"
    pm._run_labels(SimpleNamespace(
        mode="labels", image_path=str(inputs.raw), output_path=str(out),
        labels_path=str(inputs.labels), dense_output_path=None, resume_from=None,
        partition_path=str(inputs.partition), min_region_mm3=0.0,
        voxel_size_um=RAW_VOXEL_UM, labels_voxel_size_um=None,
        region_labels={}, region_ids={},
        atlas=atlas_reference.atlas_reference_config({
            "atlas_annotation_path": str(inputs.annotation),
            "ontology_path": str(inputs.ontology),
            "atlas_resolution_um": 25})))
    viewer = napari.current_viewer()
    try:
        paint = viewer.layers["regions (paint here)"]
        # THE point of the mode: the canvas is the raw stack, with the
        # registration regridded up onto it -- not the other way round.
        assert paint.data.shape == RAW_SHAPE, (
            f"the canvas is {paint.data.shape}, but painting must happen on the raw grid "
            f"{RAW_SHAPE} -- the isotropic grid's planes were never imaged")
        assert paint.data.any(), "the collapsed registration came out empty"
        assert "registration as-is (read-only)" in viewer.layers

        # Same banner as guide mode, plus the registration being corrected --
        # "which file of which sample" is the question this mode most needs
        # answered before an hour of painting (see pm._sample_banner).
        assert "sample_registration" in viewer.title, viewer.title
        banner = [(l.text(), l.toolTip())
                  for l in _widget(viewer, "Export & tools").findChildren(pm.QLabel)]
        assert ("sample_registration", str(inputs.raw)) in banner, banner
        assert any(text.startswith("registration:") and tip == str(inputs.labels)
                   for text, tip in banner), banner
        assert any(text.startswith("dense out:") and tip.endswith("corrected_guide_atlas.nii.gz")
                   for text, tip in banner), banner

        # The SAME label panel guide mode has: assign / remove, not split / merge.
        panel = _widget(viewer, "Ontology")
        assigned = panel.findChild(pm.QTreeWidget, "assignment_tree")
        tree = panel.findChild(pm.QTreeWidget, "ontology_tree")
        spin = panel.findChild(pm.QSpinBox, "ontology_brush_label")

        def labels():
            """{brush label: [region ids]} as the assignment tree shows it."""
            out = {}
            for i in range(assigned.topLevelItemCount()):
                head = assigned.topLevelItem(i)
                out[head.data(0, pm.Qt.UserRole)] = [
                    head.child(k).data(1, pm.Qt.UserRole) for k in range(head.childCount())]
            return out

        def pick(structure_id):
            tree.setCurrentItem(_tree_item(tree, structure_id))

        def assign(structure_id, label):
            pick(structure_id)
            spin.setValue(label)
            panel.findChild(pm.QPushButton, "ontology_assign").click()

        def remove(label, structure_id=None):
            """Remove one region row, or the whole label row, in the lower tree."""
            head = next(assigned.topLevelItem(i) for i in range(assigned.topLevelItemCount())
                        if assigned.topLevelItem(i).data(0, pm.Qt.UserRole) == label)
            row = head if structure_id is None else next(
                head.child(k) for k in range(head.childCount())
                if head.child(k).data(1, pm.Qt.UserRole) == structure_id)
            assigned.clearSelection()
            row.setSelected(True)
            panel.findChild(pm.QPushButton, "assignment_remove").click()

        assert labels() == {1: [688], 2: [1129]}, labels()
        assert spin.maximum() == pm.FILL_LABEL - 1, "the missing-tissue label is reserved"

        # Picking changes nothing.
        pick(315)                                        # Isocortex
        assert labels() == {1: [688], 2: [1129]}, "picking must not change the labels"

        # Assign: any free number, several regions per label, and the
        # registration recollapses under it.
        before = paint.data.copy()
        assign(315, 7)
        assign(1080, 7)
        assert labels()[7] == [315, 1080] and paint.selected_label == 7, labels()
        assert (paint.data == 7).any(), "assigning must recollapse the paint layer"
        assign(1129, 7)
        assert labels()[7] == [315, 1080], "a region on label 2 must not land on a second label"

        # A hand-painted voxel survives whatever happens to the labels.
        z, y, x = np.argwhere(paint.data == 0)[0] if (paint.data == 0).any() else (0, 0, 0)
        was = int(paint.data[z, y, x])
        paint.data[z, y, x] = 2 if was != 2 else 1
        kept = int(paint.data[z, y, x])

        # Remove one region, then the rest, then the empty label itself.
        remove(7, 1080)
        assert labels()[7] == [315], labels()
        remove(7)
        assert labels()[7] == [], "an emptied label stays listed, as in guide mode"
        assert paint.data[z, y, x] == kept, "hand edits must survive"
        paint.data[z, y, x] = was
        assert np.array_equal(paint.data, before), "the voxels go back to the label above"
        remove(7)
        assert labels() == {1: [688], 2: [1129]}, labels()

        # The fill button moves to its own layer; a label row moves back.
        panel.findChild(pm.QPushButton, "partition_fill").click()
        assert viewer.layers.selection == {viewer.layers[pm.FILL_LAYER_NAME]}
        assigned.topLevelItem(0).setSelected(True)
        assert viewer.layers.selection == {paint} and paint.selected_label == 1

        iso_label = 3
        assign(315, iso_label)

        # "exclude" (tissue the atlas does not have), as in guide mode: a label
        # of its own, and nothing is recollapsed for it.
        before = paint.data
        assign(pm.DAMAGE_ID, 1)
        assert pm.DAMAGE_ID not in labels()[1], "a region label cannot also be exclude"
        assign(pm.DAMAGE_ID, 9)
        assert labels()[9] == [pm.DAMAGE_ID] and paint.selected_label == 9
        assert paint.data is before

        # The whole annotation, not just the partition's handful of groups,
        # and in atlas_view's OWN colour indices so the two tools agree.
        regions = viewer.layers["atlas regions (all, read-only)"]
        assert regions.data.shape == LABELS_SHAPE, \
            "the region reference belongs on the registration's grid"
        assert viewer.layers.index(regions) < viewer.layers.index(paint), \
            "the reference must sit UNDER the paint layer, or it hides what you draw"
        atlas_ref = atlas_reference.load_atlas_reference(
            atlas_reference.atlas_reference_config({
                "atlas_annotation_path": str(inputs.annotation),
                "ontology_path": str(inputs.ontology),
                "atlas_resolution_um": 25}), include_template=False)
        # (z, y, x) = (5, 10, 1) is in the first slab, i.e. Isocortex (315).
        assert int(regions.data[5, 10, 1]) == atlas_ref.index_of_id[315], \
            "the layer must hold compact present_ids indices, which is what makes the "\
            "colours identical to visualization/atlas_view.py's"

        # ...and the bottom bar reads that region's whole ancestor chain off
        # it, in the colour the layer is drawing it in. Driven through the
        # viewer's own callback, world coordinates and all, because a
        # LAYER-level callback is delivered to the active layer only -- which
        # is exactly why this panel used to sit there empty.
        bar = _widget(viewer, "Region under cursor")
        # Width decides how many levels fit, and an off-screen window's docks are
        # narrow -- so give the bar the room a real window would.
        bar.resize(1400, 64)
        assert viewer.mouse_move_callbacks, "nothing is watching the cursor"
        on_move = viewer.mouse_move_callbacks[0]
        on_move(viewer, SimpleNamespace(position=(5 * 25.0, 10 * 25.0, 1 * 25.0)))
        text = bar.text()
        assert "Isocortex" in text and "Cerebral cortex" in text, text
        assert text.index("Cerebral cortex") < text.index("Isocortex"), \
            "the chain runs root -> leaf, shallowest first"
        rgba = regions.colormap.map(np.array([atlas_ref.index_of_id[315]]))[0]
        assert hover_bar.colours(rgba)[0] in bar.styleSheet(), \
            "the strip must be painted the region's own colour"
        # The id rides along so it can be pasted straight back into the
        # search box below -- which is the other half of this:
        assert "[315]" in text, text
        search = panel.findChild(pm.QLineEdit, "ontology_search")
        search.setText("315")
        assert not _tree_item(tree, 315).isHidden(), "searching an id must find its region"
        assert _tree_item(tree, 1080).isHidden(), "...and hide the ones it does not match"
        search.setText("isocortex 315")      # terms are ANDed, in any order
        assert not _tree_item(tree, 315).isHidden(), "name + id together must still match"
        search.setText("315 nonesuch")
        assert _tree_item(tree, 315).isHidden(), "every term has to match, not just one"
        search.setText("")

        # Off the volume: the bar says so instead of holding the last region.
        on_move(viewer, SimpleNamespace(position=(1e6, 1e6, 1e6)))
        assert "Isocortex" not in bar.text(), bar.text()
        for z in (2, 6):
            plane = paint.data[z]
            ys, xs = np.nonzero(plane != 0)
            plane[ys[:len(ys) // 8], xs[:len(ys) // 8]] = iso_label
            plane[150:190, 150:190] = 9
        paint.refresh()

        # A voxel that was actually corrected says so in the bar, on top of
        # the atlas chain -- that is what tells a correction apart from a
        # region left alone, once the whole plane counts as a keyframe.
        zyx = np.argwhere(paint.data != viewer.layers["registration as-is (read-only)"].data)[0]
        scale = RAW_VOXEL_UM[::-1]
        on_move(viewer, SimpleNamespace(position=tuple(c * s for c, s in zip(zyx, scale))))
        assert "REPAINTED" in bar.text(), bar.text()

        # A cracked piece, grabbed and left unposed -- test 4 reopens this
        # export under new names and has to find it again.
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        frag_data = frag.data.copy()
        frag_data[2, 20:40, 20:40] = 2
        frag.data = frag_data

        _button(_widget(viewer, "Export & tools"), "Export Guide + Atlas").click()

        atlas_out = tmp / "corrected_guide_atlas.nii.gz"
        for path in (out, atlas_out, tmp / "corrected_guide.regions.json",
                     tmp / "corrected_guide.annotated_slices.json",
                     tmp / "corrected_guide_atlas.keyframes.json",
                     tmp / "corrected_guide.reposition.json",
                     tmp / "corrected_guide_fragments.nii.gz"):
            assert path.exists(), f"Export wrote no {path.name}"

        guide = sitk.GetArrayFromImage(sitk.ReadImage(str(out)))
        dense = sitk.GetArrayFromImage(sitk.ReadImage(str(atlas_out)))
        assert guide.shape == RAW_SHAPE and dense.shape == RAW_SHAPE
        assert not guide[0].any() and not guide[-1].any(), \
            "the sparse guide must stay empty outside the keyframe span"
        assert dense[0].any() and dense[-1].any(), \
            "the dense volume must carry the registration on every plane"

        meta = json.loads((tmp / "corrected_guide_atlas.keyframes.json").read_text())
        assert meta["hand_drawn_slices"] == [2, 6], meta["hand_drawn_slices"]
        assert meta["damage_labels"] == [9] and "9" not in meta["region_ids"], meta
        regions_meta = json.loads((tmp / "corrected_guide.regions.json").read_text())
        assert regions_meta["damage_labels"] == [9], regions_meta
        assert "9" not in regions_meta["region_ids"], regions_meta
        assert (guide[4, 155:185, 155:185] == 9).all(), "exclude interpolates between keyframes"
        assert meta["baseline_labels_path"].endswith("sample_labels_in_sample.nii.gz")
        assert meta["grids"]["raw_shape_zyx"] == list(RAW_SHAPE)
        assert meta["grids"]["labels_shape_zyx"] == list(LABELS_SHAPE)
        # Nesting reached the sidecar, so the atlas-side subtraction survives a resume.
        assert meta["atlas_exclude_ids"], "a nested partition must record atlas_exclude_ids"
    finally:
        viewer.close()
    print("   OK")


def test_labels_mode_resume(tmp, inputs):
    print("3. paint_mask mode: labels -- reopening restores the keyframes and the partition...")
    import napari
    from mask import paint_mask as pm
    from shared import atlas_reference

    out = tmp / "corrected_guide.nii.gz"
    pm._run_labels(SimpleNamespace(
        mode="labels", image_path=str(inputs.raw), output_path=str(out),
        labels_path=str(inputs.labels), dense_output_path=None, resume_from=None,
        partition_path=str(inputs.partition), min_region_mm3=0.0,
        voxel_size_um=RAW_VOXEL_UM, labels_voxel_size_um=None,
        region_labels={}, region_ids={},
        atlas=atlas_reference.atlas_reference_config({
            "atlas_annotation_path": str(inputs.annotation),
            "ontology_path": str(inputs.ontology),
            "atlas_resolution_um": 25})))
    viewer = napari.current_viewer()
    try:
        paint = viewer.layers["regions (paint here)"]
        rows = _widget(viewer, "Ontology").findChild(pm.QTreeWidget, "assignment_tree")
        # The edited labels came back from the sidecar, not the seed file.
        listed = {rows.topLevelItem(i).data(0, pm.Qt.UserRole): rows.topLevelItem(i)
                  for i in range(rows.topLevelItemCount())}
        assert listed[9].child(0).data(1, pm.Qt.UserRole) == pm.DAMAGE_ID, \
            "the exclude label must survive a resume"
        assert rows.topLevelItemCount() > 2, "a resume must restore the partition it was saved with"

        # Exactly the hand-drawn planes differ from the baseline again -- the
        # interpolated ones in between were re-derived, not trusted.
        baseline = viewer.layers["registration as-is (read-only)"].data
        assert sorted(pm.plane_keyframes(paint.data, baseline)) == [2, 6], \
            "resume must restore the keyframes, and ONLY the keyframes"
    finally:
        viewer.close()
    print("   OK")


# =====================================================================================
# single_sample.py
# =====================================================================================
def test_labels_mode_resume_from(tmp, inputs):
    print("4. paint_mask mode: labels -- resume_from reads one archive, writes another...")
    import napari
    from mask import paint_mask as pm
    from shared import atlas_reference

    # Round 1's archive, written by tests 2/3. Resuming from it while exporting
    # under new names must leave it exactly as it was -- that is the whole
    # point of splitting the read path off the write path.
    round1 = tmp / "corrected_guide_atlas.nii.gz"
    round1_sidecar = tmp / "corrected_guide_atlas.keyframes.json"
    before = (round1.read_bytes(), round1_sidecar.read_bytes())

    out2 = tmp / "round2.nii.gz"
    dense2 = tmp / "round2_atlas.nii.gz"
    pm._run_labels(SimpleNamespace(
        mode="labels", image_path=str(inputs.raw), output_path=str(out2),
        labels_path=str(inputs.labels), dense_output_path=str(dense2),
        resume_from=str(round1),
        partition_path=str(inputs.partition), min_region_mm3=0.0,
        voxel_size_um=RAW_VOXEL_UM, labels_voxel_size_um=None,
        region_labels={}, region_ids={},
        atlas=atlas_reference.atlas_reference_config({
            "atlas_annotation_path": str(inputs.annotation),
            "ontology_path": str(inputs.ontology),
            "atlas_resolution_um": 25})))
    viewer = napari.current_viewer()
    try:
        paint = viewer.layers["regions (paint here)"]
        baseline = viewer.layers["registration as-is (read-only)"].data
        assert sorted(pm.plane_keyframes(paint.data, baseline)) == [2, 6], \
            "resume_from must restore round 1's keyframes"
        assert _widget(viewer, "Ontology").findChild(
            pm.QTreeWidget, "assignment_tree").topLevelItemCount() > 2, \
            "resume_from must restore round 1's partition too"
        # ...and the fragments, which are the case a new output name used to
        # lose: round 1's plan sits next to round 1's GUIDE stem, and nothing
        # in this config names it -- the dense file's sidecar does, via the
        # guide_path it recorded when it was written.
        assert (viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER].data == 2).any(), \
            "the fragment grabbed in round 1 did not survive the new output names"

        _button(_widget(viewer, "Export & tools"), "Export Guide + Atlas").click()
        for path in (out2, dense2, tmp / "round2_atlas.keyframes.json",
                     tmp / "round2.regions.json"):
            assert path.exists(), f"Export wrote no {path.name}"
        # The archive that was READ is untouched, byte for byte.
        assert (round1.read_bytes(), round1_sidecar.read_bytes()) == before, \
            "resume_from must not write back to the file it resumed from"
        # ...and the new one still points at the registration as its baseline,
        # never at the dense file it was resumed from.
        meta = json.loads((tmp / "round2_atlas.keyframes.json").read_text())
        assert meta["baseline_labels_path"].endswith("sample_labels_in_sample.nii.gz"), meta
        assert meta["hand_drawn_slices"] == [2, 6], meta["hand_drawn_slices"]
    finally:
        viewer.close()
    print("   OK")


def test_single_sample_fill_switch():
    print("5. single_sample: regions filled by default, outline one click away...")
    import napari
    import single_sample

    viewer = napari.Viewer(show=False)
    try:
        viewer.add_labels(np.ones((4, 10, 10), dtype=np.uint32), name="Atlas Regions")
        viewer.add_labels(np.ones((4, 10, 10), dtype=np.uint32), name=">> Highlight Atlas <<")

        class Stub:
            REGION_LAYER_NAMES = single_sample.MainController.REGION_LAYER_NAMES
            _apply_region_contour = single_sample.MainController._apply_region_contour

        stub = Stub()
        stub.viewer = viewer
        stub.cb_outline = SimpleNamespace(isChecked=lambda: False)
        stub._apply_region_contour()
        assert viewer.layers["Atlas Regions"].contour == 0, \
            "brain regions must be FILLED by default -- outline-only hides which region is which"

        stub.cb_outline = SimpleNamespace(isChecked=lambda: True)
        stub._apply_region_contour()
        assert viewer.layers["Atlas Regions"].contour == 1
        # The search-result highlight deliberately does not follow: contouring
        # it would hide the thing the user just searched for.
        assert viewer.layers[">> Highlight Atlas <<"].contour == 0
    finally:
        viewer.close()
    print("   OK")


def test_single_sample_density_heat_map():
    print("5b. single_sample: the cell-density heat map is the cells, blurred, in place...")
    import napari
    import pandas as pd
    from PyQt5.QtWidgets import QComboBox, QDoubleSpinBox, QLabel
    import single_sample as ss

    viewer = napari.Viewer(show=False)
    try:
        grid = (12, 20, 20)
        viewer.add_image(np.zeros(grid, dtype=np.float32), name="Raw Image")
        viewer.add_labels(np.ones(grid, dtype=np.uint32), name="Atlas Regions")

        # Two classes of the same marker plus one of another, one background
        # cell (mapped_id 0) and one cell off the far edge of the grid.
        cells = pd.DataFrame({
            "z": [6.0, 6.0, 6.0, 6.0, 6.0, 99.0],
            "y": [10.0, 10.0, 11.0, 6.0, 10.0, 10.0],
            "x": [10.0, 10.0, 10.0, 6.0, 10.0, 10.0],
            "class_name": ["neuron_GFP", "glia_GFP", "neuron_GFP",
                           "neuron_RFP", "neuron_GFP", "neuron_GFP"],
            "mapped_id": [315, 315, 315, 315, 0, 315],
        })

        class Stub:
            DENSITY_LAYER_NAME = ss.MainController.DENSITY_LAYER_NAME
            DENSITY_FALLBACK_VOXEL_UM = ss.MainController.DENSITY_FALLBACK_VOXEL_UM
            for _name in ("_refresh_density", "_density_points", "_populate_density_classes",
                          "_grid_voxel_um"):
                locals()[_name] = getattr(ss.MainController, _name)
            del _name

        stub = Stub()
        stub.viewer = viewer
        stub.current_cells_df = cells
        stub.density_grid_shape = grid
        stub.density_voxel_um = (20.0, 20.0, 20.0)
        stub.cb_show_bg = SimpleNamespace(isChecked=lambda: False)
        stub.cb_density = SimpleNamespace(isChecked=lambda: False)
        stub.lbl_density = QLabel()
        stub.combo_density_class = QComboBox()
        stub.spin_density_sigma = QDoubleSpinBox()
        stub.spin_density_sigma.setRange(0.0, 2000.0)
        stub.spin_density_sigma.setValue(0.0)

        stub._populate_density_classes(cells)
        labels = [stub.combo_density_class.itemText(i)
                  for i in range(stub.combo_density_class.count())]
        assert labels[0] == "All classes", labels
        # neuron_GFP and glia_GFP are one marker: the YOLO soma call is not a
        # cell type this project distinguishes, and splitting the heat map by
        # it would halve every count for no reason.
        assert "marker · GFP" in labels and "marker · RFP" in labels, labels
        assert "class · neuron_GFP" in labels, labels

        # Off = no layer at all, not an empty one.
        stub._refresh_density()
        assert stub.DENSITY_LAYER_NAME not in viewer.layers

        stub.cb_density = SimpleNamespace(isChecked=lambda: True)
        stub._refresh_density()
        layer = viewer.layers[stub.DENSITY_LAYER_NAME]
        assert layer.data.shape == grid, layer.data.shape
        # Painted on the display grid itself, so world coordinates are grid
        # indices -- the same frame the cell points and the labels live in.
        assert tuple(layer.translate) == (0, 0, 0) and tuple(layer.scale) == (1, 1, 1)
        # Sits above the greyscale it is read against and below the atlas, or
        # it hides the outlines the sample is being judged against.
        assert [l.name for l in viewer.layers].index(stub.DENSITY_LAYER_NAME) == 1

        # sigma=0 -> raw counts / voxel volume. Four cells go in: the two at
        # the same voxel, the one next to them, the RFP one. The background
        # cell and the off-grid one do not.
        voxel_mm3 = (20e-3) ** 3
        assert np.isclose(layer.data.sum() * voxel_mm3, 4.0), layer.data.sum() * voxel_mm3
        assert np.isclose(layer.data[6, 10, 10] * voxel_mm3, 2.0), "two cells in one voxel"
        assert "1 cell(s) fell outside" in stub.lbl_density.text(), stub.lbl_density.text()

        # Blurring conserves the total (normalised kernel) -- that is what
        # makes cells/mm^3 mean anything after the blur.
        stub.spin_density_sigma.setValue(40.0)   # 2 voxels at 20 um
        stub._refresh_density()
        blurred = viewer.layers[stub.DENSITY_LAYER_NAME].data
        # rtol, not exact: the kernel is normalised, but whatever it pushes past
        # the edge of the grid is gone. Every cell here sits >= 3 sigma inside.
        assert np.isclose(blurred.sum() * voxel_mm3, 4.0, rtol=0.02), blurred.sum() * voxel_mm3
        assert blurred[6, 10, 10] < 2.0 / voxel_mm3, "the peak must spread out, not stay put"
        assert blurred[6, 12, 10] > 0, "and reach its neighbours"

        # One marker group only: neuron_GFP + glia_GFP, minus the background
        # one and the off-grid one = 3 cells.
        stub.spin_density_sigma.setValue(0.0)
        stub.combo_density_class.setCurrentIndex(labels.index("marker · GFP"))
        stub._refresh_density()
        gfp = viewer.layers[stub.DENSITY_LAYER_NAME].data
        assert np.isclose(gfp.sum() * voxel_mm3, 3.0), gfp.sum() * voxel_mm3

        # Background cells follow the same switch the points do.
        stub.cb_show_bg = SimpleNamespace(isChecked=lambda: True)
        stub._refresh_density()
        assert np.isclose(viewer.layers[stub.DENSITY_LAYER_NAME].data.sum() * voxel_mm3, 4.0)

        # A grid whose voxel size nothing records falls back rather than
        # refusing to draw -- only the scale depends on it.
        assert stub._grid_voxel_um([None, "/nope.tif"], 0) == (20.0, 20.0, 20.0)
    finally:
        viewer.close()
    print("   OK")


def _repositioned_sample(tmp, inputs):
    """A sample directory that looks like a run WITH a reposition plan.

    The geometry is the real one in miniature: a flap grabbed on the raw stack
    (2.6/2.6/32 um) and swung 250 um along x, and the label volume the
    registration would have produced on the 25 um isotropic grid -- carrying
    the flap's regions where the flap ENDS UP, which is exactly what leaves
    them reading as background over the flap's real position in the raw stack.

    The label volume is built by moving the outline FORWARD with the pipeline's
    own `apply_to_labels`, so the fixture states the thing being undone rather
    than a hand-typed guess at where it lands.
    """
    import SimpleITK as sitk
    import yaml
    from registration_ants import reposition as rp
    import single_sample as ss

    d = tmp / "repos_sample"
    d.mkdir(exist_ok=True)

    # The flap outline, SPARSE (only the grabbed planes carry voxels), on the
    # raw grid -- exactly what paint_mask's Reposition panel exports.
    frag_raw = np.zeros(RAW_SHAPE, dtype=np.uint8)
    frag_raw[2, 20:70, 20:60] = 1
    frag_raw[6, 20:70, 20:60] = 1
    frag_path = d / "flap_fragments.nii.gz"
    sitk.WriteImage(sitk.GetImageFromArray(frag_raw), str(frag_path))

    # Far enough that the flap's two positions do not overlap: an overlapping
    # pair is the harder case but a much weaker fixture, since a restore that
    # did nothing at all would still look half right.
    shift_um = 250.0
    plan = rp.make_plan(RAW_SHAPE, RAW_UM,
                        [rp.make_fragment(1, [rp.make_keyframe(2, tx_um=shift_um),
                                              rp.make_keyframe(6, tx_um=shift_um)], "flap")],
                        image_path=str(inputs.raw), labels_path=str(frag_path))
    plan_path = d / "flap.reposition.json"
    rp.write_plan(plan_path, plan)

    # The 25 um isotropic grid the pipeline resamples that raw stack onto:
    # round(size * spacing / target) per axis, the arithmetic
    # ants.resample_image does.
    grid_um = 25.0
    grid_voxel = (grid_um,) * 3
    shape = tuple(int(round(n * um / grid_um))
                  for n, um in zip(RAW_SHAPE, (RAW_UM[2], RAW_UM[1], RAW_UM[0])))

    plan_here = rp.rescale_plan(plan, grid_voxel, image_shape_zyx=shape)
    here = ss.fragments_on_grid(frag_path, plan, shape, grid_voxel) == 1
    moved = rp.apply_to_labels(here.astype(np.uint8), plan_here) == 1
    # The planes the plan actually moves. Rounding the keyframe planes onto a
    # grid with a different z spacing can leave the outline reaching one plane
    # past the transform's span, and that plane stays put -- "outside the
    # keyframe span, identity", the same rule as on the grid it was drawn on.
    moves = np.zeros(shape[0], dtype=bool)
    moves[rp.fragment_source_planes(plan_here["fragments"][0], shape[0])] = True
    labels = np.zeros(shape, dtype=np.uint32)
    labels[:, 15:, :] = 1129                       # tissue that never moves
    labels[moved] = 315                            # the flap's regions, where it ended up
    labels_img = sitk.GetImageFromArray(labels)
    labels_img.SetSpacing(grid_voxel)
    sitk.WriteImage(labels_img, str(d / "flap_labels_in_sample.nii.gz"))

    # A cell table in cell_points.py's own column layout, on a detection grid
    # FINER than the painted one (as a real one is): columns 0-2 are the
    # original raw pixel positions, which reposition deliberately leaves alone,
    # while 3-5 are the resample-space index of where the cell ENDED UP.
    cells_um = np.array([RAW_UM[0] / 2, RAW_UM[1] / 2, RAW_UM[2] / 2])   # (x, y, z)
    rows, on_flap_rows = [], []
    for i, (z, y, x, on_flap) in enumerate([(3, 40, 40, True), (5, 30, 50, True),
                                            (3, 120, 100, False), (5, 150, 150, False)]):
        um = np.array([x * RAW_UM[0], y * RAW_UM[1], z * RAW_UM[2]])
        moved_um = um + [shift_um if on_flap else 0.0, 0.0, 0.0]
        raw_px = um / cells_um
        fine = moved_um / grid_um
        rows.append(list(raw_px) + list(fine) + [0.0, 0.0, 0.0, 315 if on_flap else 1129,
                                                 "Isocortex" if on_flap else "Interbrain",
                                                 "", "", 0.9])
        if on_flap:
            on_flap_rows.append(i)
    cells_dir = d / "cell_registration" / "flapclass"
    cells_dir.mkdir(parents=True, exist_ok=True)
    with open(cells_dir / "cell_registration.csv", "w") as handle:
        for row in rows:
            handle.write(",".join(str(v) for v in row) + "\n")

    # The config snapshot run_pipeline.sh leaves in output_dir -- the only
    # thing that says this sample was repositioned at all.
    (d / "pipeline.yaml").write_text(yaml.safe_dump(
        {"sample": {"name": "flap", "raw_tiff": str(inputs.raw),
                    "voxel_size_um": RAW_UM, "reposition_plan": str(plan_path)},
         "cells": {"cell_centroids_dir": str(d), "voxel_size_um": [float(v) for v in cells_um]}}))
    return SimpleNamespace(dir=d, plan=plan_path, labels=labels, here=here, moves=moves,
                           frag_raw=frag_raw, grid_voxel=grid_voxel, cells_um=cells_um,
                           on_flap_rows=on_flap_rows)


def _centroid_um(mask, voxel_zyx_um):
    return np.array(np.nonzero(mask), dtype=float).mean(axis=1) * np.asarray(voxel_zyx_um)


def test_single_sample_fragments_moved_back(tmp, inputs):
    print("24. single_sample: a repositioned sample gets its atlas back on the raw geometry...")
    import napari
    from registration_ants import reposition as rp
    import single_sample as ss

    sample = _repositioned_sample(tmp, inputs)
    labels, here = sample.labels, sample.here
    on_flap = here & sample.moves[:, None, None]      # where the plan has something to say
    saved = dict(ss.CONFIG)
    ss.CONFIG.clear()
    ss.CONFIG.update({"sample_dir": str(sample.dir), "native_image_path": str(inputs.raw)})
    try:
        # 1. The plan is found through the run's own config snapshot -- nothing
        #    in this tool's config had to name it.
        plan_path, source = ss.find_reposition_plan(str(sample.dir))
        assert plan_path == str(sample.plan), (plan_path, source)
        assert "pipeline.yaml" in source, source

        # 2. The outline crosses grids without drifting. Centroids rather than
        #    bounding boxes: nearest-neighbour resampling grows an edge by up to
        #    half a source voxel, and a 32 um source voxel against a 25 um
        #    target one makes that the larger number of the two.
        raw_dense = rp.densify_fragments(sample.frag_raw) == 1
        drift = np.abs(_centroid_um(here, sample.grid_voxel)
                       - _centroid_um(raw_dense, (RAW_UM[2], RAW_UM[1], RAW_UM[0])))
        assert here.any() and (drift <= sample.grid_voxel).all(), \
            f"the flap outline moved by {drift} um on the way to the label grid"

        paths = ss.DataLoader.resolve_native_paths(str(sample.dir))
        stub = SimpleNamespace(target_dir=str(sample.dir), _restored_plan_image=None,
                               _check_plan_grid=ss.MainController._check_plan_grid)
        restored = ss.MainController._build_restored_labels(
            stub, labels, paths["labels"], paths["pipeline"])
        assert restored is not None, "a sample with a plan must get the extra volume"

        # 3. The flap's regions come back onto the flap's REAL position, which
        #    is where the complete atlas has nothing at all -- that gap reading
        #    as "background" is the whole reason this layer exists.
        assert on_flap.any() and (labels[on_flap] == 0).all(), \
            "the fixture is wrong: the complete atlas must NOT already cover the flap"
        assert (restored[on_flap] == 315).mean() > 0.9, \
            "the flap's regions did not come back onto the flap"

        # 4. ...and the socket it was folded into is emptied, not left holding a
        #    second copy of the same tissue.
        socket = (labels == 315) & sample.moves[:, None, None] & ~here
        assert socket.any() and (restored[socket] == 0).all(), \
            "the position the flap was moved to must be cleared"

        # 5. Everything off the flap is bit-identical: this is a display of the
        #    same registration, not a different one.
        elsewhere = ~on_flap & ~socket
        assert np.array_equal(restored[elsewhere], labels[elsewhere])

        # 6. The default follows which stack is on screen: the plan's own raw
        #    tiff (not repositioned) wants this layer, the pipeline's own
        #    resample (already repositioned) does not.
        stub._restored_plan_image = str(inputs.raw)
        assert ss.MainController._restored_layer_default(stub, stub._restored_plan_image)
        ss.CONFIG["native_image_path"] = str(sample.dir / "flap_fine_25um.nii.gz")
        assert not ss.MainController._restored_layer_default(stub, stub._restored_plan_image)

        # 7. The cells on a flap follow it back. Their original positions are
        #    already in the table (columns 0-2, which reposition leaves alone),
        #    so this is a unit conversion, not a second reposition -- and the
        #    cells that never moved must land exactly on the resample-space
        #    columns the pipeline itself wrote, which is what proves the units.
        ontology = ss.OntologyManager(str(inputs.ontology))
        cells = ss.DataLoader.load_cells_from_registration(
            str(sample.dir / "cell_registration"), ontology, coord_start=3)
        assert len(cells) == 4, cells
        assert ss.MainController._add_original_geometry_coords(stub, cells, paths["labels"])
        drift = np.abs(cells[["z_orig", "y_orig", "x_orig"]].values
                       - cells[["z", "y", "x"]].values).max(axis=1)
        stayed = np.ones(len(cells), bool)
        stayed[sample.on_flap_rows] = False
        assert (drift[stayed] < 1e-9).all(), \
            f"cells off a fragment must be where the pipeline put them: {drift[stayed]}"
        assert (drift[~stayed] > 1).all(), "cells on the fragment have to move"
        # ...and they land ON the flap, not merely somewhere else.
        for row in sample.on_flap_rows:
            z, y, x = (int(round(v)) for v in cells.loc[row, ["z_orig", "y_orig", "x_orig"]])
            assert here[z, y, x], f"restored cell {row} at {(z, y, x)} is off the flap outline"

        # 8. The switch swaps the volume hover/click/search READ, not just what
        #    is drawn -- a visible layer the hover does not read is exactly the
        #    "shows a region, says background" confusion this replaces.
        viewer = napari.Viewer(show=False)
        holder = ss.QWidget()
        try:
            viewer.add_labels(labels, name="Atlas Regions")
            viewer.add_labels(restored, name=ss.MainController.RESTORED_LAYER_NAME)
            cells[["z_moved", "y_moved", "x_moved"]] = cells[["z", "y", "x"]].values
            points = viewer.add_points(cells[["z", "y", "x"]].values, ndim=3, name="Cell: flap")
            points.metadata["cell_rows"] = cells.index.values
            viewer.add_points(np.empty((0, 3)), ndim=3, name="pins")   # stands in for 🚩
            switch = ss.QCheckBox(holder)
            searched = []
            ctl = SimpleNamespace(
                viewer=viewer, cb_restored=switch, _restored_choice_made=False,
                current_atlas_labels=None, last_hover_val=7, current_cells_df=cells,
                mode="Native", flagged_cells=[], flag_layer=None,
                RESTORED_LAYER_NAME=ss.MainController.RESTORED_LAYER_NAME,
                # moving the cells moves the density heat map with them; here
                # the layer never exists, so the switch just has to not trip
                # over it (see _apply_cell_geometry).
                DENSITY_LAYER_NAME=ss.MainController.DENSITY_LAYER_NAME,
                setup_flag_layer=lambda: None,
                perform_search=lambda: searched.append(True))
            for name in ("_sync_restored_layer", "_apply_cell_geometry", "_reproject_pins"):
                setattr(ctl, name, getattr(ss.MainController, name).__get__(ctl))
            switch.stateChanged.connect(lambda _s: ctl._sync_restored_layer())   # as setup_ui does

            ctl._sync_restored_layer(default_on=True)
            assert not switch.isHidden(), "a sample WITH fragments must show the switch"
            assert switch.isChecked(), "default_on must be applied the first time"
            assert viewer.layers[ss.MainController.RESTORED_LAYER_NAME].visible
            assert not viewer.layers["Atlas Regions"].visible, \
                "both at once draws the same atlas twice, once in each place"
            assert ctl.current_atlas_labels is restored
            assert ctl.last_hover_val == -1 and searched, \
                "swapping the volume must drop the hover cache and redo the highlight"
            assert np.allclose(points.data, cells[["z_orig", "y_orig", "x_orig"]].values), \
                "the cell points must follow the atlas, or the mismatch just moves house"

            # A pin follows its own cell: it is stored at the display position
            # it was made at, and its raw coordinates are what find it again.
            pinned = cells.iloc[sample.on_flap_rows[0]]
            ctl.flagged_cells.append({
                "mode": "Native", "raw_x": pinned["raw_x"], "raw_y": pinned["raw_y"],
                "raw_z": pinned["raw_z"], "z": pinned["z_moved"], "y": pinned["y_moved"],
                "x": pinned["x_moved"]})

            # The pair stays put and stays together: whichever is showing sits
            # directly on the other, and neither climbs over the layer above
            # them -- 🚩 Flagged Cells is up there, and pins under a
            # half-opaque labels layer are not pins.
            def order():
                names = [l.name for l in viewer.layers]
                return names, names.index("Atlas Regions"), \
                    names.index(ss.MainController.RESTORED_LAYER_NAME)

            names, i_complete, i_restored = order()
            assert i_restored == i_complete + 1, names
            assert names[-1] == "pins", names

            switch.setChecked(False)
            assert viewer.layers["Atlas Regions"].visible
            assert ctl.current_atlas_labels is labels
            assert np.allclose(points.data, cells[["z_moved", "y_moved", "x_moved"]].values)
            names, i_complete, i_restored = order()
            assert i_complete == i_restored + 1, names
            assert names[-1] == "pins", "the top slot is not ours"
            pin = ctl.flagged_cells[0]
            assert np.allclose([pin["z"], pin["y"], pin["x"]],
                               pinned[["z_moved", "y_moved", "x_moved"]].values.astype(float)), \
                "a pin left behind by the switch no longer marks the cell it was put on"
            switch.setChecked(True)
            assert np.allclose([ctl.flagged_cells[0][k] for k in "zyx"],
                               pinned[["z_orig", "y_orig", "x_orig"]].values.astype(float))

            # A later view reload must not overwrite what the user just chose,
            # whichever way round that choice went.
            chosen = switch.isChecked()
            ctl._sync_restored_layer(default_on=not chosen)
            assert switch.isChecked() == chosen, "the default must only be applied once"

            # Atlas Space View has no such volume: the switch goes away rather
            # than sitting there doing nothing.
            viewer.layers.remove(ss.MainController.RESTORED_LAYER_NAME)
            ctl._sync_restored_layer()
            assert switch.isHidden()
        finally:
            viewer.close()
            holder.deleteLater()

        # 9. No plan -> no layer. A sample with no fragments must not grow a
        #    second atlas volume that is a copy of the first. Last, because it
        #    rewrites the snapshot the rest of the test reads.
        (sample.dir / "pipeline.yaml").write_text("sample:\n  name: flap\n")
        assert ss.find_reposition_plan(str(sample.dir)) == (None, None)
        assert ss.MainController._build_restored_labels(
            stub, labels, paths["labels"], paths["pipeline"]) is None
    finally:
        ss.CONFIG.clear()
        ss.CONFIG.update(saved)
    print("   OK")


# =====================================================================================
# panel widths
# =====================================================================================
QT_DEFAULT_MAX = 16777215      # QWIDGETSIZE_MAX -- Qt's "no maximum"


def _code_only(path):
    """A file's executable text, with comments and strings dropped.

    A plain substring scan is not usable here: the very line that explains
    why setMaximumWidth must not come back contains the word
    setMaximumWidth, so the check would fail on its own documentation.
    """
    import tokenize

    with open(path, "rb") as handle:
        tokens = tokenize.tokenize(handle.readline)
        return "".join(tok.string for tok in tokens
                       if tok.type not in (tokenize.COMMENT, tokenize.STRING))


def _assert_resizable(widget, what):
    assert widget.minimumWidth() <= 1, (
        f"{what} has a minimum width of {widget.minimumWidth()} px, so the splitter cannot "
        f"be dragged narrower than that -- wrap it in ontology_tree_ui.shrinkable")
    assert widget.maximumWidth() == QT_DEFAULT_MAX, (
        f"{what} is capped at {widget.maximumWidth()} px and can never be widened past it -- "
        f"use ontology_tree_ui.set_dock_width for a STARTING width instead of setMaximumWidth")


def test_panels_are_resizable(tmp, inputs):
    print("6. both tools: every side panel can be dragged to any width...")
    import napari
    from mask import paint_mask as pm
    from shared import atlas_reference, ontology_tree_ui

    # The helper itself, against a real napari dock.
    viewer = napari.Viewer(show=False)
    try:
        from PyQt5.QtWidgets import QLabel, QVBoxLayout, QWidget
        panel = QWidget()
        QVBoxLayout(panel).addWidget(QLabel("a caption long enough to pin a panel's minimum "
                                            "width if nothing stops it from doing so"))
        pinned = panel.minimumSizeHint().width()
        assert pinned > 100, f"the caption should have been wide ({pinned} px) before shrinking"
        ontology_tree_ui.shrinkable(panel)
        dock = viewer.window.add_dock_widget(panel, area="left", name="width probe")
        ontology_tree_ui.set_dock_width(dock, 400)
        _assert_resizable(panel, "a shrinkable panel")
    finally:
        viewer.close()

    # ...and every panel BOTH paint_mask modes actually build, the ontology
    # tree included -- it is the deepest widget here and the easiest to pin.
    pm._run_guide(SimpleNamespace(
        image_path=str(inputs.raw), output_path=str(tmp / "widths_guide.nii.gz"),
        existing_mask_path=None, damage_labels=[], fill_labels=[],
        region_labels={}, region_ids={}, voxel_size_um=None,
        atlas=atlas_reference.atlas_reference_config({
            "atlas_annotation_path": str(inputs.annotation),
            "ontology_path": str(inputs.ontology),
            "atlas_resolution_um": 25})))
    viewer = napari.current_viewer()
    try:
        docks = viewer.window._dock_widgets
        assert any("Ontology" in k for k in docks), sorted(docks)
        for name in docks:
            _assert_resizable(docks[name].widget(), f"paint_mask guide mode's {name!r} panel")
    finally:
        viewer.close()

    pm._run_labels(SimpleNamespace(
        mode="labels", image_path=str(inputs.raw), output_path=str(tmp / "widths.nii.gz"),
        labels_path=str(inputs.labels), dense_output_path=None, resume_from=None,
        partition_path=str(inputs.partition), min_region_mm3=0.0,
        voxel_size_um=RAW_VOXEL_UM, labels_voxel_size_um=None,
        region_labels={}, region_ids={},
        atlas=atlas_reference.atlas_reference_config({
            "atlas_annotation_path": str(inputs.annotation),
            "ontology_path": str(inputs.ontology),
            "atlas_resolution_um": 25})))
    viewer = napari.current_viewer()
    try:
        docks = viewer.window._dock_widgets
        assert any("Ontology" in k for k in docks), sorted(docks)
        for name in docks:
            _assert_resizable(docks[name].widget(), f"paint_mask labels mode's {name!r} panel")
    finally:
        viewer.close()

    # single_sample builds its docks inside MainController, which needs a real
    # sample directory to construct -- so its two panels are checked at the
    # source level instead. Narrow on purpose: the bug being guarded against is
    # specifically a width CAP creeping back in, which is what made the region
    # panel un-widenable and is a one-liner to reintroduce.
    code = _code_only(ROOT / "single_sample.py")
    assert "setMaximumWidth" not in code, (
        "single_sample.py caps a panel's width again -- that is exactly what stops the "
        "region/ontology panel being dragged wider. Use ontology_tree_ui.set_dock_width.")
    assert "ontology_tree_ui.shrinkable" in code
    print("   OK")


# =====================================================================================
# the assignment panel, and how the panels are laid out
# =====================================================================================
def _open_guide(pm, tmp, inputs, atlas_reference, name, **overrides):
    """Guide mode with an atlas, opened on the synthetic inputs."""
    args = dict(
        image_path=str(inputs.raw), output_path=str(tmp / name), existing_mask_path=None, damage_labels=[], fill_labels=[],
        region_labels={}, region_ids={}, voxel_size_um=None,
        atlas=atlas_reference.atlas_reference_config({
            "atlas_annotation_path": str(inputs.annotation),
            "ontology_path": str(inputs.ontology),
            "atlas_resolution_um": 25}))
    args.update(overrides)
    pm._run_guide(SimpleNamespace(**args))
    import napari
    return napari.current_viewer()


def test_assignment_panel_drops_one_region(tmp, inputs):
    print("7. paint_mask guide mode: drop ONE region off a label, and hear about an empty one...")
    from mask import paint_mask as pm
    from shared import atlas_reference

    # Three regions on one brush label -- the case the panel exists for: a
    # label routinely carries a dozen, and taking one back out used to mean
    # finding it again in the 12-deep ontology tree above.
    viewer = _open_guide(pm, tmp, inputs, atlas_reference, "assign.nii.gz",
                         region_ids={1: [315, 1080, 822]})
    try:
        panel = _widget(viewer, "Ontology")
        tree = panel.findChild(pm.QTreeWidget, "assignment_tree")
        note = panel.findChild(pm.QLabel, "assignment_empty_note")
        assert tree is not None and note is not None, "the assignment panel is not a tree"

        head = tree.topLevelItem(0)
        assert tree.topLevelItemCount() == 1 and head.childCount() == 3, \
            "one brush label with its three regions listed under it"
        assert not note.isVisible(), "nothing is empty yet"

        # One region, straight off the list.
        [child] = [head.child(i) for i in range(head.childCount())
                   if head.child(i).data(1, pm.Qt.UserRole) == 1080]
        child.setSelected(True)
        _button(panel, "Remove selected").click()
        head = tree.topLevelItem(0)
        left = {head.child(i).data(1, pm.Qt.UserRole) for i in range(head.childCount())}
        assert left == {315, 822}, f"only the selected region should have gone, left {left}"

        # ...and the rest, which must NOT make the label disappear silently:
        # something is probably still painted with it, and an outline with no
        # region cannot be paired with an atlas structure downstream.
        head.setSelected(True)
        _button(panel, "Remove selected").click()
        head = tree.topLevelItem(0)
        assert head.childCount() == 0 and "NO REGION" in head.text(0), head.text(0)
        assert note.isVisible(), "an emptied brush label must say so, not vanish"
        assert "1" in note.text()

        # Removing an already-empty label is how the reminder is dismissed.
        head.setSelected(True)
        _button(panel, "Remove selected").click()
        assert not note.isVisible(), "removing an empty label again forgets it"
    finally:
        viewer.close()
    print("   OK")


def test_panels_are_tabbed_and_short(tmp, inputs):
    print("20. paint_mask guide mode: one left tab bar, one right panel, controls free to shrink...")
    from mask import paint_mask as pm
    from PyQt5.QtWidgets import QScrollArea
    from shared import atlas_reference

    viewer = _open_guide(pm, tmp, inputs, atlas_reference, "tabs.nii.gz")
    try:
        window = viewer.window._qt_window
        qt_viewer = viewer.window._qt_viewer
        docks = viewer.window._dock_widgets

        # Left: the layer controls and this tool's tools panel share one tab
        # bar. The LAYER LIST is deliberately not in it -- _tab_the_panels
        # keeps it stacked below and always visible, since it is what you
        # check after painting to see which layers exist. (This assertion
        # used to demand the opposite and had gone stale against that change.)
        ontology = docks[[k for k in docks if "Ontology" in k][0]]
        left = set(window.tabifiedDockWidgets(qt_viewer.dockLayerControls))
        assert docks["Export & tools"] in left, (
            "the left panels are stacked, not tabbed -- three docks down one column arrive "
            "as slivers")
        assert qt_viewer.dockLayerList not in left, (
            "the layer list must stay stacked and visible, not hidden behind a tab")
        assert qt_viewer.dockLayerList.isVisible(), "the layer list should be shown"

        # ...and the region panel is NOT one of them: it owns the right column
        # on its own, which is what the left/right swap was for.
        assert ontology not in left, "the region panel must have a column to itself"
        assert not window.tabifiedDockWidgets(ontology), \
            "nothing should share the region panel's column"

        # The tools are ONE dock of foldable sections -- tabs hid three panels
        # behind labels that had to be remembered, and each is only a handful
        # of controls. The first section opens, the rest start folded.
        tools = docks["Export & tools"]
        headers = {b.text().strip("\u25be\u25b8 "): b
                   for b in tools.widget().findChildren(pm.QPushButton) if b.isCheckable()}
        for title in ("EXPORT", "RELABEL", "ERASE", "DISPLAY"):
            assert title in headers, f"{title} is not a section of the tools panel"
        assert headers["EXPORT"].isChecked(), "the export section should start open"
        assert not headers["ERASE"].isChecked(), "the rest should start folded"
        erase_btn = _button(tools.widget(), "Polygon erase")
        assert not erase_btn.isVisible(), "a folded section must not show its controls"
        headers["ERASE"].setChecked(True)
        assert erase_btn.isVisible(), "clicking a header must open its section"

        # And the complaint that made a stacked column unusable in the first
        # place: the layer controls stop shrinking while they still own half
        # the column. Wrapped in a scroll area, the floor is the explicit
        # minimum rather than a dozen rows of controls.
        controls = qt_viewer.dockLayerControls
        assert isinstance(controls.widget(), QScrollArea), \
            "layer controls must scroll, or shrinking them just clips the rows off"
        assert controls.widget().minimumSizeHint().height() <= 80, \
            f"the layer controls still demand {controls.widget().minimumSizeHint().height()} px"
        assert controls.minimumHeight() <= 48, controls.minimumHeight()
    finally:
        viewer.close()
    print("   OK")



def _grab_at(pm, viewer, tools, zyx):
    """Press the grab button, then click the image -- the real two-step path.

    The button only ARMS the grab; the click that decides what to take lands on
    the canvas afterwards. Driving it any other way would test a code path the
    hand never uses.
    """
    from types import SimpleNamespace
    _button(tools, "Grab this plane").click()
    scale = viewer.layers["sample"].scale
    armed = viewer.mouse_drag_callbacks[-1]
    armed(viewer, SimpleNamespace(position=tuple(c * s for c, s in zip(zyx, scale))))


def _viewer_plan(viewer, pm):
    """The reposition plan the panel currently holds, via the fragments
    layer's metadata."""
    return viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER].metadata["reposition_state"].plan()


def _pin_pose(tools):
    """Record the current pose on the current plane.

    There is no Set-keyframe button any more: the pose controls record as they
    are used. Pressing Enter in a box is the gesture that records a plane whose
    numbers did NOT change -- i.e. how an identity keyframe is pinned -- and it
    is also the deterministic one to drive from a test, since setValue with an
    unchanged value emits nothing at all.
    """
    from mask import paint_mask as pm
    tools.findChild(pm.QDoubleSpinBox, "reposition_tx").editingFinished.emit()


def _reposition_section(pm, viewer):
    """The Reposition section's widget, and its four named pose controls."""
    tools = viewer.window._dock_widgets["Export & tools"].widget()
    headers = {b.text().strip("\u25be\u25b8 "): b
               for b in tools.findChildren(pm.QPushButton) if b.isCheckable()}
    assert "REPOSITION" in headers, f"no Reposition section; have {sorted(headers)}"
    headers["REPOSITION"].setChecked(True)          # a folded section hides its controls
    boxes = {key: tools.findChild(pm.QDoubleSpinBox, f"reposition_{key}")
             for key in ("tx", "ty", "rot", "dz", "feather")}
    boxes["fragment"] = tools.findChild(pm.QSpinBox, "reposition_fragment")
    missing = [k for k, v in boxes.items() if v is None]
    assert not missing, f"reposition controls not found: {missing}"
    return tools, boxes


def test_reposition_panel(tmp, inputs):
    print("8. paint_mask: the Reposition section in guide mode -- pose, keyframe, export, resume...")
    from mask import paint_mask as pm
    from shared import atlas_reference
    from registration_ants import reposition as rp

    out = tmp / "repo.nii.gz"
    viewer = _open_guide(pm, tmp, inputs, atlas_reference, out.name, voxel_size_um=RAW_UM)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]

        # Paint fragment 1 on two planes only, then let the panel fill the gap
        # -- the whole point of keyframed outlines is not tracing every plane.
        data = frag.data.copy()
        data[1, 12:22, 12:22] = 1
        data[5, 12:22, 12:22] = 1
        frag.data = data
        # NOT filled in the layer: the grabbed planes stay visible as the
        # keyframes they are, and the filling happens where the plan is used.
        assert not (frag.data[3] == 1).any(), \
            "the fragments layer densified itself; the keyframes would be unrecoverable"
        assert (rp.densify_plane(frag.data, 3) == 1).any(), "the fill is not reachable on demand"

        # THE POSE RECORDS ITSELF. Plane 1 is pinned unmoved by touching a
        # control and putting it back (nothing to change: it is already 0), and
        # plane 5 by simply moving the sliders -- no Set-keyframe button, which
        # was a step that could only be forgotten.
        assert not [b for b in tools.findChildren(pm.QPushButton)
                    if "Set keyframe" in b.text()], "the Set keyframe button is still there"
        def posed():
            return sorted(k["z"] for f in _viewer_plan(viewer, pm)["fragments"]
                          for k in f["keyframes"])

        viewer.dims.set_current_step(0, 1)
        boxes["tx"].setValue(0.0)
        boxes["rot"].setValue(0.0)
        assert posed() == [], "setValue with an unchanged value is not a pose being set"
        _pin_pose(tools)
        assert posed() == [1], "touching a control must pin this plane, identity included"

        viewer.dims.set_current_step(0, 5)
        boxes["tx"].setValue(50.0)
        boxes["rot"].setValue(6.0)
        assert posed() == [1, 5], "moving a slider must record the plane it was moved on"

        # ...and scrolling does NOT: the panel writes the interpolated pose into
        # the sliders on every plane change, and reading that back as an edit
        # would turn every plane looked at into a keyframe.
        viewer.dims.set_current_step(0, 3)
        viewer.dims.set_current_step(0, 5)
        assert posed() == [1, 5], "scrolling through the planes recorded one"

        plan = _viewer_plan(viewer, pm)
        assert len(plan["fragments"]) == 1, plan["fragments"]
        kfs = plan["fragments"][0]["keyframes"]
        assert [k["z"] for k in kfs] == [1, 5], kfs
        assert kfs[1]["tx_um"] == 50.0 and kfs[1]["theta_deg"] == 6.0, kfs[1]

        # Scrolling to an in-between plane must show what interpolation will
        # actually do there, not leave the last edited pose on screen.
        viewer.dims.set_current_step(0, 3)
        assert abs(boxes["tx"].value() - 25.0) < 0.05, boxes["tx"].value()

        _button(tools, "Boundary check").click()

        # A couple of painted planes as well, so this export writes a guide
        # volume too -- the next round below is opened ON it (existing_mask_
        # path), which is how a real second round starts.
        paint = viewer.layers["guide outline (paint here)"]
        paint.data[1, 30:60, 30:60] = 1
        paint.data[5, 30:60, 30:60] = 1
        paint.refresh()
        _button(tools, "Export Outline").click()
    finally:
        viewer.close()

    stem = pm._output_stem(str(out))
    plan_path = Path(f"{stem}.reposition.json")
    fragments_path = Path(f"{stem}_fragments.nii.gz")
    assert plan_path.exists() and fragments_path.exists(), "reposition export wrote nothing"
    written = rp.read_plan(plan_path)
    assert [k["z"] for k in written["fragments"][0]["keyframes"]] == [1, 5], written
    assert written["labels_path"] == str(fragments_path)

    # Reopening the same output path picks the work back up.
    viewer = _open_guide(pm, tmp, inputs, atlas_reference, out.name)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        resumed = _viewer_plan(viewer, pm)
        assert [k["z"] for k in resumed["fragments"][0]["keyframes"]] == [1, 5], resumed
        assert (viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER].data == 1).any(), \
            "the fragment outlines did not come back"
    finally:
        viewer.close()

    # NEXT ROUND, NEW OUTPUT NAME -- how rounds are actually done (the config
    # template says to keep each round's export as a snapshot). The paint layer
    # is resumed from existing_mask_path, and the fragments have to follow it:
    # keyed on output_path alone they were left behind at the old stem, so a
    # second round opened with the pieces gone and a plan that moved nothing.
    round2 = tmp / "repo_round2.nii.gz"
    viewer = _open_guide(pm, tmp, inputs, atlas_reference, round2.name,
                         existing_mask_path=str(out))
    try:
        _reposition_section(pm, viewer)
        resumed = _viewer_plan(viewer, pm)
        assert [k["z"] for k in resumed["fragments"][0]["keyframes"]] == [1, 5], resumed
        assert (viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER].data == 1).any(), \
            "the fragment outlines did not follow the guide into the next round"
    finally:
        viewer.close()

    # GRABBED BUT NOT YET POSED. Separating the pieces is the slow half of the
    # work; it used to export nothing at all until the first keyframe existed,
    # so quitting after an afternoon of grabbing lost every one of them.
    grabbed = tmp / "grabbed.nii.gz"
    viewer = _open_guide(pm, tmp, inputs, atlas_reference, grabbed.name, voxel_size_um=RAW_UM)
    try:
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        data = frag.data.copy()
        data[2, 12:22, 12:22] = 3
        data[2, 30:40, 30:40] = pm._REPOSITION_CUT_LABEL
        frag.data = data
        _button(_reposition_section(pm, viewer)[0], "Export Outline").click()
    finally:
        viewer.close()
    stem = pm._output_stem(str(grabbed))
    assert Path(f"{stem}.reposition.json").exists(), \
        "grabbed fragments with no keyframe yet exported nothing"
    saved = rp.read_plan(Path(f"{stem}.reposition.json"))
    assert [f["label"] for f in saved["fragments"]] == [3], saved["fragments"]
    assert saved["fragments"][0]["keyframes"] == [], "a grab is not a move"

    viewer = _open_guide(pm, tmp, inputs, atlas_reference, grabbed.name, voxel_size_um=RAW_UM)
    try:
        back = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER].data
        assert (back == 3).any(), "the grabbed-but-unposed fragment did not come back"
        assert not (back == pm._REPOSITION_CUT_LABEL).any(), \
            "cuts steer a grab and must not be shipped or restored"
    finally:
        viewer.close()

    # A sample that never cracked must not acquire an empty plan file next to
    # every guide it exports.
    clean = tmp / "clean.nii.gz"
    viewer = _open_guide(pm, tmp, inputs, atlas_reference, clean.name)
    try:
        tools, _ = _reposition_section(pm, viewer)
        _button(tools, "Export Outline").click()
    finally:
        viewer.close()
    assert not Path(f"{pm._output_stem(str(clean))}.reposition.json").exists(), \
        "an untouched Reposition section still wrote a plan"
    print("   OK")



def test_reposition_grab_from_click(tmp, inputs):
    print("9. paint_mask: grabbing a piece from a click, cleanly across the crack...")
    import numpy as np
    import tifffile
    from mask import paint_mask as pm
    from shared import atlas_reference

    # A slab with a flap along its top edge, separated by a two-voxel crack on
    # planes 0..5 and welded on from plane 6 -- a hinge, the geometry the whole
    # per-plane model exists for.
    stack = np.full((8, 200, 220), 50, dtype=np.uint16)
    stack[:, 80:180, 20:200] = 3000                 # the brain
    stack[:, 20:70, 60:160] = 3000                  # the flap
    stack[6:, 70:80, 60:160] = 3000                 # ...welded on from z=6
    raw = tmp / "flap_stack.tif"
    tifffile.imwrite(str(raw), stack)

    viewer = _open_guide(pm, tmp, inputs, atlas_reference, "grab.nii.gz",
                         image_path=str(raw), voxel_size_um=RAW_UM)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        assert not frag.data.any(), "nothing should be outlined before the grab"

        scale = viewer.layers["sample"].scale
        _grab_at(pm, viewer, tools, (3, 45, 110))

        got = frag.data == 1
        planes = sorted(int(z) for z in np.unique(np.nonzero(got)[0]))
        assert planes == [3], f"a grab takes exactly the plane clicked, got {planes}"
        assert got[3, 20:70, 60:160].all(), "the flap itself was not taken"
        assert not got[3, 80:180, 20:200].any(), "the grab leaked across the crack into the brain"

        # Clicking off tissue is a mistake worth naming, and must not wipe the
        # outline already grabbed.
        _grab_at(pm, viewer, tools, (3, 2, 2))
        assert (frag.data == 1).any(), "a bad click destroyed the previous grab"
    finally:
        viewer.close()
    print("   OK")



def test_reposition_three_pieces_each_move_their_own_way(tmp, inputs):
    print("11. paint_mask: cortex split in three -- three fragments closing toward the middle...")
    import numpy as np
    import tifffile
    from mask import paint_mask as pm
    from shared import atlas_reference

    # One band of "cortex" cut into three by two gaps. Each piece is a third of
    # the tissue on its plane -- fine, since a grab takes the component clicked
    # and asks no question about how big a piece is allowed to be.
    stack = np.full((8, 200, 220), 50, dtype=np.uint16)
    for x0, x1 in ((10, 70), (76, 136), (142, 202)):
        stack[:, 60:140, x0:x1] = 3000
    raw = tmp / "three_pieces.tif"
    tifffile.imwrite(str(raw), stack)

    viewer = _open_guide(pm, tmp, inputs, atlas_reference, "three.nii.gz",
                         image_path=str(raw), voxel_size_um=RAW_UM)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        scale = viewer.layers["sample"].scale

        # Left and right pieces move inward; the middle one is the anchor and
        # is never grabbed -- tissue that split did not shrink, so something
        # has to hold still or closing the gaps just makes the cortex smaller.
        for label, x in ((1, 40), (2, 172)):
            boxes["fragment"].setValue(label)
            _grab_at(pm, viewer, tools, (3, 100, x))

        got = frag.data
        assert (got == 1)[3, 100, 40] and (got == 2)[3, 100, 172], "a piece was not grabbed"
        assert not (got == 1)[3, 100, 100], "the grab crossed the gap into the middle piece"
        assert not (got == 2)[3, 100, 100], "the grab crossed the gap into the middle piece"
        assert not got[3, 100, 100], "the anchor piece must stay unclaimed"

        # Each carries its own transform, in its own direction.
        viewer.dims.set_current_step(0, 3)
        for label, tx in ((1, 6.0), (2, -6.0)):
            boxes["fragment"].setValue(label)
            boxes["tx"].setValue(tx)
            _pin_pose(tools)
        plan = _viewer_plan(viewer, pm)
        moves = {f["label"]: f["keyframes"][0]["tx_um"] for f in plan["fragments"]}
        assert moves == {1: 6.0, 2: -6.0}, moves
    finally:
        viewer.close()
    print("   OK")



def test_reposition_refuses_a_plan_with_no_voxel_size(tmp, inputs):
    print("12. paint_mask: no voxel_size_um -> the panel opens but will not export a plan...")
    import numpy as np
    from mask import paint_mask as pm
    from pathlib import Path
    from shared import atlas_reference

    # _open_guide already passes voxel_size_um=None, which is legal for painting
    # a guide (it only sets the display aspect) and NOT legal for a plan: the
    # offsets would be voxel counts wearing a micron label, self-consistent on
    # the image and the wrong scale on the cells.
    out = tmp / "novoxel.nii.gz"
    viewer = _open_guide(pm, tmp, inputs, atlas_reference, out.name)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        assert any("VOXELS, not microns" in w.text()
                   for w in tools.findChildren(pm.QLabel)), "no warning about the missing scale"

        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        data = frag.data.copy()
        data[2, 5:25, 5:25] = 1
        frag.data = data
        viewer.dims.set_current_step(0, 2)
        boxes["tx"].setValue(5.0)
        _pin_pose(tools)

        # Exporting reports the refusal and writes the guide anyway -- the two
        # are independent, and an exception out of a Qt handler would abort the
        # process instead of saying anything.
        assert pm._export_reposition(frag.metadata["reposition_state"], str(out)) == []
        _button(tools, "Export Outline").click()
    finally:
        viewer.close()
    assert not Path(f"{pm._output_stem(str(out))}.reposition.json").exists()
    print("   OK")



def test_reposition_single_plane_grab_keeps_pieces_apart(tmp, inputs):
    print("14. paint_mask: per-plane grab for pieces that overlap in xy at different z...")
    import numpy as np
    import tifffile
    from mask import paint_mask as pm
    from shared import atlas_reference

    # Two pieces at the SAME xy, far apart in z. Nothing infers an extent here:
    # each piece's planes are the ones clicked, so the two cannot run together.
    stack = np.full((8, 200, 220), 50, dtype=np.uint16)
    stack[:, 90:180, 20:200] = 3000            # the brain, on every plane
    stack[1:3, 20:70, 60:160] = 3000           # piece A, low z
    stack[5:7, 20:70, 60:160] = 3000           # piece B, same xy, high z
    raw = tmp / "two_pieces.tif"
    tifffile.imwrite(str(raw), stack)

    viewer = _open_guide(pm, tmp, inputs, atlas_reference, "twopieces.nii.gz",
                         image_path=str(raw), voxel_size_um=RAW_UM)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        scale = viewer.layers["sample"].scale

        def grab(label, z):
            boxes["fragment"].setValue(label)
            viewer.dims.set_current_step(0, z)
            _grab_at(pm, viewer, tools, (z, 45, 110))

        # Fragment 1 is piece A: grab its first and last plane. The second grab
        # must NOT wipe the first -- per-plane grabs accumulate.
        grab(1, 1)
        grab(1, 2)
        planes1 = sorted(int(z) for z in np.unique(np.nonzero(frag.data == 1)[0]))
        assert planes1 == [1, 2], f"per-plane grabs did not accumulate: {planes1}"

        # Fragment 2 is piece B, at the same xy. Different number, no collision.
        grab(2, 5)
        grab(2, 6)
        planes2 = sorted(int(z) for z in np.unique(np.nonzero(frag.data == 2)[0]))
        assert planes2 == [5, 6], planes2
        assert not (frag.data == 1)[5].any(), "piece B was claimed by fragment 1"
        assert not (frag.data == 2)[1].any(), "piece A was claimed by fragment 2"

        # A third fragment seeded on piece A's own plane: same xy as the other
        # two, and still nobody else's. A grab's extent is exactly the plane
        # clicked -- nothing here infers how far a piece goes.
        boxes["fragment"].setValue(3)
        viewer.dims.set_current_step(0, 1)
        _grab_at(pm, viewer, tools, (1, 45, 110))
        assert sorted(int(z) for z in np.unique(np.nonzero(frag.data == 3)[0])) == [1]
    finally:
        viewer.close()
    print("   OK")



def test_export_is_what_the_pipeline_reads(tmp, inputs):
    print("23. paint_mask -> Registration_ants: the exported plan loads and applies...")
    import numpy as np
    from mask import paint_mask as pm
    from shared import atlas_reference
    from registration_ants import pipeline, reposition as rp

    out = tmp / "e2e.nii.gz"
    viewer = _open_guide(pm, tmp, inputs, atlas_reference, out.name, voxel_size_um=RAW_UM)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        ghost = viewer.layers[pm._REPOSITION_GHOST_LAYER]
        data = frag.data.copy()
        data[2, 20:60, 20:80] = 1
        data[5, 20:60, 20:80] = 1
        data[3, 100:130, 120:170] = 3      # grabbed, never posed: legal, and must not move
        frag.data = data

        shift_voxels = 25.0
        viewer.dims.set_current_step(0, 2)
        _button(tools, "Copy this outline").click()
        dragged = np.asarray(ghost.data[-1], dtype=float)
        dragged[:, 2] += shift_voxels
        ghost.data = list(ghost.data[:-1]) + [dragged]
        viewer.dims.set_current_step(0, 5)
        _button(tools, "Copy this outline").click()
        _pin_pose(tools)                    # plane 5 pinned unmoved, so the move ramps out

        paint = viewer.layers["guide outline (paint here)"]
        paint.data[2, 40:120, 40:120] = 1
        paint.data[6, 60:140, 60:140] = 1
        paint.refresh()
        _button(tools, "Export Outline").click()
    finally:
        viewer.close()

    plan_path = f"{pm._output_stem(str(out))}.reposition.json"
    written = rp.read_plan(plan_path)
    assert not any(set(k) - set(rp.KEYFRAME_FIELDS)
                   for f in written["fragments"] for k in f["keyframes"]), \
        "a keyframe carries keys the plan format does not define"

    # The pipeline's OWN loader, not a copy of its checks: it re-reads the
    # fragments file the plan names, densifies it, and refuses a grid or a
    # voxel size that does not match the sample it is being applied to.
    plan, fragments = pipeline._load_reposition(
        {"reposition_plan": plan_path, "voxel_size_um": RAW_UM})
    assert sorted(int(v) for v in np.unique(fragments) if v) == [1, 3], np.unique(fragments)
    labels = {int(f["label"]): len(f["keyframes"]) for f in plan["fragments"]}
    assert labels == {1: 2, 3: 0}, labels

    # ...and the three things it applies the plan to, which have to agree.
    import ants
    raw = np.zeros(tuple(plan["image_shape_zyx"]), dtype=np.float32)
    raw[fragments == 1] = 1000.0
    raw[fragments == 3] = 500.0
    img = ants.from_numpy(np.transpose(raw, (2, 1, 0)))
    moved = pipeline._reposition_volume(img, plan, fragments, "image", "the raw stack")
    assert moved.shape == img.shape, moved.shape
    out_zyx = np.transpose(moved.numpy(), (2, 1, 0))
    assert (out_zyx != raw).any(), "the plan moved nothing at all"
    # Fragment 1 was posed on 2 and 5, so it also moves on the planes between:
    # _load_reposition densifies the sparse outline before applying it.
    assert (out_zyx[3][fragments[3] == 1] != 1000.0).any(), \
        "the planes between two keyframes were not filled in"
    # Fragment 3 has no keyframes at all, which means "does not move": its
    # voxels must come back bit-identical, not blurred by an identity warp.
    assert (out_zyx[fragments == 3] == 500.0).all(), \
        "the fragment that was only grabbed, never posed, was moved anyway"

    # A cell sitting on the fragment moves by the drag, in microns, across the
    # 4x finer grid cells are detected on. This is the one that silently
    # corrupts counts if the two conventions ever drift apart.
    cells_um = (0.65, 0.65, 8.0)
    cx, cy, cz = np.array([150.0, 20.0]), np.array([150.0, 20.0]), np.array([8.0, 8.0])
    new_cx, _, _, which = rp.apply_to_cells(cx, cy, cz, fragments, plan, cells_um)
    assert list(which) == [1, 0], f"which cell moved: {list(which)}"
    assert abs((new_cx[0] - cx[0]) * cells_um[0] - shift_voxels * RAW_UM[0]) < 0.5, \
        f"the cell moved {(new_cx[0] - cx[0]) * cells_um[0]:.1f} um, the outline "\
        f"{shift_voxels * RAW_UM[0]:.1f} um"
    print("   OK")


def test_old_plans_drop_their_line_pairs(tmp, inputs):
    print("22. paint_mask: a plan written when lines existed loads and re-exports without them...")
    import numpy as np
    import SimpleITK as sitk
    from mask import paint_mask as pm
    from shared import atlas_reference
    from registration_ants import reposition as rp

    out = tmp / "oldplan.nii.gz"
    stem = pm._output_stem(str(out))
    fragments = np.zeros(RAW_SHAPE, dtype=np.uint8)
    fragments[2, 10:40, 10:60] = 1
    fragments[5, 10:40, 10:60] = 1
    sitk.WriteImage(sitk.GetImageFromArray(fragments), f"{stem}_fragments.nii.gz")

    # The shape the two-line fit used to leave behind: provenance hung off each
    # keyframe, recording the pair it was fitted from.
    keyframes = []
    for z, tx in ((2, 0.0), (5, 40.0)):
        keyframe = rp.make_keyframe(z, tx_um=tx, center_um=(100.0, 100.0))
        keyframe["segments"] = {"source": [[10.0, 10.0], [90.0, 10.0]],
                                "target": [[50.0, 10.0], [130.0, 10.0]],
                                "source_z": z, "target_z": z}
        keyframes.append(keyframe)
    plan = rp.make_plan(RAW_SHAPE, RAW_UM, [rp.make_fragment(1, keyframes, "old flap")],
                        labels_path=f"{stem}_fragments.nii.gz")
    rp.write_plan(f"{stem}.reposition.json", plan)

    viewer = _open_guide(pm, tmp, inputs, atlas_reference, out.name, voxel_size_um=RAW_UM)
    try:
        assert not [l for l in viewer.layers if "segment" in l.name], \
            f"a segments layer came back: {[l.name for l in viewer.layers]}"
        resumed = _viewer_plan(viewer, pm)["fragments"][0]
        assert [k["z"] for k in resumed["keyframes"]] == [2, 5], resumed
        assert resumed["name"] == "old flap", "the fragment's name did not survive the resume"
        assert not any("segments" in k for k in resumed["keyframes"]), \
            "the line pair was carried back into the plan this session holds"
        _button(_widget(viewer, "Export & tools"), "Export Outline").click()
    finally:
        viewer.close()

    written = rp.read_plan(f"{stem}.reposition.json")
    assert [k["z"] for k in written["fragments"][0]["keyframes"]] == [2, 5], written
    assert not any("segments" in k for k in written["fragments"][0]["keyframes"]), \
        "the re-exported plan still carries the line pairs"
    print("   OK")


def test_reposition_resume_redraws_the_ghosts(tmp, inputs):
    print("25. paint_mask: a resumed plan comes back as draggable ghosts, not just numbers...")
    import numpy as np
    import SimpleITK as sitk
    from mask import paint_mask as pm
    from shared import atlas_reference
    from registration_ants import reposition as rp

    out = tmp / "reghost.nii.gz"
    stem = pm._output_stem(str(out))
    fragments = np.zeros(RAW_SHAPE, dtype=np.uint8)
    fragments[2, 10:40, 10:60] = 1
    fragments[5, 10:40, 10:60] = 1
    fragments[2, 60:90, 120:170] = 2         # a second piece sharing a plane with the first
    sitk.WriteImage(sitk.GetImageFromArray(fragments), f"{stem}_fragments.nii.gz")

    posed = {(1, 2): rp.make_keyframe(2, tx_um=120.0, ty_um=-30.0, theta_deg=9.0,
                                      center_um=(80.0, 80.0)),
             (1, 5): rp.make_keyframe(5, tx_um=40.0, center_um=(80.0, 80.0)),
             (2, 2): rp.make_keyframe(2, ty_um=55.0, center_um=(300.0, 200.0)),
             # A keyframe whose fragment was never grabbed on that plane: it
             # has no silhouette to hand back, and must not take the resume
             # down with it.
             (3, 7): rp.make_keyframe(7, tx_um=10.0, center_um=(50.0, 50.0))}
    rp.write_plan(f"{stem}.reposition.json", rp.make_plan(
        RAW_SHAPE, RAW_UM,
        [rp.make_fragment(1, [posed[(1, 2)], posed[(1, 5)]], "flap"),
         rp.make_fragment(2, [posed[(2, 2)]]),
         rp.make_fragment(3, [posed[(3, 7)]])],
        labels_path=f"{stem}_fragments.nii.gz"))

    def outline_um(frag_layer, label, z):
        poly = rp.outline_polygon(frag_layer.data, label, z)
        return np.column_stack([poly[:, 1] * RAW_UM[0], poly[:, 0] * RAW_UM[1]])

    viewer = _open_guide(pm, tmp, inputs, atlas_reference, out.name, voxel_size_um=RAW_UM)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        ghost = viewer.layers[pm._REPOSITION_GHOST_LAYER]
        assert ghost.visible, "the restored ghosts were left on a hidden layer"
        at = {(int(f), int(z)): i for i, (f, z)
              in enumerate(zip(ghost.features["fragment"], ghost.features["plane"]))}
        assert sorted(at) == [(1, 2), (1, 5), (2, 2)], \
            f"one ghost per resumed keyframe that has a fragment under it, got {sorted(at)}"

        # Each one is its keyframe, drawn: the outline this session traces off
        # the resumed voxels, carried through the pose that was recorded for it.
        for (label, z), i in at.items():
            drawn = np.asarray(ghost.data[i], dtype=float)
            assert set(drawn[:, 0].astype(int)) == {z}, \
                f"fragment {label}'s ghost was drawn on plane(s) {set(drawn[:, 0])}, not {z}"
            landed = np.column_stack([drawn[:, 2] * RAW_UM[0], drawn[:, 1] * RAW_UM[1]])
            want = rp.transform_points_um(outline_um(frag, label, z), posed[(label, z)])
            assert np.abs(landed - want).max() < 0.5, \
                f"fragment {label}'s ghost on plane {z} is not where its keyframe put it"

        # Drawing them must not RE-record them: adding a shape is a data event,
        # and a refit would rewrite every resumed pose (about a different
        # pivot, off a re-traced outline) before the sample was even looked at.
        resumed = {(f["label"], k["z"]): k
                   for f in _viewer_plan(viewer, pm)["fragments"] for k in f["keyframes"]}
        assert resumed == posed, "restoring the ghosts changed the plan it restored them from"

        # And the point of all this: a resumed pose can be corrected by DRAGGING
        # it further, and what comes back is the whole pose -- the ghost is
        # measured against the outline it is a copy of, not against where the
        # last session left it, so the correction does not compound.
        viewer.dims.set_current_step(0, 2)
        nudge_voxels = 20.0
        data = list(ghost.data)
        nudged = np.asarray(data[at[(1, 2)]], dtype=float).copy()
        nudged[:, 2] += nudge_voxels
        data[at[(1, 2)]] = nudged
        ghost.data = data
        assert boxes["fragment"].value() == 1, "dragging fragment 1's ghost did not select it"
        keyframe = _viewer_plan(viewer, pm)["fragments"][0]["keyframes"][0]
        source = outline_um(frag, 1, 2)
        want = rp.transform_points_um(source, posed[(1, 2)]) + [nudge_voxels * RAW_UM[0], 0.0]
        assert np.abs(rp.transform_points_um(source, keyframe) - want).max() < 0.5, \
            "the nudged ghost was read as a correction to the resumed pose, not as the pose"
    finally:
        viewer.close()
    print("   OK")


def test_reposition_drag_the_outline(tmp, inputs):
    print("21. paint_mask: copy the fragment outline, drag it, read the pose back...")
    import numpy as np
    from mask import paint_mask as pm
    from shared import atlas_reference

    viewer = _open_guide(pm, tmp, inputs, atlas_reference, "ghost.nii.gz", voxel_size_um=RAW_UM)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        ghost = viewer.layers[pm._REPOSITION_GHOST_LAYER]
        boxes["fragment"].setValue(2)

        # Nothing grabbed on this plane: it says so rather than copying air.
        viewer.dims.set_current_step(0, 2)
        _button(tools, "Copy this outline").click()
        assert len(ghost.data) == 0, "a ghost was made from an empty plane"

        data = frag.data.copy()
        data[2, 10:40, 10:60] = 2
        data[2, 10:20, 60:75] = 2          # asymmetric, so a rotation is identifiable
        frag.data = data

        _button(tools, "Copy this outline").click()
        assert len(ghost.data) == 1 and ghost.visible, "the outline was not copied"
        assert ghost.mode == "select" and ghost.selected_data == {0}, \
            "the ghost should come back selected, ready to drag"
        assert int(ghost.features["fragment"].iloc[0]) == 2, ghost.features
        before = np.asarray(ghost.data[0], dtype=float)
        assert len(before) >= 3, f"a polygon needs 3+ vertices, got {len(before)}"

        # Move it exactly as a drag+rotate would, and read the pose back. The
        # numbers have to come out as the ones that were applied -- this is the
        # whole contract of the outline path.
        tx_um, ty_um, deg = 130.0, -52.0, 11.0
        rot = np.array([[np.cos(np.radians(deg)), -np.sin(np.radians(deg))],
                        [np.sin(np.radians(deg)), np.cos(np.radians(deg))]])
        xy = np.column_stack([before[:, 2] * RAW_UM[0], before[:, 1] * RAW_UM[1]])
        pivot = xy.mean(axis=0)
        moved = (xy - pivot) @ rot.T + pivot + [tx_um, ty_um]
        ghost.data = [np.column_stack([before[:, 0],
                                       moved[:, 1] / RAW_UM[1], moved[:, 0] / RAW_UM[0]])]

        # No button: moving the ghost is what sets the pose.
        assert not [b for b in tools.findChildren(pm.QPushButton)
                    if "Fit from the dragged" in b.text()], "the Fit button is still there"
        assert abs(boxes["rot"].value() - deg) < 0.2, boxes["rot"].value()
        # tx/ty are written down about the fitted centre, so check the MOTION
        # rather than the two numbers it is expressed as: the drag has already
        # recorded the keyframe, so ask the plan itself where the outline lands.
        from registration_ants import reposition as rp
        keyframe = _viewer_plan(viewer, pm)["fragments"][0]["keyframes"][0]
        assert np.abs(rp.transform_points_um(xy, keyframe) - moved).max() < 0.5, \
            "the fitted transform does not carry the outline where it was dragged"

        # A resize is not a rigid move: reported, and NOT folded into the pose.
        stretched = (moved - moved.mean(axis=0)) * 1.2 + moved.mean(axis=0)
        ghost.data = [np.column_stack([before[:, 0],
                                       stretched[:, 1] / RAW_UM[1], stretched[:, 0] / RAW_UM[0]])]
        said = [w.text() for w in tools.findChildren(pm.QLabel) if "resized" in w.text()]
        assert said, "a 20% resize of the ghost went unreported"
        assert "+20" in said[0], said[0]

        # Copying again on the SAME plane replaces that plane's ghost...
        _button(tools, "Copy this outline").click()
        assert len(ghost.data) == 1, f"{len(ghost.data)} ghosts for one fragment on one plane"

        # ...but another plane gets its own, and the first one stays put. It has
        # to: every posed plane's ghost sits off its copy for good, so a ghost
        # from elsewhere would answer "which one was just dragged" with a plane
        # nobody is looking at -- and its pose would be recorded here.
        posed_on_2 = _viewer_plan(viewer, pm)["fragments"][0]["keyframes"][0]
        data = frag.data.copy()
        data[4, 10:40, 10:60] = 2
        frag.data = data
        viewer.dims.set_current_step(0, 4)
        _button(tools, "Copy this outline").click()
        assert len(ghost.data) == 2, "plane 4's copy replaced plane 2's instead of joining it"
        fresh = np.asarray(ghost.data[-1], dtype=float)
        assert int(fresh[0, 0]) == 4, "the new ghost was not put on the plane it was copied on"
        keyframes = _viewer_plan(viewer, pm)["fragments"][0]["keyframes"]
        assert [k["z"] for k in keyframes] == [2], \
            "copying on a new plane recorded a pose there before anything was dragged"
        assert keyframes[0] == posed_on_2, "plane 2's pose changed while plane 4 was opened"
        viewer.dims.set_current_step(0, 2)

        # TWO PIECES ON ONE PLANE, one ghost each. Copying fragment 3's outline
        # leaves fragment 2's alone, and dragging either one is what picks it --
        # the spin box follows, rather than the pose being read off whichever
        # number was left showing.
        data = frag.data.copy()
        data[2, 60:80, 90:140] = 3
        frag.data = data
        boxes["fragment"].setValue(3)
        _button(tools, "Copy this outline").click()
        here = [int(f) for f, z in zip(ghost.features["fragment"], ghost.features["plane"])
                if int(z) == 2]
        assert sorted(here) == [2, 3], f"one ghost each on this plane, got {here}"
        three = np.asarray(ghost.data[-1], dtype=float)
        assert three[:, 1].min() >= 59 and three[:, 2].min() >= 89, \
            "fragment 3's outline picked up fragment 2's voxels"

        boxes["fragment"].setValue(2)          # left pointing at the wrong piece on purpose
        shifted = three.copy()
        shifted[:, 2] += 20.0
        ghost.data = list(ghost.data[:-1]) + [shifted]
        assert boxes["fragment"].value() == 3, \
            "dragging fragment 3's ghost must select fragment 3, not fit fragment 2"
        posed3 = [f for f in _viewer_plan(viewer, pm)["fragments"] if f["label"] == 3]
        assert posed3 and posed3[0]["keyframes"], "dragging the second ghost recorded nothing"
        assert abs(posed3[0]["keyframes"][0]["tx_um"] - 20.0 * RAW_UM[0]) < 0.5, \
            posed3[0]["keyframes"][0]

        # AND AGAIN WITH BOTH PIECES ALREADY POSED, which is the case that was
        # silently broken. Once a ghost has been dragged it sits off its copy
        # for good, so "which one moved" cannot mean "which one is off its
        # copy": on a plane with two posed pieces that question answered with
        # whichever was posed FIRST, every time. Dragging the other piece
        # re-fitted the first one -- from its own unmoved ghost, so the same
        # numbers went back in and nothing looked wrong -- while the piece
        # under the mouse got no keyframe on that plane at all, in that session
        # or any later one (a resume redraws posed ghosts, trap included).
        def ghost_at(label, z):
            return [i for i, (f, zz) in enumerate(zip(ghost.features["fragment"],
                                                      ghost.features["plane"]))
                    if (int(f), int(zz)) == (label, z)][0]

        here2 = ghost_at(2, 2)
        shifted2 = np.asarray(ghost.data[here2], dtype=float).copy()
        shifted2[:, 1] += 12.0                 # in y, so it cannot be mistaken for 3's move
        data = list(ghost.data)
        data[here2] = shifted2
        ghost.data = data                      # fragment 2 is now posed AND off its copy
        assert boxes["fragment"].value() == 2, "dragging fragment 2's ghost did not select it"
        posed2 = [f for f in _viewer_plan(viewer, pm)["fragments"]
                  if f["label"] == 2][0]["keyframes"][0]

        boxes["fragment"].setValue(2)          # left pointing at the wrong piece on purpose
        again3 = np.asarray(ghost.data[ghost_at(3, 2)], dtype=float).copy()
        again3[:, 2] += 7.0
        data = list(ghost.data)
        data[ghost_at(3, 2)] = again3
        ghost.data = data
        assert boxes["fragment"].value() == 3, \
            "with both pieces posed, fragment 3's drag was read as fragment 2's"
        plan_now = {f["label"]: f["keyframes"] for f in _viewer_plan(viewer, pm)["fragments"]}
        assert abs(plan_now[3][0]["tx_um"] - 27.0 * RAW_UM[0]) < 0.5, \
            f"fragment 3's second drag was not recorded: {plan_now[3][0]}"
        assert plan_now[2][0] == posed2, \
            "dragging fragment 3 rewrote fragment 2's keyframe"
        boxes["fragment"].setValue(2)

        # MOVING THE PIVOT MUST NOT MOVE THE TISSUE. Pinning the hinge on a
        # piece already posed used to swing it by (R - I)(c_new - c_old), which
        # is the whole width of the sample for a far-away pivot.
        ghost.data = [np.column_stack([before[:, 0],
                                       moved[:, 1] / RAW_UM[1], moved[:, 0] / RAW_UM[0]])]
        landed = rp.transform_points_um(
            xy, _viewer_plan(viewer, pm)["fragments"][0]["keyframes"][0])
        viewer.cursor.position = tuple(np.array([2.0, 400.0, 900.0]) * np.array(RAW_UM[::-1]))
        _button(tools, "Rotation centre <- cursor").click()
        keyframe = _viewer_plan(viewer, pm)["fragments"][0]["keyframes"][0]
        assert abs(keyframe["center_um"][0] - 900.0 * RAW_UM[0]) < 1.0, keyframe["center_um"]
        assert np.abs(rp.transform_points_um(xy, keyframe) - landed).max() < 0.5, \
            "re-pivoting moved the tissue instead of only renaming the numbers"
    finally:
        viewer.close()
    print("   OK")


def test_reposition_export_stays_sparse(tmp, inputs):
    print("16. paint_mask: the exported outline keeps the grabbed planes, and reopens as them...")
    import numpy as np
    import SimpleITK as sitk
    from pathlib import Path
    from mask import paint_mask as pm
    from shared import atlas_reference
    from registration_ants import reposition as rp

    out = tmp / "sparse.nii.gz"
    viewer = _open_guide(pm, tmp, inputs, atlas_reference, out.name, voxel_size_um=RAW_UM)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        data = frag.data.copy()
        data[1, 5:25, 5:25] = 1
        data[5, 5:25, 5:25] = 1
        frag.data = data
        for z in (1, 5):
            viewer.dims.set_current_step(0, z)
            boxes["tx"].setValue(0.0 if z == 1 else 26.0)
            _pin_pose(tools)
        _button(tools, "Export Outline").click()
    finally:
        viewer.close()

    stem = pm._output_stem(str(out))
    written = sitk.GetArrayFromImage(sitk.ReadImage(f"{stem}_fragments.nii.gz"))
    planes = sorted(int(z) for z in np.unique(np.nonzero(written == 1)[0]))
    assert planes == [1, 5], f"the export was densified; keyframes are gone: {planes}"
    # ...and filling it on use covers the span, which is what the pipeline does.
    assert sorted(int(z) for z in np.unique(np.nonzero(
        rp.densify_fragments(written) == 1)[0])) == [1, 2, 3, 4, 5]

    # Reopening gives the grabbed planes back, not a solid block.
    viewer = _open_guide(pm, tmp, inputs, atlas_reference, out.name, voxel_size_um=RAW_UM)
    try:
        _reposition_section(pm, viewer)
        back = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER].data
        assert sorted(int(z) for z in np.unique(np.nonzero(back == 1)[0])) == [1, 5], \
            "a reopened session cannot tell a grabbed plane from a filled one"
    finally:
        viewer.close()
    print("   OK")



def test_reposition_grab_is_armed_then_clicked(tmp, inputs):
    print("17. paint_mask: the grab button arms a click, and the result becomes visible...")
    import numpy as np
    import tifffile
    from types import SimpleNamespace
    from mask import paint_mask as pm
    from shared import atlas_reference

    stack = np.full((8, 200, 220), 50, dtype=np.uint16)
    stack[:, 90:180, 20:200] = 3000
    stack[2:6, 20:70, 60:160] = 3000
    raw = tmp / "armed.tif"
    tifffile.imwrite(str(raw), stack)

    viewer = _open_guide(pm, tmp, inputs, atlas_reference, "armed.nii.gz",
                         image_path=str(raw), voxel_size_um=RAW_UM)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        assert not frag.visible, "the fragments layer should start hidden"

        before = len(viewer.mouse_drag_callbacks)
        _button(tools, "Grab this plane").click()
        # Pressing the button must NOT grab anything yet -- it arms a click.
        assert not frag.data.any(), "the button grabbed before anything was pointed at"
        assert len(viewer.mouse_drag_callbacks) == before + 1, "no click was armed"
        assert frag.visible and frag.mode == "pan_zoom", \
            "while armed the click must land as a click, not a brush stroke"

        viewer.dims.set_current_step(0, 3)
        scale = viewer.layers["sample"].scale
        armed = viewer.mouse_drag_callbacks[-1]
        armed(viewer, SimpleNamespace(position=tuple(c * s for c, s in zip((3, 45, 110), scale))))

        assert (frag.data == 1)[3, 45, 110], "the click did not grab"
        assert frag.visible, "a grab whose result cannot be seen reads as a dead button"
        assert len(viewer.mouse_drag_callbacks) == before, "the armed click was not one-shot"

        # A click on background says so, and leaves the previous grab alone.
        _button(tools, "Grab this plane").click()
        viewer.mouse_drag_callbacks[-1](
            viewer, SimpleNamespace(position=tuple(c * s for c, s in zip((3, 5, 5), scale))))
        assert (frag.data == 1).any(), "a bad click destroyed the previous grab"
        assert any("not on tissue" in w.text() for w in tools.findChildren(pm.QLabel)), \
            "a click on background said nothing"
    finally:
        viewer.close()
    print("   OK")



def test_reposition_grab_prefers_the_painted_mask(tmp, inputs):
    print("18. paint_mask: a grab takes the painted outline, not a threshold of the image...")
    import numpy as np
    import tifffile
    from mask import paint_mask as pm
    from shared import atlas_reference

    # The image and the painted outline DISAGREE on purpose: the bright region
    # is wider than what was traced. A grab that reads the image comes back
    # with the wide shape, one that reads the paint comes back with the traced
    # one, and only the second is what someone who painted it expects.
    stack = np.full((8, 200, 220), 50, dtype=np.uint16)
    stack[:, 90:180, 20:200] = 3000
    stack[2:6, 20:70, 40:180] = 3000              # bright: x 40..180
    raw = tmp / "disagree.tif"
    tifffile.imwrite(str(raw), stack)

    viewer = _open_guide(pm, tmp, inputs, atlas_reference, "painted.nii.gz",
                         image_path=str(raw), voxel_size_um=RAW_UM)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        paint = viewer.layers["guide outline (paint here)"]
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        painted = paint.data.copy()
        painted[3, 20:70, 60:160] = 2             # traced narrower: x 60..160
        paint.data = painted

        switch = [c for c in tools.findChildren(pm.QCheckBox)
                  if "painted mask" in c.text()][0]
        assert switch.isChecked(), "the painted outline should be the default source"

        viewer.dims.set_current_step(0, 3)
        _grab_at(pm, viewer, tools, (3, 45, 110))
        got = frag.data[3] == 1
        assert got[45, 70] and not got[45, 45], \
            "the grab took the image's shape, not the outline that was painted"
        assert int(got.sum()) == int((painted[3] == 2).sum()), "the traced shape was not taken"

        # Untick and it reads the image instead -- the fallback for a plane
        # that was never painted, or an outline drawn across the crack.
        switch.setChecked(False)
        boxes["fragment"].setValue(2)
        _grab_at(pm, viewer, tools, (3, 45, 110))
        wide = frag.data[3] == 2
        assert wide[45, 45], "unticking did not fall back to the image"

        # And on a plane with no paint it falls back on its own, and says so.
        switch.setChecked(True)
        boxes["fragment"].setValue(3)
        viewer.dims.set_current_step(0, 4)
        _grab_at(pm, viewer, tools, (4, 45, 110))
        assert (frag.data[4] == 3).any(), "an unpainted plane grabbed nothing"
        assert any("nothing painted on plane 4" in w.text()
                   for w in tools.findChildren(pm.QLabel)), "the fallback was silent"
    finally:
        viewer.close()
    print("   OK")



def test_reposition_names_follow_their_fragment(tmp, inputs):
    print("19. paint_mask: a fragment's name stays with it when the number changes...")
    import numpy as np
    from mask import paint_mask as pm
    from shared import atlas_reference

    viewer = _open_guide(pm, tmp, inputs, atlas_reference, "names.nii.gz", voxel_size_um=RAW_UM)
    try:
        tools, boxes = _reposition_section(pm, viewer)
        frag = viewer.layers[pm._REPOSITION_FRAGMENTS_LAYER]
        data = frag.data.copy()
        data[2, 5:25, 5:25] = 1
        data[2, 40:60, 5:25] = 2
        frag.data = data
        name_edit = tools.findChild(pm.QLineEdit, "reposition_name")
        assert name_edit is not None, "the fragment name field was not found"
        viewer.dims.set_current_step(0, 2)

        boxes["fragment"].setValue(1)
        name_edit.setText("flap A")
        _pin_pose(tools)

        # Switching must reload the box, or fragment 2 inherits "flap A" the
        # moment its keyframe is set -- two pieces with one name, in the plan
        # and in every QC line that quotes it.
        boxes["fragment"].setValue(2)
        assert name_edit.text() == "", f"the previous fragment's name stayed: {name_edit.text()!r}"
        name_edit.setText("flap B")
        _pin_pose(tools)

        boxes["fragment"].setValue(1)
        assert name_edit.text() == "flap A", name_edit.text()

        names = {f["label"]: f["name"] for f in _viewer_plan(viewer, pm)["fragments"]}
        assert names == {1: "flap A", 2: "flap B"}, names
    finally:
        viewer.close()
    print("   OK")


def test_detection_qc_location():
    """Exercise the location field and redraw with an empty other-cells layer."""
    sys.path.insert(0, str(ROOT / "tests"))
    from test_detection_qc_smoke import build_run, build_detection, det_cfg
    from qc.view_detection_qc import DetectionSession, Viewer
    from qtpy.QtWidgets import QApplication

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        run = build_run(root)
        build_detection(root, run)
        session = DetectionSession(det_cfg(root, n_sites=1), log=lambda *a: None)
        gui = Viewer(session)
        try:
            target = session.cells[~session.cells.cell_id.isin(session.sites.cell_id)].iloc[0]
            gui.location.setText(target.cell_id)
            gui.location.returnPressed.emit()
            QApplication.processEvents()
            assert gui.k == 1
            assert target.cell_id in gui.location_info.text()
            assert "source: tiles" in gui.sources.toPlainText()
            assert gui.box_layers
            gui.prev()
            assert gui.k == 0
            gui.next()
            assert gui.k == 1
        finally:
            gui.pool.shutdown(wait=True)
            gui.viewer.close()
    print("   OK detection QC location and empty point layer")


def main():
    print("=== tests/test_gui_smoke.py ===")
    if not _ensure_display():
        print("SKIPPED: no way to open a working GL context -- this test builds real Qt "
              "windows.\n"
              "         Linux: sudo apt install xvfb (preferred even over a forwarded\n"
              "         $DISPLAY, whose GL is usually too old for napari's shaders).\n"
              "         To force the current display anyway: GUI_SMOKE_USE_DISPLAY=1")
        return 0

    from mask import paint_mask  # noqa: F401  -- fail loudly here if the env is wrong
    paint_mask._import_gui()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        inputs = _write_inputs(tmp)
        _assert_annotation_loaded(inputs)
        test_guide_mode_window(tmp, inputs)
        test_labels_mode_window(tmp, inputs)
        test_labels_mode_resume(tmp, inputs)
        test_labels_mode_resume_from(tmp, inputs)
        test_detection_qc_location()
        test_single_sample_fill_switch()
        test_single_sample_density_heat_map()
        test_single_sample_fragments_moved_back(tmp, inputs)
        test_panels_are_resizable(tmp, inputs)
        test_assignment_panel_drops_one_region(tmp, inputs)
        test_reposition_panel(tmp, inputs)
        test_reposition_grab_from_click(tmp, inputs)
        test_reposition_three_pieces_each_move_their_own_way(tmp, inputs)
        test_reposition_refuses_a_plan_with_no_voxel_size(tmp, inputs)
        test_reposition_single_plane_grab_keeps_pieces_apart(tmp, inputs)
        test_reposition_export_stays_sparse(tmp, inputs)
        test_reposition_grab_is_armed_then_clicked(tmp, inputs)
        test_reposition_grab_prefers_the_painted_mask(tmp, inputs)
        test_reposition_names_follow_their_fragment(tmp, inputs)
        test_reposition_drag_the_outline(tmp, inputs)
        test_old_plans_drop_their_line_pairs(tmp, inputs)
        test_reposition_resume_redraws_the_ghosts(tmp, inputs)
        test_export_is_what_the_pipeline_reads(tmp, inputs)
        test_panels_are_tabbed_and_short(tmp, inputs)
    print("\nALL GUI SMOKE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
