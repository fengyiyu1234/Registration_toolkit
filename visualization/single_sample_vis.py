#DISPLAY=:1 python single_sample.py
import argparse
import napari
import pandas as pd
import numpy as np
import tifffile
import SimpleITK as sitk
from scipy import ndimage as ndi
import os
import glob
import json
import re
import time
import html
import yaml


from PyQt5.QtWidgets import (QComboBox, QLabel, QVBoxLayout, QHBoxLayout, QWidget, QFrame,
                             QCheckBox, QLineEdit, QPushButton, QDoubleSpinBox,
                             QFileDialog, QMessageBox, QSpinBox, QApplication,
                             QTreeWidget, QAbstractItemView)
from PyQt5.QtCore import Qt

# Run as `python visualization/<name>.py`, so sys.path[0] is visualization/, not
# the repo root; add the root so `shared` resolves.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared import atlas_reference   # check_label_dtype (lossy label dtypes)
from shared import hover_bar         # bottom 'region under cursor' strip (same as atlas_view)
from shared import local_config      # configs/<tool>.yaml
from shared import ontology_tree_ui  # shrinkable / set_dock_width

# Reposition 的数据模型住在 Registration_ants（pipeline 也用同一套），这里惰性
# 绑定：没装那个 editable install 的机器照样能开这个 viewer，只是少一个图层。
reposition = None


def _import_reposition():
    """绑上 registration_ants.reposition，装不上就返回 False。"""
    global reposition
    if reposition is None:
        try:
            from registration_ants import reposition as _reposition
        except ImportError as e:
            print(f"⚠️ registration_ants is not importable ({e}), so the "
                  f"\"fragments moved back\" layer is unavailable. It lives in "
                  f"../Registration_ants; install it with `pip install -e .` there.")
            return False
        reposition = _reposition
    return True


# ================= ⚙️ 用户配置区域 =================
#
# 路径不再写死在这里，而是放在 configs/single_sample.yaml（gitignored，模板是
# configs/single_sample.example.yaml）—— 换样本只改 yaml，不会变成 git diff。
# main() 里就地填充这个 dict，下面各处 CONFIG[...] 的读法保持不变。

CONFIG = {}

_REQUIRED_KEYS = ("sample_dir", "std_atlas_path", "ontology_json_path")

# ================= 🧠 1. JSON 脑区层级管理器 =================

# 侧边面板的【起始】宽度（px），不是上限 —— 面板都是 ontology_tree_ui.shrinkable
# 的，两条边都能拖。以前这里写的是 setMaximumWidth(320)，结果就是脑区名一长
# 就只能看见开头几个字、还拖不宽。
PANEL_START_WIDTH_PX = 340

# 左侧脑区树面板的起始宽度和名字列的起始宽度（同 atlas_view：都只是起点，能拖）。
# ontology 有 2-12 层深，太窄的话深层节点全是缩进。
REGION_DOCK_START_WIDTH_PX = 420
REGION_NAME_COLUMN_WIDTH_PX = 300
# 脑区树的列：名字 / 当前标签卷里的体素数 / 细胞数 / id。前三列和 id 的位置是
# ontology_tree_ui.populate_ontology_tree 定的（它只填 名字/体素/id），细胞数是
# 这里追加的第 4 列。
TREE_COL_VOXELS, TREE_COL_ID, TREE_COL_CELLS = 1, 2, 3


class OntologyManager:
    """脑区字典，两套编号各建一套索引。

    标签体积（标准图谱标签图、warp 回样本空间的标签图）里存的一律是 atlas 原始
    id；细胞表 cell_registration.csv 第 9 列存的却分两种情况 ——
      ClearMap  : graph_order（cellMap.py 里 convert_label(..., value='graph_order')）
      ANTs      : atlas 原始 id（registration_ants/cell_points.py 的列说明）
    两套编号的数值大面积重合（本机 CCF v3 的 1327 个脑区里有 1126 个数值既是某个
    id 又是某个 graph_order），所以不能像以前那样塞进同一张表按数值查名字 —— 那
    等于让 ClearMap 的细胞去认 id 空间的名字，张冠李戴且完全静默。查询接口统一带
    一个 key 参数说明数值属于哪套编号，默认 'id'（= 标签体积的编号空间）。
    """
    def __init__(self, json_path):
        # id 空间：atlas 标注文件里的原始 id
        self.id_to_name = {}
        self.name_to_id = {}
        # region_id → [(name, acronym), ...]，从根节点到该脑区自身的完整层级链，
        # 用来在 hover 时把"这是哪一级"说清楚。
        self.id_to_path = {}
        # graph_order 空间（ClearMap 细胞表用的编号）
        self.go_to_name = {}
        self.go_to_path = {}
        self.go_to_id = {}
        self.has_graph_order = False
        # float32 别名。ClearMap 的图谱标注是 float32 存的
        # (DeMBA_P5_annotation_trimmed*.tif)，而 CCF v3 里有 124 个 id 超过 float32
        # 的 24 位有效精度，写进文件时就被舍入成了另一个数（526157192 → 526157184），
        # 拿文件里的值去 ontology 查必然查不到 —— 本机图谱里这类体素占 1.0%，
        # hover 显示成 "Region 526157184"、按名字搜也搜不出来。
        # 两张表分别给"读文件的值→真实 id"和"真实 id→文件里的值"兜一次。
        self.f32_to_ids = {}
        self.id_to_f32 = {}
        # id -> {"name", "acronym", "structure_id_path"}：shared/hover_bar.py 底部
        # 脑区条要的格式（和 atlas_reference.structures 同形），从根到自身的 id 链。
        self.structures = {}
        self.parse_ontology(json_path)

    def parse_ontology(self, json_path):
        if not os.path.exists(json_path):
            print(f"❌ JSON not found: {json_path}")
            return

        print(f"📖 Parsing JSON Ontology...")
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        def extract_node(node, ancestors=(), id_ancestors=()):
            if isinstance(node, list):
                for item in node: extract_node(item, ancestors, id_ancestors)
                return
            if isinstance(node, dict):
                node_id = node.get('id') or node.get('structure_id')
                graph_order = node.get('graph_order')
                node_name = node.get('name') or node.get('safe_name') or node.get('acronym')

                path = ancestors
                id_path = id_ancestors
                if node_id is not None:
                    id_path = id_ancestors + (int(node_id),)
                if node_name is not None:
                    s_name = DataLoader.clean_part(node_name)
                    s_acr = DataLoader.clean_part(node.get('acronym'))
                    path = ancestors + ((s_name, s_acr),)
                    if graph_order is not None:
                        self.has_graph_order = True
                        self.go_to_name[int(graph_order)] = s_name
                        self.go_to_path[int(graph_order)] = path
                        if node_id is not None:
                            self.go_to_id[int(graph_order)] = int(node_id)
                    if node_id is not None:
                        self.id_to_name[int(node_id)] = s_name
                        self.id_to_path[int(node_id)] = path
                        self.structures[int(node_id)] = {
                            "name": s_name, "acronym": s_acr or None,
                            "structure_id_path": list(id_path)}
                        # 同名脑区（不同半球等）保留先遇到的那个 id，和以前一致
                        if s_name not in self.name_to_id:
                            self.name_to_id[s_name] = int(node_id)
                        alias = int(np.float32(int(node_id)))
                        if alias != int(node_id):
                            self.id_to_f32[int(node_id)] = alias
                            self.f32_to_ids.setdefault(alias, []).append(int(node_id))

                children = node.get('children') or node.get('msg')
                if children: extract_node(children, path, id_path)

        if isinstance(data, dict):
            if 'msg' in data: extract_node(data['msg'])
            elif 'children' in data: extract_node(data['children'])
            else: extract_node(data)
        elif isinstance(data, list):
            extract_node(data)

    def resolve_label_value(self, value):
        """把标签体积里读到的数值换成 ontology 里真实存在的 id。

        返回 (id, ambiguous)。ambiguous=True 表示这个被 float32 舍入过的值对应
        多个真实 id（如 526157192 和 526157196 都存成 526157184，通常是同一脑区的
        相邻亚层），只能取第一个 —— 调用方该把结果标成"近似"，不要说得太确定。
        """
        try:
            v = int(value)
        except (TypeError, ValueError):
            return None, False
        if v in self.id_to_name:
            return v, False
        cands = self.f32_to_ids.get(v)
        if cands:
            return cands[0], len(cands) > 1
        return v, False

    def label_value_variants(self, region_id):
        """一个真实 id 在标签体积里可能以哪些数值出现（自己 + float32 别名）。"""
        alias = self.id_to_f32.get(int(region_id))
        return (int(region_id), alias) if alias is not None else (int(region_id),)

    def subtree_ids(self, region_ids):
        """选中的节点连同全部后代的 id 集合。

        脑区树里点的经常是中间层节点（比如 Isocortex），标签卷和细胞表里存的却
        是叶子 id，只按节点自己的 id 找什么都亮不起来。structure_id_path 是根到
        自身的整条链，链上出现了任何一个选中节点的，就是它的后代（或它自己）。
        """
        wanted = {int(r) for r in region_ids}
        return {sid for sid, info in self.structures.items()
                if wanted.intersection(info["structure_id_path"])}

    def count_per_node(self, values, counts):
        """{节点 id: 计数（含全部后代）}，values 是标签卷 / 细胞表里的 atlas id。

        先把 float32 舍入过的值换回真实 id（见 resolve_label_value），再交给
        atlas_reference.voxels_per_ontology_node 把每个计数记到自身和每一级祖先上，
        和 atlas_view 的 Voxels 列是同一个口径。
        """
        merged = {}
        for v, c in zip(values, counts):
            rid, _ = self.resolve_label_value(v)
            if rid is not None and rid > 0:
                merged[rid] = merged.get(rid, 0) + int(c)
        return atlas_reference.voxels_per_ontology_node(
            self.structures, list(merged), list(merged.values()))

    def get_name(self, region_id, key='id'):
        if key == 'graph_order':
            try:
                return self.go_to_name.get(int(region_id), f"Region {region_id}")
            except (TypeError, ValueError):
                return f"Region {region_id}"
        rid, _ = self.resolve_label_value(region_id)
        if rid is None:
            return f"Region {region_id}"
        return self.id_to_name.get(rid, f"Region {region_id}")

    def get_path(self, region_id, key='id'):
        """返回 [(name, acronym), ...]，从最顶层祖先到该脑区自身。找不到就返回空列表。"""
        if key == 'graph_order':
            try:
                return list(self.go_to_path.get(int(region_id), ()))
            except (TypeError, ValueError):
                return []
        rid, _ = self.resolve_label_value(region_id)
        return list(self.id_to_path.get(rid, ())) if rid is not None else []

    def to_label_id(self, value, key='id'):
        """把细胞表里的编号换算成标签体积用的 atlas id。

        细胞点的颜色是拿这个 id 去问标签图层要的（get_color），不换算的话
        ClearMap 的 graph_order 会取到另一个脑区的颜色。查不到就退回 0。
        """
        try:
            value = int(value)
        except (TypeError, ValueError):
            return 0
        # 细胞表里 0 = background、-1 = no label（cellMap.py 的 raw_ids 约定），
        # 不是编号；graph_order 0 恰好是 root，不排掉的话所有背景细胞都会被涂成 root 色。
        if value <= 0:
            return 0
        if key == 'graph_order':
            return self.go_to_id.get(value, 0)
        return value

    def detect_cell_value_key(self, values, names):
        """判断细胞表第 9 列是 id 还是 graph_order：拿第 10 列的脑区名当答案对一遍。

        两条流程都会把脑区名一起写进 csv（ClearMap 第 10 列 name / ANTs 同一位置），
        所以哪套编号能对上更多行，第 9 列就是哪套编号 —— 比按数值范围猜可靠（数值
        大面积重合），也不依赖"哪个 pipeline 产的"这种外部信息。
        """
        if not self.has_graph_order:
            return 'id'  # 字典里根本没有 graph_order（如 DevCCF），只可能是 id
        score = {'id': 0, 'graph_order': 0}
        for v, n in zip(values, names):
            n = DataLoader.clean_part(n).lower()
            if not n or n in ('background', 'no label'):
                continue
            for key in score:
                if self.get_name(v, key=key).lower() == n:
                    score[key] += 1
        if score['graph_order'] == score['id'] == 0:
            return 'id'
        return 'graph_order' if score['graph_order'] > score['id'] else 'id'

    def get_lineage_lines(self, region_id, key='id'):
        """逐级 'acronym — full name'，用于终端打印时看清每一级到底是什么。"""
        return [f"{i}. {acr + ' — ' if acr else ''}{name}"
                for i, (name, acr) in enumerate(self.get_path(region_id, key=key))]

    def get_lineage_html(self, region_id, key='id'):
        """面板里用的层级块：从最顶层祖先一路列到该脑区自身，自身加粗。

        napari 0.8 的状态栏由后台 StatusChecker 线程按图层信息重算，手写 viewer.status
        会被立刻冲掉，所以脑区名和上级链只在这个面板里显示。
        """
        path = self.get_path(region_id, key=key)
        if not path:
            return "<i style='color:#a66;'>This ID is not in the ontology</i>"
        lines = []
        for i, (name, acr) in enumerate(path):
            text = html.escape(f"{acr} — {name}" if acr else name)
            if i == len(path) - 1:
                text = f"<b>{text}</b>"
            lines.append(f"<span style='color:#666;'>{i:>2}</span>&nbsp;{text}")
        return "<br>".join(lines)

# ================= 📂 2. 数据加载与处理 =================

# 细胞类别文件夹名 -> marker 组合。热图的类别下拉里把 neuron_/glia_ 两个文件夹
# 并成同一项用的就是它：YOLO 的形态判定（neuron/glia）在本项目的分析口径里已经
# 弃用，看密度时也没理由把同一种 marker 的细胞拆成两张图。
#
# 统计口径的唯一出处是 Registration_ants 的 stats/cell_tables.py:marker_signature
# （neuron_3_GFP_RFP_Sox9 -> GFP_RFP_Sox9；类名里的数字 token 是 tile 目录名混进
# 来的，不是批次）。这里照抄它的规则而不是 import：那个包不在 viewer 的依赖里，
# 装不上也应该能看图。规则变了两边都要改。
_SOMA_TYPES = ("neuron", "glia")


def marker_group(class_name):
    tokens = [t for t in re.split(r"[^a-zA-Z0-9]+", str(class_name)) if t]
    kept = [t for t in tokens if not t.isdigit() and t.lower() not in _SOMA_TYPES]
    return "_".join(kept) if kept else str(class_name)


class DataLoader:
    @staticmethod
    def clean_part(val):
        if pd.isna(val): return ""
        s = str(val).strip()
        s = re.sub(r"^b['\"]", "", s)
        s = re.sub(r"['\"]$", "", s)
        return s.strip().strip(',')

    @staticmethod
    def rotate_vol(arr, k):
        return np.rot90(arr, k=k, axes=(1, 2))

    @staticmethod
    def rotate_pts(pts, k, orig_shape):
        """将 (z,y,x) 坐标变换到旋转后的体积空间"""
        _, H, W = orig_shape
        pts = pts.copy()
        y, x = pts[:, 1].copy(), pts[:, 2].copy()
        if k == 1:   # 逆时针 90°: (y,x) → (W-1-x, y)
            pts[:, 1] = W - 1 - x
            pts[:, 2] = y
        elif k == 2: # 180°
            pts[:, 1] = H - 1 - y
            pts[:, 2] = W - 1 - x
        elif k == 3: # 顺时针 90°
            pts[:, 1] = x
            pts[:, 2] = H - 1 - y
        return pts

    @staticmethod
    def load_volume(path, dtype=None):
        """Read a 3D volume regardless of format: .tif/.tiff via tifffile,
        everything else (.nii/.nii.gz/.mhd/.mha/.nrrd) via SimpleITK -- ANTs
        writes standard NIfTI, and sitk reads it through the same ITK IO
        layer it already uses for ClearMap's .mhd files, so no special
        handling is needed per format beyond picking the reader."""
        if not path or not os.path.exists(path): return None
        if path.lower().endswith(('.tif', '.tiff')):
            arr = tifffile.imread(path)
        else:
            arr = sitk.GetArrayFromImage(sitk.ReadImage(path))
        if dtype is None:
            return arr
        # 标签图按无符号整型读时先把负值归零。ClearMap 的 volume/result.mhd 是
        # elastix 按 (ResultImagePixelType "short") 写出来的，而 CCF/DeMBA 的
        # 部分 id 超过 32767（本机 p5 图谱里 128 个），在 int16 里已经溢出成负数；
        # 直接 astype(uint32) 会变成 40 多亿的假 id，hover 显示 "Region 4294935936"。
        # 归零 = 当作背景，比假 id 诚实（受影响体素约 1%）。
        # Same class of problem as the signed-overflow branch below, opposite
        # direction: a float32 label volume has already lost the ids above
        # 2**24 by the time it reaches us, and casting to uint32 here makes the
        # rounded values look like clean integers again. Checked before the
        # cast, because afterwards there is nothing left to see.
        if np.issubdtype(np.dtype(dtype), np.unsignedinteger) and np.issubdtype(arr.dtype, np.floating):
            atlas_reference.check_label_dtype(arr.dtype, np.unique(arr), path)
        if np.issubdtype(np.dtype(dtype), np.unsignedinteger) and np.issubdtype(arr.dtype, np.signedinteger):
            n_neg = int((arr < 0).sum())
            if n_neg:
                print(f"⚠️ Label volume has {n_neg} negative voxels "
                      f"({os.path.basename(path)} is {arr.dtype}, so large ids overflowed "
                      f"when it was written); treating them as background.")
                arr = np.where(arr < 0, 0, arr)
        return arr.astype(dtype)

    @staticmethod
    def open_volume_lazy(path):
        """打开体积图像但尽量不整卷读进内存。

        原始配准 tiff 动辄几 GB~几十 GB，整卷 imread 会直接吃光内存；napari 每次
        只显示一层，所以给它一个能按需切片的对象就够了。优先级：
          memmap（未压缩 tiff，零拷贝，最快）→ zarr/dask（压缩 tiff，按 chunk 解码）
          → 整卷读入（前两者都不行时的兜底）
        非 tiff（nii/mhd）没有懒加载路径，只能整卷读 —— 它们本来就是降采样过的小文件。
        """
        if not path or not os.path.exists(path): return None
        if not path.lower().endswith(('.tif', '.tiff')):
            return sitk.GetArrayFromImage(sitk.ReadImage(path))

        size_gb = os.path.getsize(path) / 2**30
        # 放得下就整卷读进内存：懒加载每拖一层滑条都要重新读盘，图在网络盘（Y: 是
        # HPC 共享盘）上时每层都走一趟网络，拖起来一卡一卡，CPU/内存却都很闲。
        # 只读一次、之后切层全在内存里。只在占可用内存不到 1/4 时这么做，大到放不下
        # 的才退回下面的懒加载。
        try:
            import psutil
            avail_gb = psutil.virtual_memory().available / 2**30
        except Exception:
            avail_gb = 0.0
        if size_gb <= 0.25 * avail_gb:
            t0 = time.perf_counter()
            arr = tifffile.imread(path)
            print(f"   ↳ read into memory ({size_gb:.1f} GB, shape={arr.shape}) in "
                  f"{time.perf_counter() - t0:.0f} s; slicing no longer touches the disk")
            return arr
        print(f"   ↳ {size_gb:.1f} GB is too large for the {avail_gb:.0f} GB of free memory, "
              "opening lazily (each plane is read from disk as you scroll)")
        try:
            arr = tifffile.memmap(path, mode='r')
            print(f"   ↳ opened as a memmap ({size_gb:.1f} GB, shape={arr.shape}), read on demand")
            return arr
        except Exception:
            pass  # 压缩或分块不连续的 tiff memmap 不了，走 zarr
        try:
            import dask.array as da
            store = tifffile.imread(path, aszarr=True)
            arr = da.from_zarr(store)
            print(f"   ↳ opened via zarr/dask ({size_gb:.1f} GB, shape={arr.shape}), decoded on demand")
            return arr
        except Exception as e:
            print(f"   ↳ no lazy path available ({type(e).__name__}: {e}), reading the whole "
                  f"volume into memory ({size_gb:.1f} GB)")
            return tifffile.imread(path)

    @staticmethod
    def volume_shape(path):
        """只读 header 拿到 (z, y, x) 形状，不解码任何像素。

        算高分辨率原图的 scale 只需要降采样网格的形状，没必要把降采样图整卷读进来
        （nii.gz 尤其慢）。ITK 的 GetSize() 是 (x,y,z)，反过来才是 numpy 轴序。
        """
        if not path or not os.path.exists(path): return None
        try:
            if path.lower().endswith(('.tif', '.tiff')):
                with tifffile.TiffFile(path) as tf:
                    return tuple(tf.series[0].shape)
            reader = sitk.ImageFileReader()
            reader.SetFileName(path)
            reader.ReadImageInformation()
            return tuple(reversed(reader.GetSize()))
        except Exception as e:
            print(f"⚠️ Could not read the shape ({type(e).__name__}: {e}): {path}")
            return None

    @staticmethod
    def volume_spacing(path):
        """只读 header 拿到 (z, y, x) 体素尺寸（µm），拿不到就返回 None。

        reposition plan 里的位移全是【物理微米】，套到哪张网格上都要先知道那张网格
        一个体素多大。nii/mhd 的 header 里就记着（ITK 的 GetSpacing() 同样是
        (x,y,z)，反过来才是 numpy 轴序）；tiff 没有可靠的体素尺寸，所以这里不猜。
        """
        if not path or not os.path.exists(path): return None
        if path.lower().endswith(('.tif', '.tiff')): return None
        try:
            reader = sitk.ImageFileReader()
            reader.SetFileName(path)
            reader.ReadImageInformation()
            return tuple(float(v) for v in reversed(reader.GetSpacing()))
        except Exception as e:
            print(f"⚠️ Could not read the voxel size ({type(e).__name__}: {e}): {path}")
            return None

    @staticmethod
    def volume_origin(path):
        """只读 header 拿到 (z, y, x) 原点（µm），拿不到就返回 None。

        和 volume_spacing 成一对：把物理微米换成这张网格的下标要
        (point − origin) / spacing 两个量，正是 cell_points._physical_to_index
        用的式子。本流程产出的图基本都是 origin 0，但裁过的那些不是，写死 0
        会让细胞点整体偏掉裁掉的那一截。
        """
        if not path or not os.path.exists(path): return None
        if path.lower().endswith(('.tif', '.tiff')): return None
        try:
            reader = sitk.ImageFileReader()
            reader.SetFileName(path)
            reader.ReadImageInformation()
            return tuple(float(v) for v in reversed(reader.GetOrigin()))
        except Exception as e:
            print(f"⚠️ Could not read the origin ({type(e).__name__}: {e}): {path}")
            return None

    @staticmethod
    def estimate_contrast(arr, percentiles=(0.5, 95.5), max_planes=64, max_pixels=4_000_000):
        """抽样估计显示用的对比度，返回 (contrast_limits, 采样到的 (min, max))。

        normalize_image_8bit 那套要把整卷读进来算百分位，对懒加载的大图等于白懒加载。
        这里先按形状把三个轴的步长都算好、一次切片取样，读进内存的量和图像大小无关
        —— 写成 arr[::z_step] 再降采样的话，dask 分支会先把几十个整层解码出来
        （2.8 GB 的原图 ≈ 18 MB/层 × 79 层 = 1.4 GB），等于没懒加载。

        第二个返回值给 contrast_limits_range 用：napari 收到显式 contrast_limits
        时会把滑条范围也锁成同一对值，不放开的话亮度就提不过 95.5 分位。
        """
        z_step = max(1, arr.shape[0] // max_planes)
        n_planes = -(-arr.shape[0] // z_step)
        yx_step = max(1, int(np.sqrt(n_planes * arr.shape[1] * arr.shape[2] / max_pixels)))
        sub = np.asarray(arr[::z_step, ::yx_step, ::yx_step])
        low, high = np.percentile(sub, list(percentiles))
        high = max(float(high), float(low) + 1)
        return (float(low), high), (float(sub.min()), max(float(sub.max()), high))

    @staticmethod
    def resolve_native_paths(target_dir):
        """Find everything the Native view needs, whichever pipeline produced it.

        Returns a dict:
          pipeline  'clearmap' | 'ants' | None
          img       降采样样本图，定义 Native 视图的世界坐标网格（= 细胞表第 4-6
                    列 "resample 空间" 坐标所在的网格，两条流程都是**未裁剪**的
                    那一份：ClearMap 的 resampled.tif（cellMap.py 里
                    sink_shape 固定用全图）/ ANTs 的 <name>_fine_*um.nii.gz）
          labels    图谱标签图 warp 回样本空间的结果 —— 两条流程的 Native 视图都靠
                    它画脑区轮廓、hover 查脑区（ClearMap 的 volume/result.mhd 由
                    cellMap.py 的 transform_annotation_volume() 生成，ANTs 的是
                    <name>_labels_in_sample.nii.gz）
          cropped   labels 是否处在"裁剪后"的网格上（见下）

        ClearMap 的 registration.crop_for_registration 会先把 resampled.tif 裁一
        块出来当 elastix 的 fixed image，于是 volume/result.mhd 也在裁剪后的小网格
        上，而细胞坐标在全图网格上 —— 两者要对齐得先按裁剪偏移补回去
        （clearmap_crop_info + pad_to_grid 负责）。ANTs 那边 labels_in_sample
        是写回未裁剪 fine 网格的（实测 251×517×295，和 fine_20um 同形状），不需要。
        """
        cm_img = os.path.join(target_dir, 'resampled.tif')
        cm_labels = os.path.join(target_dir, 'volume', 'result.mhd')
        if os.path.exists(cm_img) or os.path.exists(cm_labels):
            return {
                'pipeline': 'clearmap',
                'img': cm_img if os.path.exists(cm_img) else None,
                'labels': cm_labels if os.path.exists(cm_labels) else None,
                'cropped': True,
            }

        fine_matches = glob.glob(os.path.join(target_dir, '*_fine_*um.nii.gz'))
        labels_matches = glob.glob(os.path.join(target_dir, '*_labels_in_sample.nii.gz'))
        return {
            'pipeline': 'ants' if (fine_matches or labels_matches) else None,
            'img': fine_matches[0] if fine_matches else None,
            'labels': labels_matches[0] if labels_matches else None,
            'cropped': False,
        }

    # "Cropped resampled image: (296, 517, 252) -> (296, 517, 232), offset=[ 0.  0. 20.]"
    # —— cellMap.py 的 crop_resampled_for_registration() 打进 log.txt 的那行，
    # 是裁剪偏移唯一被落盘的地方（形状之差只能给出裁掉了多少，给不出从哪裁的）。
    _CM_CROP_RE = re.compile(
        r"Cropped resampled image:\s*\(([^)]*)\)\s*->\s*\(([^)]*)\)\s*,\s*offset=\[([^\]]*)\]")

    @staticmethod
    def clearmap_crop_info(target_dir):
        """从 log.txt 解析裁剪信息，返回 {'offset', 'full_shape', 'cropped_shape'}
        （都换成 napari 的 (z, y, x) 轴序），解析不到就返回 None。

        log.txt 里的三个数是 ClearMap 自己的 (X, Y, Z) 轴序，而磁盘上的 tif /
        mhd 读进来是 (Z, Y, X)（ClearMap/IO/TIF.py 的 array_to_tif 写盘时就把轴
        反过来了），所以倒序即可。
        """
        log_path = os.path.join(target_dir, 'log.txt')
        if not os.path.exists(log_path):
            return None
        info = None
        try:
            with open(log_path, 'r', errors='replace') as f:
                for line in f:
                    m = DataLoader._CM_CROP_RE.search(line)
                    if m:  # 同一目录可能跑过多次，取最后一次
                        info = m
        except Exception as e:
            print(f"⚠️ Could not parse the crop info in log.txt ({type(e).__name__}: {e})")
            return None
        if info is None:
            return None

        def _triple(text):
            vals = [int(round(float(v))) for v in text.replace(',', ' ').split()]
            return tuple(reversed(vals)) if len(vals) == 3 else None

        out = {'full_shape': _triple(info.group(1)),
               'cropped_shape': _triple(info.group(2)),
               'offset': _triple(info.group(3))}
        return out if all(v is not None for v in out.values()) else None

    @staticmethod
    def pad_to_grid(arr, offset, full_shape, what=""):
        """把裁剪后的小体积按 offset 摆回全图网格（周围补 0）。

        用补零而不是给图层加 translate：hover / 点击取值是直接拿
        viewer.cursor.position 去索引 current_atlas_labels 的（见 setup_callbacks），
        translate 只挪显示、不挪数组下标，标签图一旦带 translate，鼠标读到的就是
        错位的体素。补零后"世界坐标 = 全图网格下标"这条前提对所有图层都成立，
        旋转、highlight 图层 np.zeros_like 之类的下游逻辑一行都不用改。
        20 µm 网格下整卷也就几十 MB，代价可以忽略。
        """
        if arr is None: return None
        if tuple(arr.shape) == tuple(full_shape) and not any(offset):
            return arr
        if any(o < 0 for o in offset) or any(
                o + s > f for o, s, f in zip(offset, arr.shape, full_shape)):
            print(f"⚠️ {what}: shape {tuple(arr.shape)} + offset {tuple(offset)} runs past "
                  f"the full grid {tuple(full_shape)}; giving up on aligning it.")
            return None
        out = np.zeros(tuple(full_shape), dtype=arr.dtype)
        out[offset[0]:offset[0] + arr.shape[0],
            offset[1]:offset[1] + arr.shape[1],
            offset[2]:offset[2] + arr.shape[2]] = arr
        print(f"   ↳ {what}: padded from the cropped grid {tuple(arr.shape)} back onto the "
              f"full grid {tuple(full_shape)}, offset (z,y,x)={tuple(offset)}")
        return out

    @staticmethod
    def density_volume(points_zyx, grid_shape, sigma_vox):
        """细胞点 -> 高斯模糊后的密度体积，返回 (体积 float32, 落在网格外的点数)。

        两步，都刻意做得笨：
        1. 最近邻投点计数 —— 一个体素里落了几个细胞就是几。这一步不做任何插值，
           所以体积的总和严格等于参与的细胞数。
        2. 各向异性高斯（每个轴的 σ 是"多少个体素"，由调用方按该轴的体素尺寸从
           微米换算，网格各向异性时三个轴的 σ 不同）。核是归一化的，所以模糊
           **不改变总和**：每个体素的值仍然是"摊到这里的细胞数"，除以体素体积就
           是 cells/mm³。

        落在网格外的点丢掉并把个数报回去 —— 静默丢的话，热图会在裁剪边界上凭空
        缺一块，而画面上看不出是缺了还是本来就没细胞。

        边界用 mode='constant'（脑外算 0）而不是 'reflect'：脑边缘的密度因此会
        往外糊出去一圈、并且比脑内偏低，这是"把细胞数摊开"这件事本身的性质，不是
        bug。要读绝对密度请看统计表（stats/group_stats.py 按脑区体积算），热图是
        用来看空间分布的。
        """
        counts = np.zeros(tuple(int(v) for v in grid_shape), dtype=np.float32)
        n_outside = 0
        pts = np.asarray(points_zyx, dtype=float)
        if pts.size:
            idx = np.rint(pts).astype(np.int64)
            inside = np.all((idx >= 0) & (idx < np.array(counts.shape)), axis=1)
            n_outside = int((~inside).sum())
            idx = idx[inside]
            # np.add.at 而不是 counts[idx] += 1：后者对重复下标只加一次，密度最高
            # 的那些体素（同一格里好几个细胞）恰恰全是重复下标。
            np.add.at(counts, (idx[:, 0], idx[:, 1], idx[:, 2]), np.float32(1.0))
        if any(float(sg) > 0 for sg in sigma_vox):
            counts = ndi.gaussian_filter(counts, sigma=[float(sg) for sg in sigma_vox],
                                         mode='constant', cval=0.0)
        return counts, n_outside

    @staticmethod
    def normalize_image_8bit(img_path):
        img = DataLoader.load_volume(img_path)
        if img is None: return None, None
        low, high = np.percentile(img, [0.5, 95.5])
        img_clipped = np.clip(img, low, high)
        return ((img_clipped - low) / (high - low) * 255).astype(np.uint8), img.shape

    @staticmethod
    def load_cells_from_registration(folder_path, ontology, coord_start):
        """动态扫描 cell_registration 下的子文件夹 (class_name)，读取其中的 cell_registration.csv

        列布局 (0-indexed): 0-2 原始像素坐标, 3-5 resample 空间坐标, 6-8 atlas 空间坐标,
        9 mapped_id, 10 region name, 11 slice_name, 12 tile_name, 13 score
        (后三者仅在 cellMap.py 较新版本生成的文件中存在)。coord_start 指定坐标起始列
        (3=resample空间, 6=atlas空间)。

        第 9 列的编号空间随流程而异（ClearMap 是 graph_order、ANTs 是 atlas id），
        所以脑区名直接用文件里第 10 列写好的那个，只在它为空时才回退到按编号查字典；
        另外额外算一列 label_id = 换算到标签图编号空间的 id，供细胞点取脑区颜色用。
        """
        all_dfs = []
        if not os.path.exists(folder_path): return pd.DataFrame()

        for entry in os.scandir(folder_path):
            if not entry.is_dir(): continue
            class_name = entry.name # 文件夹名即细胞分类名
            csv_path = os.path.join(entry.path, 'cell_registration.csv')

            if os.path.exists(csv_path):
                try:
                    df_raw = pd.read_csv(csv_path, header=None, names=range(20), engine='python')
                    if len(df_raw) > 0:
                        coords = df_raw.iloc[:, coord_start:coord_start + 3].values.astype(float)
                        valid_mask = ~np.isnan(coords).any(axis=1)
                        coords = coords[valid_mask]

                        ids = df_raw.iloc[:, 9].values[valid_mask]
                        ids = pd.to_numeric(pd.Series(ids), errors='coerce').fillna(0).astype(int).values

                        napari_pts = coords[:, [2, 1, 0]]

                        df_clean = pd.DataFrame(napari_pts, columns=['z', 'y', 'x'])
                        df_clean['class_name'] = class_name
                        df_clean['mapped_id'] = ids
                        # 第 10 列的脑区名（ClearMap 写 name，ANTs 同一位置写 name）。
                        # 编号空间判定和名字显示都用它，见下面的 detect_cell_value_key。
                        csv_names = (df_raw.iloc[:, 10].values[valid_mask]
                                     if df_raw.shape[1] > 10 else np.array([''] * len(ids)))
                        df_clean['csv_region'] = [DataLoader.clean_part(n) for n in csv_names]

                        # 原始像素坐标 (0-2列) 始终存在，用于标记细胞后回溯原始 tile。
                        raw_xyz = df_raw.iloc[:, 0:3].values.astype(float)[valid_mask]
                        df_clean['raw_x'] = raw_xyz[:, 0]
                        df_clean['raw_y'] = raw_xyz[:, 1]
                        df_clean['raw_z'] = raw_xyz[:, 2]

                        # slice_name/tile_name/score 只在新版 cellMap.py 输出的
                        # cell_registration.csv 中存在 (11/12/13列)；旧文件留空。
                        if df_raw.shape[1] > 12 and df_raw.iloc[:, 12].notna().any():
                            df_clean['slice_name'] = df_raw.iloc[:, 11].values[valid_mask]
                            df_clean['tile_name'] = df_raw.iloc[:, 12].values[valid_mask]
                            df_clean['score'] = (pd.to_numeric(df_raw.iloc[:, 13], errors='coerce').values[valid_mask]
                                                  if df_raw.shape[1] > 13 else np.nan)
                        else:
                            df_clean['slice_name'] = np.nan
                            df_clean['tile_name'] = np.nan
                            df_clean['score'] = np.nan

                        all_dfs.append(df_clean)
                        print(f"✅ Loaded {len(df_clean)} '{class_name}' cells.")
                except Exception as e:
                    print(f"❌ Failed to parse '{class_name}' coordinates: {e}")

        if not all_dfs:
            return pd.DataFrame()

        df = pd.concat(all_dfs, ignore_index=True)

        # 先定编号空间（拿名字列对答案），再据此补 region / label_id 两列。
        sample = df.sample(min(len(df), 5000), random_state=0)
        key = ontology.detect_cell_value_key(sample['mapped_id'].values, sample['csv_region'].values)
        print(f"🔢 Column 9 of the cell table reads as the '{key}' numbering space "
              f"({'ClearMap' if key == 'graph_order' else 'ANTs / raw atlas id'} style).")

        # 名字优先用文件里那一列；空的（老文件没写 name）才按编号查字典。
        fallback = df['csv_region'].eq('')
        df['region'] = df['csv_region']
        if fallback.any():
            df.loc[fallback, 'region'] = [ontology.get_name(uid, key=key)
                                          for uid in df.loc[fallback, 'mapped_id']]
        id_map = {uid: ontology.to_label_id(uid, key=key) for uid in df['mapped_id'].unique()}
        df['label_id'] = df['mapped_id'].map(id_map)
        return df


# ================= 🧩 2.5 碎片复位（reposition）=================
#
# 有 sample.reposition_plan 的样本，配准跑的是"把裂开的组织瓣合拢之后"的那一版
# 几何：Registration_ants 的 pipeline 在重采样之前就按 plan 把碎片挪回了原位
# （pipeline._load_reposition / _reposition_volume），所以 *_fine_*um.nii.gz、
# *_labels_in_sample.nii.gz、细胞表第 4-6 列全都在【合拢后】的坐标系里。
#
# 而 native_image_path 指向的原始 tiff 是【没合拢】的那一份 —— 碎片还甩在外面。
# 两者叠在一起看时，图谱是一整块完整的脑，碎片所在的位置底下什么标签都没有，
# hover 一律回答 background，尽管那块组织的细胞其实都好好地配准到了脑区上。
#
# 这一层就是把配准结果按同一个 plan 送回没合拢的几何：碎片落在哪、就把它在合拢
# 后拿到的图谱标签搬回哪，合拢后被它填上的窟窿留空。完整的那一层原样保留，两层
# 之间用控制面板上的开关切（切的同时也切 hover / 点击 / 搜索高亮读的是哪一卷）。


def _read_yaml(path):
    """读一个 yaml，读不动就返回 None（这条路上任何一步失败都只是少一个图层）。"""
    try:
        with open(path, encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else None
    except Exception as e:
        print(f"⚠️ Could not read {path} ({type(e).__name__}: {e})")
        return None


def find_pipeline_config(sample_dir):
    """跑出这个样本的那份 pipeline 配置，返回 (dict, 来源说明) 或 (None, None)。

    默认就在样本目录里找：run_pipeline 会把跑这一次用的 config 原样拷进
    output_dir（pipeline.py 的 shutil.copy2），所以样本目录自己就记着它是怎么跑
    出来的，不用在本工具的配置里再维护一份路径。快照出现之前跑的老结果没有这个
    文件，那时在配置里写 registration_config 指过去。
    """
    if CONFIG.get('registration_config'):
        candidates = [(CONFIG['registration_config'], "the config's registration_config")]
    else:
        candidates = [(path, f"the pipeline config snapshot {os.path.basename(path)}")
                      for path in sorted(glob.glob(os.path.join(sample_dir, '*.yaml'))
                                         + glob.glob(os.path.join(sample_dir, '*.yml')))]
    for path, source in candidates:
        cfg = _read_yaml(path)
        if isinstance((cfg or {}).get('sample'), dict):
            return cfg, source
    return None, None


def find_reposition_plan(sample_dir):
    """这个样本的 reposition plan 路径，没有就返回 None。返回 (path, 来源说明)。

    优先级：配置里写死的 reposition_plan > pipeline 配置里的
    sample.reposition_plan。显式写成空（`reposition_plan: ""`）= 明确不要这一层。
    """
    explicit = CONFIG.get('reposition_plan')
    if explicit is not None:
        if not explicit:
            return None, None
        return explicit, "the config's reposition_plan"

    cfg, source = find_pipeline_config(sample_dir)
    plan = ((cfg or {}).get('sample') or {}).get('reposition_plan')
    if plan:
        return os.path.expanduser(os.path.expandvars(str(plan))), source
    return None, None


def fragments_on_grid(fragments_path, plan, grid_shape, grid_voxel_um):
    """画好的碎片轮廓，填成实心之后重采样到样本网格（= 标签图那张网格）。

    轮廓是在原始 tiff 网格上画的、而且是稀疏的（只有真正抓过的那几层有体素，见
    reposition.densify_fragments 的说明），标签图却在各向同性的 fine 网格上，所以
    这里要跨一次网格。顺序是【先按 x/y 抽稀、再在原始 z 上填、最后按 z 抽稀】：
    填充是在原始的层间隔上做的，和 pipeline 当初真正搬动组织时用的是同一批层，
    只有平面内的分辨率降了 —— 反过来先抽 z 会把两个相邻关键层并到同一层上，那就
    不是同一个碎片了。

    平面内抽稀之后再插值，和"全分辨率插值完再抽稀"并不是逐体素相等的（SDF 插值
    在离散网格上只是近似同变），差别在边界那一两个体素上。这一层是拿来看的，不
    是拿来当配准输入的，为此把 3109×1375 的整卷填一遍（每个 label 一卷 700 MB
    的 bool）不值当。
    """
    if not _import_reposition():
        raise ImportError("registration_ants is required to fill fragment outlines")
    raw_shape = tuple(int(v) for v in plan['image_shape_zyx'])
    raw_um = [float(v) for v in plan['voxel_size_um']]        # (x, y, z)
    raw_zyx_um = (raw_um[2], raw_um[1], raw_um[0])

    img = sitk.ReadImage(str(fragments_path))
    arr = sitk.GetArrayViewFromImage(img)
    if tuple(arr.shape) != raw_shape:
        raise ValueError(f"{fragments_path} is {tuple(arr.shape)} but the plan was drawn on "
                         f"{raw_shape}")

    # 每个轴独立的最近邻下标映射。ITK 重采样保留 origin，原图体素 0 的中心就是
    # 降采样体素 0 的中心，所以样本网格下标 j 对应原始网格下标 j×(样本间距/原始
    # 间距) —— 和 _native_image_placement 里高分辨率图不加 translate 是同一条前提。
    def _index_map(n_out, out_um, in_um, n_in):
        return np.clip(np.rint(np.arange(n_out) * out_um / in_um).astype(int), 0, n_in - 1)

    iz, iy, ix = (_index_map(grid_shape[a], grid_voxel_um[a], raw_zyx_um[a], raw_shape[a])
                  for a in range(3))
    sub = np.ascontiguousarray(arr[np.ix_(np.arange(raw_shape[0]), iy, ix)])
    del img, arr
    return reposition.densify_fragments(sub)[iz]


def _sample_name_from_dir(sample_dir):
    """样本名。ANTs 输出目录是 <root>/<样本>/<图谱名>（如 TSC10/DeMBA_P5），
    目录名本身是图谱名，不是样本名；用产物文件前缀
    (<样本>_labels_in_sample.nii.gz / <样本>_in_atlas.nii.gz) 认出样本，
    都没有（ClearMap 等）才退回目录名。"""
    for suffix in ('_labels_in_sample.nii.gz', '_in_atlas.nii.gz'):
        matches = sorted(glob.glob(os.path.join(sample_dir, '*' + suffix)))
        if matches:
            return os.path.basename(matches[0])[:-len(suffix)]
    return os.path.basename(os.path.normpath(sample_dir))


# ================= 🎮 3. 主控制器 =================

class MainController:
    def __init__(self, viewer):
        self.viewer = viewer

        self.viewer.axes.visible = False

        self.ontology = OntologyManager(CONFIG['ontology_json_path'])
        
        # 获取基础工作目录信息
        self.target_dir = CONFIG['sample_dir']
        self.sample_name = _sample_name_from_dir(self.target_dir)
        self.viewer.title = f"{self.sample_name} — Spatial Explorer (Single Workspace)"

        self.current_atlas_labels = None
        self.current_cells_df = pd.DataFrame() 
        self.highlight_atlas = None
        self.highlight_cells = None
        self.last_hover_val = -1
        
        self.mode = None
        # 每个细胞类别图层开没开（class_name -> bool）。不再有 Cell Class Filter
        # 那一列勾选框 —— 直接在 napari 图层列表里点眼睛；这里记住选择，切视图、
        # 切背景细胞重建图层后照旧，搜索高亮也只取开着的类别。默认全关：细胞点铺满
        # 整卷会盖住图谱轮廓，先看配准、再按需打开。
        self.cell_visible = {}
        # 左侧脑区树里当前选中的节点（atlas id）。高亮、细胞筛选、导出都只认它，
        # 切视图 / 切背景细胞 / 开关细胞类别后按它重算（perform_search）。
        self.selected_region_ids = []
        self.region_items = {}          # id -> QTreeWidgetItem，setup_ui 里建
        self.region_presence = {}       # id -> 体素数+细胞数，"只看本样本有的"过滤用

        # 🔥 细胞密度热图：两个视图各自的显示网格（(z,y,x) 形状 + 体素微米数），
        # 由 load_sample_*_view 在旋转之后填。热图直接画在这张网格上，所以它跟
        # 图谱层、细胞点用的是同一套世界坐标，不需要任何 translate/scale。
        self.density_grid_shape = None
        self.density_voxel_um = None

        # 🧩 碎片复位：plan 里记的原始图路径（决定这一层默认要不要顶上去），以及
        # 默认值有没有下过 —— 下过之后就归用户的勾选说了算，切视图不该把它重置。
        self._restored_plan_image = None
        self._restored_choice_made = False

        # 🚩 Flagging: click a cell -> pin it -> export tile/slice provenance
        # for suspicious cells so the user can pull up the raw TB-scale tile.
        self.flagged_cells = []       # list[dict], persists across Native/Atlas views
        self.last_clicked_cell = None # dict, most recent cell click (candidate to pin)
        self.flag_layer = None        # current napari points layer showing pins for this view
        self.last_highlighted_df = pd.DataFrame()  # last region-tree selection result, for bulk export

        self.setup_ui()
        self.setup_callbacks()
        
        # 默认自动加载 Native 视图
        self.on_mode_change(self.combo_sample.currentText())

    def setup_highlight_layers(self, shape):
        """shape=None（没有任何标签体积可高亮）时只建细胞高亮层 —— 细胞的脑区筛选
        靠 csv 里的名字，不需要标签图，缺标签图时搜索仍应该能用。"""
        for name in [">> Highlight Atlas <<", ">> Highlight Cells <<", "✨ Selection"]:
            if name in self.viewer.layers: self.viewer.layers.remove(name)

        self.highlight_atlas = None
        if shape is not None:
            self.highlight_atlas = self.viewer.add_labels(np.zeros(shape, dtype=np.uint32),
                                                          name=">> Highlight Atlas <<", opacity=0.8)
        self.highlight_cells = self.viewer.add_points(np.empty((0, 3)), ndim=3, name=">> Highlight Cells <<",
                                                      face_color='white', border_color='yellow', size=self.spin_point_size.value(), opacity=1.0)

    @staticmethod
    def _fallback_region_color(label_id):
        """没有标签图层时给细胞点配色：按 id 定死的伪随机颜色。

        标签图缺失（如 ClearMap 的 volume/result.mhd 没生成成功）时以前是直接
        return、一个细胞都不画 —— 而细胞的脑区归属本来就写在 csv 里，不依赖标签图，
        不画等于把这个目录里唯一还完好的数据也藏起来。这里保证同一脑区在两种视图、
        多次启动之间颜色一致（种子只由 id 决定），只是和标签图的配色不是同一套。
        """
        rng = np.random.default_rng((abs(int(label_id)) * 2654435761) % (2 ** 32))
        return np.array([*rng.uniform(0.35, 1.0, 3), 1.0])

    def render_cells_from_df(self, df_cells, labels_layer):
        if df_cells.empty: return

        # --- 新增：如果未勾选，则过滤掉 mapped_id 为 0 的背景细胞 ---
        if hasattr(self, 'cb_show_bg') and not self.cb_show_bg.isChecked():
            df_cells = df_cells[df_cells['mapped_id'] != 0]
        # -------------------------------------------------------------
        if df_cells.empty: return

        # 颜色跟标签图层保持一致（拿换算到 id 空间的 label_id 去问它要颜色）；
        # 没有标签图层就退回自算的固定配色，细胞照画。
        id_color_map = {0: np.array([0.5, 0.5, 0.5, 1.0])}
        for uid in df_cells['label_id'].unique():
            if uid == 0: continue
            id_color_map[uid] = (labels_layer.get_color(uid) if labels_layer is not None
                                 else self._fallback_region_color(uid))

        # 动态读取并渲染独特的 class_name
        unique_classes = sorted(df_cells['class_name'].unique())
        
        for cls_name in unique_classes:
            sub_df = df_cells[df_cells['class_name'] == cls_name]
            if len(sub_df) > 0:
                coords = sub_df[['z', 'y', 'x']].values
                colors = np.array([id_color_map[uid] for uid in sub_df['label_id']])
                
                is_vis = self.cell_visible.setdefault(cls_name, bool(CONFIG.get('cells_visible', True)))
                
                layer = self.viewer.add_points(
                    coords, name=f"Cell: {cls_name}", face_color=colors,
                    symbol='disc', size=self.spin_point_size.value(), border_width=0, blending='translucent', visible=is_vis
                )
                # Carried through for click-to-pin export (tile/slice
                # provenance -- see DataLoader.load_cells_from_registration).
                layer.features = pd.DataFrame({
                    'Region': sub_df['region'].values,
                    'LabelId': sub_df['label_id'].values,
                    'Class': sub_df['class_name'].values,
                    'Tile': sub_df['tile_name'].values,
                    'Slice': sub_df['slice_name'].values,
                    'Score': sub_df['score'].values,
                    'RawX': sub_df['raw_x'].values,
                    'RawY': sub_df['raw_y'].values,
                    'RawZ': sub_df['raw_z'].values,
                })
                # 这个图层画的是 current_cells_df 里的哪几行 —— 换坐标系时直接
                # 按行号取新坐标，不用把背景细胞过滤那一套再推一遍（见
                # _apply_cell_geometry）。
                layer.metadata['cell_rows'] = sub_df.index.values
                layer.events.highlight.connect(self.on_cell_layer_click)
                layer.events.visible.connect(
                    lambda e, n=cls_name: self.on_cell_layer_visible(n, e.source.visible))

    # ================= 🔥 细胞密度热图 =================
    #
    # 细胞点画的是"每颗细胞在哪"，密度图画的是"哪一片细胞多"：把细胞数投到显示
    # 网格上再高斯模糊。两个视图都能开 —— 图谱空间（用细胞表第 7-9 列，热图叠在
    # 标准图谱上）和原图空间（第 4-6 列，热图叠在原图 + 变形回来的图谱上）——
    # 用的是跟细胞点完全相同的那套坐标，所以点和热团永远对得上。
    #
    # 没有 ontology level 这个概念：值是逐体素的，不经过任何脑区归并，也就不需要
    # 选层。相应地它**不是**统计表里的 Density —— 那个是"脑区内细胞数 ÷ 该区在这
    # 个样本里的体积"，逐区一个数；这里是空间平滑的结果，脑区边界不参与。

    DENSITY_LAYER_NAME = "🔥 Cell Density"
    DENSITY_FALLBACK_VOXEL_UM = 20.0

    def _grid_voxel_um(self, paths, k):
        """当前显示网格的体素尺寸 (z,y,x) µm。

        σ 要从微米换成体素、计数要换成 cells/mm³，都得知道这个。tif 里没有可靠的
        体素尺寸（DataLoader.volume_spacing 对 tif 直接返回 None，不猜），所以按
        顺序问几个处在同一张网格上的候选文件；全问不到才退到 20 µm 并说一声——
        本项目的 fine/图谱网格都是 20 µm，退化值错了也只是 σ 和密度的标尺错，
        热团的位置和形状不受影响。
        """
        for path in paths:
            spacing = DataLoader.volume_spacing(path)
            if spacing:
                # rot90 换的是 y/x 两轴，体素尺寸得跟着换，否则各向异性网格上
                # σ 会加在错的轴上。
                return (spacing[0], spacing[2], spacing[1]) if k % 2 else tuple(spacing)
        print(f"   ↳ no file in this view records a voxel size, so the density heat map "
              f"assumes {self.DENSITY_FALLBACK_VOXEL_UM:g} µm isotropic (only the sigma and "
              f"the cells/mm³ scale depend on it, not where the hot spots are).")
        return (self.DENSITY_FALLBACK_VOXEL_UM,) * 3

    def _populate_density_classes(self, df_cells):
        """热图的类别下拉：全部 / 按 marker 合并 / 单个类别文件夹。

        故意跟左边那排 class 勾选框分开：那排管的是"点画不画"，默认全不勾（点铺
        满整卷会盖住图谱轮廓），热图要是跟着它走就永远是空的。
        """
        combo = self.combo_density_class
        keep = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("All classes", ("all", None))
        if not df_cells.empty:
            classes = sorted(df_cells['class_name'].unique())
            for group in sorted({marker_group(c) for c in classes}):
                combo.addItem(f"marker · {group}", ("marker", group))
            for cls in classes:
                combo.addItem(f"class · {cls}", ("class", cls))
        if keep is not None:
            for i in range(combo.count()):
                if combo.itemData(i) == keep:
                    combo.setCurrentIndex(i)
                    break
        combo.blockSignals(False)

    def _density_points(self):
        """进热图的细胞点 (n,3) 和一句"这是哪些细胞"。

        背景细胞（mapped_id=0，warp 之后落在图谱外）跟着 "Show Background Cells"
        那个开关走：它们不在任何脑区里，算进去会在脑外堆出一片假热区。
        """
        df = self.current_cells_df
        if df.empty:
            return np.empty((0, 3)), "no cells loaded"
        if hasattr(self, 'cb_show_bg') and not self.cb_show_bg.isChecked():
            df = df[df['mapped_id'] != 0]
        kind, value = self.combo_density_class.currentData() or ("all", None)
        if kind == "marker":
            df = df[df['class_name'].map(marker_group) == value]
            what = f"marker {value}"
        elif kind == "class":
            df = df[df['class_name'] == value]
            what = value
        else:
            what = "all classes"
        return df[['z', 'y', 'x']].to_numpy(dtype=float), what

    def _refresh_density(self):
        """按当前设置重建热图图层（开关关着就只是把它移掉）。

        每次都整卷重算而不是缓存：一次高斯在 20 µm 半脑网格（约 4000 万体素）上
        大概一两秒，而缓存要跟着类别、σ、背景开关、碎片几何开关一起失效，省下的
        时间不值那些失效逻辑。
        """
        name = self.DENSITY_LAYER_NAME
        if name in self.viewer.layers:
            self.viewer.layers.remove(name)
        if not getattr(self, 'cb_density', None) or not self.cb_density.isChecked():
            self.lbl_density.setText("")
            return
        if self.density_grid_shape is None:
            self.lbl_density.setText("⚠️ This view has no display grid, so there is nothing "
                                     "to paint the density onto.")
            return

        points, what = self._density_points()
        voxel_um = self.density_voxel_um or (self.DENSITY_FALLBACK_VOXEL_UM,) * 3
        sigma_um = float(self.spin_density_sigma.value())
        sigma_vox = tuple(sigma_um / v for v in voxel_um)

        self.viewer.status = f"Computing the density heat map ({len(points)} cells)..."
        vol, n_outside = DataLoader.density_volume(points, self.density_grid_shape, sigma_vox)
        # 每个体素摊到的细胞数 -> cells/mm³，这样换 σ、换网格、换样本时数值还有
        # 可比性（模糊不改变总和，所以整卷的和 × 体素体积 = 参与的细胞数）。
        voxel_mm3 = float(np.prod(voxel_um)) * 1e-9
        vol /= np.float32(voxel_mm3)

        peak = float(vol.max()) if vol.size else 0.0
        positive = vol[vol > 0]
        # 上限取正值的 99.5 分位而不是峰值：密度分布是长尾的，按峰值拉的话除了
        # 最亮的那几团之外全是黑的。滑条范围仍然放到峰值，想看极值随时能拉。
        hi = float(np.percentile(positive, 99.5)) if positive.size else 1.0
        hi = max(hi, 1e-6)

        layer = self.viewer.add_image(vol, name=name, colormap='inferno',
                                      blending='additive', opacity=0.9,
                                      contrast_limits=(0.0, hi))
        layer.contrast_limits_range = (0.0, max(peak, hi))
        # 垫在最底下那张图（原图 / Sample in Atlas）之上、图谱标签和细胞点之下：
        # additive 混合下 0 是透明的，热团压住灰度图正是要的，但压住图谱轮廓和
        # 细胞点就把参照物盖掉了。
        if len(self.viewer.layers) > 1:
            self.viewer.layers.move(self.viewer.layers.index(name), 1)

        note = (f"  ⚠️ {n_outside} cell(s) fell outside this grid and were dropped"
                if n_outside else "")
        sigma_txt = "×".join(f"{sg:.1f}" for sg in sigma_vox)
        self.lbl_density.setText(
            f"{len(points):,} cells ({what}) · σ {sigma_um:g} µm = {sigma_txt} vox (z,y,x) · "
            f"peak {peak:,.0f}, display max {hi:,.0f} cells/mm³{note}")
        self.viewer.status = f"Density heat map: {len(points)} cells, peak {peak:,.0f} cells/mm³"
        print(f"🔥 Density heat map: {len(points)} cells ({what}), grid "
              f"{tuple(self.density_grid_shape)} at {tuple(round(v, 3) for v in voxel_um)} µm, "
              f"σ={sigma_um:g} µm, peak {peak:,.0f} cells/mm³{note}")

    def perform_search(self):
        """按左侧脑区树当前选中的节点，重算图谱高亮和细胞高亮。

        选中一个节点 = 它自己 + 全部后代（OntologyManager.subtree_ids）；Ctrl/Shift
        多选取并集。图谱和细胞都按 atlas id 匹配，不再按名字字符串 —— 名字匹配
        选 "Isocortex" 时一个细胞都对不上（细胞表里写的是叶子脑区的名字）。
        """
        self.last_highlighted_df = pd.DataFrame()
        sids = list(self.selected_region_ids)

        if not sids:
            if self.highlight_cells is not None: self.highlight_cells.data = np.empty((0, 3))
            if self.highlight_atlas is not None and self.current_atlas_labels is not None:
                self.highlight_atlas.data = np.zeros_like(self.current_atlas_labels)
            self._set_region_status("Nothing selected. Pick a region in the tree (Ctrl/Shift-click "
                                    "for several) or click one in the image.")
            return

        wanted = self.ontology.subtree_ids(sids)
        names = [self.ontology.structures[s]["name"] for s in sids if s in self.ontology.structures]
        shown = ", ".join(names[:3]) + (f" … (+{len(names) - 3})" if len(names) > 3 else "")

        # 1. 图谱高亮。float32 存的图谱里大 id 会被舍入（见 OntologyManager 的 f32
        #    别名），只按真实 id 找会漏掉整块脑区，所以每个 id 连同别名一起找。
        n_voxels = None
        if self.highlight_atlas is not None and self.current_atlas_labels is not None:
            values = [v for rid in wanted for v in self.ontology.label_value_variants(rid)]
            mask = np.isin(self.current_atlas_labels, values)
            h_data = np.zeros_like(self.current_atlas_labels)
            h_data[mask] = self.current_atlas_labels[mask]
            self.highlight_atlas.data = h_data
            n_voxels = int(mask.sum())

        # 2. 细胞高亮：只取图层开着的类别（关着的类别连点都不画，高亮出来反而误导）。
        n_cells, n_cells_all = 0, 0
        if not self.current_cells_df.empty and self.highlight_cells is not None:
            df = self.current_cells_df
            if hasattr(self, 'cb_show_bg') and not self.cb_show_bg.isChecked():
                df = df[df['mapped_id'] != 0]
            in_region = df[df['label_id'].isin(wanted)]
            active_classes = [name for name, on in self.cell_visible.items() if on]
            subset_df = in_region[in_region['class_name'].isin(active_classes)]
            pts = subset_df[['z', 'y', 'x']].values
            self.highlight_cells.data = pts if len(pts) else np.empty((0, 3))
            self.last_highlighted_df = subset_df.copy()
            n_cells, n_cells_all = len(subset_df), len(in_region)

        parts = [f"<b>{html.escape(shown)}</b>"]
        if n_voxels is not None:
            parts.append(f"{n_voxels:,} voxels highlighted")
        if not self.current_cells_df.empty:
            parts.append(f"{n_cells:,} cells highlighted"
                         + (f" ({n_cells_all:,} in total; only cell layers that are switched "
                            f"on are highlighted)" if n_cells != n_cells_all else ""))
        self._set_region_status(" · ".join(parts))

    def _set_region_status(self, text):
        if getattr(self, 'lbl_region_status', None) is not None:
            self.lbl_region_status.setText(text)

    # --- 🌳 脑区树 ---

    def _refresh_region_counts(self):
        """换了视图（标签卷 / 细胞表变了）之后，重算树上每个节点的体素数和细胞数。

        数的是当前视图的标签卷：Native 视图是变形回样本的标签图，Atlas 视图是标准
        图谱。pandas 的 value_counts 是哈希计数，几千万体素一两秒，比 np.unique
        的整卷排序快得多；标签值可达 6e8，bincount 用不了。
        """
        voxels, cells = {}, {}
        if self.current_atlas_labels is not None:
            vc = pd.Series(np.asarray(self.current_atlas_labels).ravel()).value_counts(sort=False)
            voxels = self.ontology.count_per_node(vc.index.values, vc.values)
        if not self.current_cells_df.empty:
            vc = self.current_cells_df['label_id'].value_counts(sort=False)
            cells = self.ontology.count_per_node(vc.index.values, vc.values)

        self.region_presence = {sid: voxels.get(sid, 0) + cells.get(sid, 0)
                                for sid in set(voxels) | set(cells)}
        for sid, item in self.region_items.items():
            nv, nc = voxels.get(sid, 0), cells.get(sid, 0)
            item.setText(TREE_COL_VOXELS, f"{nv:,}" if nv else "—")
            item.setText(TREE_COL_CELLS, f"{nc:,}" if nc else "—")
            # 灰掉而不是删掉：保留真实的树形，空节点的整棵子树也必然是空的
            # （计数会记到每一级祖先上），所以不会藏住任何能选的后代。
            item.setDisabled(not (nv or nc))
        self._refresh_region_filter()

    def _refresh_region_filter(self):
        text = self.input_region_filter.text()
        visible = atlas_reference.visible_tree_ids(
            self.ontology.structures, self.region_presence, text,
            self.cb_region_present_only.isChecked())
        for sid, item in self.region_items.items():
            item.setHidden(sid not in visible)
        if text.strip():
            self.region_tree.expandAll()

    def _on_region_tree_selection(self):
        self.selected_region_ids = [item.data(0, Qt.UserRole)
                                    for item in self.region_tree.selectedItems()]
        self.perform_search()

    def select_region(self, region_id):
        """在树里选中某个脑区（图像上点了它 / 点了一个细胞时），并滚到它。

        选中会触发 itemSelectionChanged -> perform_search，高亮跟着走。被过滤
        藏起来的节点先清掉过滤再选，不然选中了也看不见。
        """
        rid, _ = self.ontology.resolve_label_value(region_id)
        item = self.region_items.get(rid)
        if item is None:
            return False
        if item.isHidden():
            self.input_region_filter.clear()      # textChanged -> 重新过滤
            if item.isHidden():                   # "只看本样本有的" 把它藏了
                self.cb_region_present_only.setChecked(False)
        parent = item.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()
        self.region_tree.setCurrentItem(item)     # 单选，替换掉之前的选择
        self.region_tree.scrollToItem(item, QAbstractItemView.PositionAtCenter)
        return True

    def jump_to_selection(self):
        """把当前切面和视野中心移到高亮区域的中间。"""
        if self.highlight_atlas is not None and self.highlight_atlas.data.any():
            centre = atlas_reference.mask_centre_index(self.highlight_atlas.data != 0)
        elif not self.last_highlighted_df.empty:
            centre = tuple(np.median(self.last_highlighted_df[['z', 'y', 'x']].values, axis=0))
        else:
            self._set_region_status("Nothing highlighted to jump to.")
            return
        if centre is None:
            return
        for axis, value in enumerate(centre):
            self.viewer.dims.set_point(axis, float(value))
        self.viewer.camera.center = tuple(float(v) for v in centre)

    # --- 视图加载 ---

    def _resolve_native_image_path(self, resampled_path):
        """Native 视图显示哪张图：配置里指定了原始配准图就用它，否则用降采样图。"""
        hires = CONFIG.get('native_image_path')
        if not hires:
            return resampled_path
        if not os.path.exists(hires):
            print(f"⚠️ native_image_path does not exist, falling back to the downsampled "
                  f"image: {hires}")
            return resampled_path
        print(f"🔍 Using the full-resolution image: {hires}")
        return hires

    def _native_image_placement(self, img_shape, ref_shape):
        """把原始分辨率图像摆到降采样网格（= 世界坐标系）上，返回 (ok, scale)。

        细胞点用的是 cell_registration.csv 里的 resample 空间坐标，标签图也在同一
        网格上，所以世界坐标保持 = 降采样网格，只给这张高分辨率图加 scale，其余图层
        和 hover 取值（直接拿 viewer.cursor.position 去索引标签数组）的逻辑都不用动。
        scale=None 表示两者本来就同一网格，不用缩放；ok=False 表示对不齐、不该显示
        —— 高分图按 1:1 摆进去会和细胞点差好几倍，还不如不画。

        没有 translate：Registration_ants 用 ants.resample_image 生成降采样图，ITK
        重采样保留 origin，原图体素 0 的中心就是降采样体素 0 的中心（实测 raw idx i
        → fine idx i × spacing 比，精确成立），而 napari 把体素 i 画在世界坐标
        i*scale 处，正好对上。只有 cv2.resize/scipy.zoom 那种"外框对齐"的重采样才需
        要 (scale-1)/2 的半格补偿 —— 加错方向会整体偏半个降采样体素。

        scale 默认取两者形状之比。ants.resample_image 的输出尺寸是
        round(size*spacing/target)，所以这个比值最多差半个降采样体素（本样本
        2273→296，误差 0.2%，边缘累计约 0.5 个 20 µm 体素）；要精确就在 config 里
        写 native_image_scale = 原始体素尺寸 ÷ fine_target_um，按 (z,y,x) 序。
        """
        override = CONFIG.get('native_image_scale')
        if override:
            scale = tuple(float(s) for s in override)
        elif ref_shape is None:
            print("⚠️ No downsampled grid found (resampled.tif / *_fine_*um.nii.gz / label "
                  "volume), so the full-resolution image cannot be aligned to the cell "
                  "coordinate system.\n"
                  "   Use the downsampled image instead, or set native_image_scale "
                  "explicitly in the config.")
            return False, None
        elif tuple(img_shape) == tuple(ref_shape):
            return True, None
        else:
            scale = tuple(r / i for r, i in zip(ref_shape, img_shape))
        print(f"   ↳ aligned to the downsampled grid "
              f"{tuple(ref_shape) if ref_shape else '(scale from the config)'}: "
              f"scale={tuple(round(s, 4) for s in scale)}")
        return True, scale

    def _native_grid_offset(self, vol_shape, grid_shape, what):
        """裁剪后的体积在全图网格里的 (z,y,x) 偏移；返回 None 表示不该显示这一卷。

        形状本来就一致 → 偏移全 0。不一致时只可能是 ClearMap 的
        crop_for_registration：偏移从 log.txt 解析（config 里的
        labels_crop_offset 优先，日志被清掉或跑的是老版本 cellMap.py 时用它兜底）。
        两处都拿不到就宁可不画 —— 静默错位几十个体素比缺一层危险得多，判断配准好坏
        看的就是这个偏移量级的边界差。
        """
        if tuple(vol_shape) == tuple(grid_shape):
            return (0, 0, 0)
        override = CONFIG.get('labels_crop_offset')
        if override:
            offset = tuple(int(v) for v in override)
        else:
            info = DataLoader.clearmap_crop_info(self.target_dir)
            offset = info['offset'] if info else None
        if offset is None:
            print(f"⚠️ {what}: shape {tuple(vol_shape)} does not match the sample grid "
                  f"{tuple(grid_shape)}, and the crop offset cannot be determined --\n"
                  "   this is what ClearMap's registration.crop_for_registration looks like. "
                  "The offset is in that\n   directory's log.txt, on the "
                  "\"Cropped resampled image: ... offset=[...]\" line; if the log is gone, "
                  "write\n   labels_crop_offset: [z, y, x] in the config by hand "
                  "(napari axis order, i.e. the reverse\n   of the [x,y,z] in "
                  "log.txt).\n"
                  "   Skipping this layer for now, with no alignment.")
            return None
        return offset

    def _build_restored_labels(self, labels, labels_path, pipeline):
        """标签图的"碎片搬回原位"版本，这个样本没有碎片就返回 None。

        任何一步不成立（没有 plan / 装不上 registration_ants / 轮廓文件没了 /
        plan 和这个样本对不上）都只是打一行说明然后返回 None —— 少一个可选图层
        不该让整个 viewer 起不来。
        """
        self._restored_plan_image = None
        if pipeline != 'ants':
            return None          # reposition 是 ANTs 流程独有的，ClearMap 没有
        plan_path, source = find_reposition_plan(self.target_dir)
        if not plan_path:
            # 说一句而不是静默：碎片图层不出现有两种原因（这个样本本来就没裂过 /
            # 跑的那次配置没被拷进来），沉默的话两者长得一模一样，只能去翻代码。
            print("🧩 No reposition plan for this sample, so there is no \"fragments moved "
                  "back\" layer.\n"
                  f"   ↳ looked in {self.target_dir} for the pipeline config snapshot "
                  "run_pipeline.sh leaves\n"
                  "     there, for a sample.reposition_plan in it. Runs from before that "
                  "snapshot existed have\n"
                  "     none -- point registration_config at the pipeline yaml (or "
                  "reposition_plan at the json)\n"
                  "     in the config if this sample really was repositioned.")
            return None
        if not os.path.exists(plan_path):
            print(f"⚠️ {source} points at a reposition plan that does not exist: {plan_path}")
            return None
        if not _import_reposition():
            return None

        try:
            plan = reposition.read_plan(plan_path)
            self._restored_plan_image = plan.get('image_path')
            print(f"🧩 Reposition plan ({source}): {plan_path}\n"
                  f"   ↳ {len(plan['fragments'])} fragment(s), "
                  f"{sum(len(f['keyframes']) for f in plan['fragments'])} keyframe(s)")
            fragments_path = plan.get('labels_path')
            if not fragments_path or not os.path.exists(fragments_path):
                print(f"⚠️ The plan names labels_path={fragments_path!r}, which does not "
                      f"exist -- that file is the fragment outlines the plan moves, so "
                      f"without it there is nothing to move back. Layer skipped.")
                return None

            spacing = DataLoader.volume_spacing(labels_path)
            if spacing is None:
                print(f"⚠️ Could not read the voxel size of {labels_path}; without it the "
                      f"plan (microns on the raw grid) cannot be put on this grid. "
                      f"Layer skipped.")
                return None
            self._check_plan_grid(plan, labels.shape, spacing)

            fragments = fragments_on_grid(fragments_path, plan, labels.shape, spacing)
            plan_here = reposition.rescale_plan(
                plan, (spacing[2], spacing[1], spacing[0]), image_shape_zyx=labels.shape)
            restored = reposition.restore_labels_to_original(labels, fragments, plan_here)
        except Exception as e:
            print(f"⚠️ Could not put the registration result back on the un-repositioned "
                  f"geometry ({type(e).__name__}: {e}). Layer skipped.")
            return None

        moved = int((restored != labels).sum())
        print(f"   ↳ restored onto the original geometry: {moved} voxel(s) differ from the "
              f"complete atlas ({100 * moved / labels.size:.2f}% of the volume)")
        return restored

    @staticmethod
    def _check_plan_grid(plan, grid_shape, grid_voxel_um):
        """plan 画的那张原始网格和这个样本网格是不是同一块物理空间。

        两者体素尺寸不同是常态（原始 2.6/2.6/32 µm vs fine 20 µm 各向同性），所以
        只能比物理尺寸：原始形状×原始体素 应该和 样本形状×样本体素 对得上，差得超过
        一个样本体素就说明这份 plan 根本不是这个样本的 —— 那种情况下照样能算出一
        个结果，只是把组织搬到了毫无道理的地方，而且不会有任何报错。
        """
        raw_um = [float(v) for v in plan['voxel_size_um']]          # (x, y, z)
        raw_zyx_um = (raw_um[2], raw_um[1], raw_um[0])
        raw_shape = tuple(int(v) for v in plan['image_shape_zyx'])
        for axis, name in enumerate('zyx'):
            raw_extent = raw_shape[axis] * raw_zyx_um[axis]
            grid_extent = grid_shape[axis] * grid_voxel_um[axis]
            if abs(raw_extent - grid_extent) > grid_voxel_um[axis]:
                raise ValueError(
                    f"the plan was drawn on a {raw_shape} grid at {raw_zyx_um} um/voxel "
                    f"(z,y,x), which spans {raw_extent:.0f} um in {name}, while this "
                    f"sample's label volume is {grid_shape} at {grid_voxel_um} um/voxel "
                    f"and spans {grid_extent:.0f} um -- these are not the same sample")

    def _add_original_geometry_coords(self, df_cells, labels_path):
        """给细胞表补一套"原图几何"的坐标（z_orig/y_orig/x_orig），补不上返回 False。

        不用把 reposition 再跑一遍：细胞在【没合拢】的原图上的位置本来就存在
        cell_registration.csv 的第 1-3 列里，cell_points.py 特意不动它们（"that
        is where the cell really is in the data on disk, and the only way back
        to it"）。剩下的只是换算到标签图那张网格上，用的是 cell_points 算第
        4-6 列时的同一个式子：

            fine_index = (raw_index × cells_voxel_um − origin) ÷ spacing

        —— 区别只在于喂进去的是没被碎片搬动过的那一份坐标。

        所以没坐在碎片上的细胞，两套坐标必须逐位相同；下面就拿这一点当自检，
        对不上就说明 cells_voxel_size_um 取错了，宁可不换也不画一堆错位的点。
        """
        cells_um = CONFIG.get('cells_voxel_size_um')
        source = "the config's cells_voxel_size_um"
        if not cells_um:
            cfg, cfg_source = find_pipeline_config(self.target_dir)
            cells_um = ((cfg or {}).get('cells') or {}).get('voxel_size_um')
            source = f"cells.voxel_size_um from {cfg_source}"
        if not cells_um:
            print("⚠️ The cell centroids' own voxel size is not known (no cells.voxel_size_um "
                  "in the pipeline\n   config, no cells_voxel_size_um here), so the cell "
                  "points cannot be put back on the\n   original geometry -- they stay in "
                  "the registered one while the atlas layer switches.")
            return False

        spacing, origin = (DataLoader.volume_spacing(labels_path),
                           DataLoader.volume_origin(labels_path))
        if spacing is None or origin is None:
            return False
        cells_um = np.asarray([float(v) for v in cells_um])          # (x, y, z)
        sp = np.asarray(spacing)[::-1]                               # (z,y,x) -> (x,y,z)
        org = np.asarray(origin)[::-1]
        raw = df_cells[['raw_x', 'raw_y', 'raw_z']].values.astype(float)
        idx = (raw * cells_um - org) / sp                            # (x, y, z)
        df_cells[['z_orig', 'y_orig', 'x_orig']] = idx[:, [2, 1, 0]]

        drift = np.abs(idx[:, [2, 1, 0]] - df_cells[['z', 'y', 'x']].values).max(axis=1)
        stayed = drift <= 0.5
        if stayed.mean() < 0.2 or (stayed.any() and drift[stayed].max() > 1e-3):
            print(f"⚠️ {source} = {list(cells_um)} does not reproduce the cell table's own "
                  f"resample-space\n   columns for the cells that never moved "
                  f"({100 * stayed.mean():.0f}% within half a voxel, worst "
                  f"{drift[stayed].max() if stayed.any() else float('nan'):.3g}). That voxel "
                  f"size is wrong for this\n   sample, so the cell points are left in the "
                  f"registered geometry.")
            df_cells.drop(columns=['z_orig', 'y_orig', 'x_orig'], inplace=True)
            return False
        print(f"   ↳ cell points: {int((~stayed).sum())} of {len(df_cells)} sit on a fragment "
              f"and follow it back ({source})")
        return True

    RESTORED_LAYER_NAME = "Atlas Regions (fragments moved back)"

    def _restored_layer_default(self, plan_image_path):
        """这一层默认要不要顶上去。

        取决于 Native 视图现在显示的是哪张图：显示的就是 plan 里记的那张原始
        tiff（= 没合拢的那一份）时，能对上碎片的是这一层，默认就用它；显示的是
        pipeline 自己产出的降采样图（已经合拢过）时，对得上的是完整那一层，这一
        层建好但先不点亮。
        """
        native = CONFIG.get('native_image_path')
        if not native or not plan_image_path:
            return False
        try:
            return os.path.realpath(native) == os.path.realpath(plan_image_path)
        except OSError:
            return False

    def load_sample_native_view(self):
        self.viewer.layers.clear()
        # 图层清空后这些引用指向的都是已经被移除的图层，必须一起作废，
        # 否则 perform_search 会往一个不在 viewer 里的图层写数据。
        self.current_cells_df = pd.DataFrame()
        self.current_atlas_labels = None
        self.highlight_atlas = None
        self.highlight_cells = None
        print(f"\n🚀 Loading Native View from: {self.target_dir}")

        paths = DataLoader.resolve_native_paths(self.target_dir)
        resampled_path, mhd_path = paths['img'], paths['labels']
        if paths['pipeline']:
            print(f"   ↳ recognised as {paths['pipeline']} output")
        cell_reg_dir = os.path.join(self.target_dir, 'cell_registration')

        img_path = self._resolve_native_image_path(resampled_path)
        img = DataLoader.open_volume_lazy(img_path)
        if img is not None:
            if img.ndim > 3:
                img = np.squeeze(img)  # ImageJ 超栈常带 (Z,1,Y,X) 这种单元素轴
            if img.ndim != 3:
                print(f"⚠️ Image is not 3D (shape={img.shape}), skipping: {img_path}")
                img = None
        mhd = DataLoader.load_volume(mhd_path, dtype=np.uint32)
        # 使用 cell_registration.csv 中已经算好的 resample 空间坐标 (第4-6列, 0-indexed 3:6)
        df_cells = DataLoader.load_cells_from_registration(cell_reg_dir, self.ontology, coord_start=3)

        # 世界坐标网格 = 降采样图本身：cell_registration.csv 的 "resample space" 列就是按
        # 它算的（ANTs 见 registration_ants/cell_points.py 拿 sample_fine 做
        # physical→index；ClearMap 见 cellMap.py 的 transformation()，sink_shape 固定
        # 用未裁剪的 resampled 形状），标签图则可能处在裁剪后的小网格上，得补回来。
        # 放在旋转之前算 —— 这时所有 shape 都还是文件里的原始轴序。
        grid_shape = DataLoader.volume_shape(resampled_path)
        if grid_shape is None and paths['cropped']:
            # 降采样图被删了（大文件常被清），但 log.txt 里同时记着裁剪前后的形状。
            info = DataLoader.clearmap_crop_info(self.target_dir)
            if info:
                grid_shape = info['full_shape']
                print(f"   ↳ downsampled image is gone; took the full grid {grid_shape} from log.txt")
        if grid_shape is None and mhd is not None and not paths['cropped']:
            grid_shape = mhd.shape
        if grid_shape is None and mhd is not None:
            print("⚠️ Cannot get the uncropped sample grid shape, so there is no way to "
                  "confirm the label volume and the cell points share one grid; showing the "
                  "label volume as-is.")

        if mhd is not None and grid_shape is not None:
            offset = self._native_grid_offset(mhd.shape, grid_shape, "sample-space labels")
            mhd = (DataLoader.pad_to_grid(mhd, offset, grid_shape, "sample-space labels")
                   if offset is not None else None)

        # 碎片复位的样本多一层"配准结果搬回原图几何"。放在旋转之前算：plan 和标签
        # 图都还是文件里的原始轴序，转起来两卷用的是同一个 k。
        restored = (self._build_restored_labels(mhd, mhd_path, paths['pipeline'])
                    if mhd is not None else None)
        # 图谱搬得回去，细胞点就也得搬得回去，否则只是把错位从一边挪到另一边。
        # 补不上第二套坐标时图谱那一层照样给（它本身是对的），只是点不跟着换。
        if restored is not None and not df_cells.empty:
            self._add_original_geometry_coords(df_cells, mhd_path)

        scale = None
        if img is not None:
            ok, scale = self._native_image_placement(img.shape, grid_shape)
            if not ok:
                img = None

        k = CONFIG.get('view_rotate_k', 0)
        if k:
            if img is not None:
                img = DataLoader.rotate_vol(img, k)
                if scale and k % 2:  # rot90 把 y/x 两轴换了位置，scale 也得跟着换
                    scale = (scale[0], scale[2], scale[1])
            if mhd is not None:
                mhd = DataLoader.rotate_vol(mhd, k)
            if restored is not None:
                restored = DataLoader.rotate_vol(restored, k)
            # 细胞点跟着世界坐标网格转，而不是跟着标签图转 —— 以前用的是标签图形状，
            # 标签图缺失时整段跳过，图转了点没转，无声错位。
            if not df_cells.empty and grid_shape is not None:
                df_cells[['z', 'y', 'x']] = DataLoader.rotate_pts(
                    df_cells[['z', 'y', 'x']].values, k, grid_shape)
                # 第二套坐标跟着转同一个 k —— 漏掉它的话，一按开关点就整体转错。
                if 'z_orig' in df_cells.columns:
                    df_cells[['z_orig', 'y_orig', 'x_orig']] = DataLoader.rotate_pts(
                        df_cells[['z_orig', 'y_orig', 'x_orig']].values, k, grid_shape)
            if grid_shape is not None and k % 2:
                grid_shape = (grid_shape[0], grid_shape[2], grid_shape[1])

        if img is not None:
            limits, full_range = DataLoader.estimate_contrast(img)
            img_layer = self.viewer.add_image(img, name="Raw Image", colormap="gray",
                                              blending='additive', scale=scale,
                                              contrast_limits=limits)
            # 显式传 contrast_limits 时 napari 会把 contrast_limits_range 锁成同一对
            # 值，滑条就提不过 95.5 分位了；QC 时经常要拉亮看暗处，所以放开范围。
            img_layer.contrast_limits_range = full_range
            if scale is not None:
                # 3D 纹理每轴上限一般是 2048（本机 llvmpipe 实测就是 2048），原图
                # y/x 都超了，napari 会整卷读进内存再抽稀到上限以内 —— 既看不到全
                # 分辨率，又把懒加载的好处清零。3D 看整体形状请用降采样图。
                print(f"   ↳ the full-resolution image is for 2D plane-by-plane viewing only: "
                      f"{img.shape} has an axis past the 3D texture limit (usually 2048), so "
                      "ndisplay=3 makes napari downsample it -- after reading the whole volume "
                      "into memory.")
        elif img_path:
            print(f"⚠️ Sample image not displayed: {img_path}")
        else:
            print(f"⚠️ No sample image found (resampled.tif or *_fine_*um.nii.gz) in: "
                  f"{self.target_dir}")

        labels_layer = None
        if mhd is not None:
            self.current_atlas_labels = mhd
            # 默认【填充】：一眼看清哪块是哪个脑区、边界围出来的是什么形状，
            # 这是日常查看时想要的。轮廓模式（只画边界、压在高分辨率原图上直接
            # 看边界偏了多少）仍然一键可切，见控制面板里的 cb_outline ——
            # 判断配准精度时切过去。
            labels_layer = self.viewer.add_labels(mhd, name="Atlas Regions", opacity=0.5)
            if restored is not None:
                # 两卷同一张网格、同一套 id，所以配色、highlight 层、hover 取值那
                # 一整套逻辑一个字都不用改，只是换一卷读。
                self.viewer.add_labels(restored, name=self.RESTORED_LAYER_NAME, opacity=0.5)
            self.setup_highlight_layers(mhd.shape)
        else:
            print("⚠️ No sample-space label volume found (or it could not be aligned) "
                  "(ClearMap: volume/result.mhd / ANTs: *_labels_in_sample.nii.gz):\n"
                  "   hover-for-region and the atlas outlines are unavailable. Each cell's "
                  "region is written in\n   cell_registration.csv and does not "
                  "depend on this volume, so the cell points, the region search\n"
                  "   and filtering by region all still work.\n"
                  "   ClearMap writes this file from cellMap.py's transform_annotation_volume(); "
                  "re-run that to get it back.")
            self.setup_highlight_layers(None)

        # 旋转之后再拍下"合拢几何"这一套，两套坐标才在同一个 k 下。
        if 'z_orig' in df_cells.columns:
            df_cells[['z_moved', 'y_moved', 'x_moved']] = df_cells[['z', 'y', 'x']].values

        # 🔥 热图画在哪张网格上：就是细胞点所在的那张（旋转之后的），所以两者
        # 天然对齐。标签图缺失时退回它自己的形状——那时 grid_shape 也来自它。
        self.density_grid_shape = (grid_shape if grid_shape is not None
                                   else (mhd.shape if mhd is not None else None))
        self.density_voxel_um = self._grid_voxel_um([resampled_path, mhd_path], k)

        self.current_cells_df = df_cells
        self._populate_density_classes(df_cells)
        self.render_cells_from_df(df_cells, labels_layer)
        self._apply_grid_layout("Atlas Regions")
        self._apply_region_contour()
        self.setup_flag_layer()
        self._refresh_region_counts()
        # 最后调：它会把当选的那一卷挪到最顶上，得在 _apply_grid_layout 之后。
        self._sync_restored_layer(
            default_on=self._restored_layer_default(self._restored_plan_image))
        self._refresh_density()

    def load_sample_atlas_view(self):
        self.viewer.layers.clear()
        self.current_cells_df = pd.DataFrame()
        self.current_atlas_labels = None
        self.highlight_atlas = None
        self.highlight_cells = None
        print(f"\n🚀 Loading Atlas Space View from: {self.target_dir}")

        atlas_layer = None
        atlas_path = CONFIG['std_atlas_path']
        cell_reg_dir = os.path.join(self.target_dir, 'cell_registration')
        # 使用 cell_registration.csv 中的 atlas 空间坐标 (第7-9列, 0-indexed 6:9)
        df_cells = DataLoader.load_cells_from_registration(cell_reg_dir, self.ontology, coord_start=6)

        k = CONFIG.get('view_rotate_k', 0)

        # ANTs pipeline 额外产出了"样本变形到图谱空间"的灰度图 (<name>_in_atlas.nii.gz)，
        # 跟 Atlas Anatomy 标签图是同一个网格，直接叠加显示，方便肉眼核对配准准不准。
        # ClearMap 原生流程没有这个文件，找不到就跳过，不影响原有功能。
        in_atlas_matches = glob.glob(os.path.join(self.target_dir, '*_in_atlas.nii.gz'))
        in_atlas_shape = None
        if in_atlas_matches:
            img_norm, _ = DataLoader.normalize_image_8bit(in_atlas_matches[0])
            if img_norm is not None:
                if k: img_norm = DataLoader.rotate_vol(img_norm, k)
                in_atlas_shape = img_norm.shape
                self.viewer.add_image(img_norm, name="Sample in Atlas", colormap="gray", blending='additive')

        if os.path.exists(atlas_path):
            data = DataLoader.load_volume(atlas_path, dtype=np.uint32)
            if k:
                orig_shape = data.shape
                data = DataLoader.rotate_vol(data, k)
                if not df_cells.empty:
                    df_cells[['z', 'y', 'x']] = DataLoader.rotate_pts(df_cells[['z', 'y', 'x']].values, k, orig_shape)
            self.current_atlas_labels = data
            atlas_layer = self.viewer.add_labels(self.current_atlas_labels, name="Atlas Anatomy", opacity=0.5)
            self.setup_highlight_layers(self.current_atlas_labels.shape)
        else:
            # 图谱标签图缺失也要能看细胞（细胞的 atlas 空间坐标和脑区名都在 csv 里）。
            print(f"⚠️ No reference atlas label file found, showing the cell points only: {atlas_path}")
            self.setup_highlight_layers(None)

        # 🔥 图谱空间的热图网格 = 图谱标签图本身；图谱文件缺了就退回"样本变形到
        # 图谱空间"那张灰度图（同一张网格）。两个都没有就不画。
        self.density_grid_shape = (self.current_atlas_labels.shape
                                   if self.current_atlas_labels is not None else in_atlas_shape)
        # 图谱 tif 里没有体素尺寸，所以把同网格的 *_in_atlas.nii.gz 也列进候选。
        self.density_voxel_um = self._grid_voxel_um(
            [atlas_path] + (in_atlas_matches[:1] if in_atlas_matches else []), k)

        self.current_cells_df = df_cells
        self._populate_density_classes(df_cells)
        self.render_cells_from_df(df_cells, atlas_layer)
        self._apply_grid_layout("Atlas Anatomy")
        self._apply_region_contour()
        self.setup_flag_layer()
        self._refresh_region_counts()
        # 图谱空间里没有"原图几何"可言（细胞的 atlas 坐标本来就是从合拢后的样本
        # 算出来的），这一层不存在，开关跟着收起来。
        self._sync_restored_layer()
        self._refresh_density()

    # 跟着开关走的图层：脑区标签本身。高亮层（">> Highlight Atlas <<"）故意不跟 ——
    # 它是搜索的结果，永远填充才看得见，轮廓化等于把搜到的东西又藏起来。
    REGION_LAYER_NAMES = ("Atlas Regions", "Atlas Anatomy", RESTORED_LAYER_NAME)

    def _apply_region_contour(self):
        """把"填充/轮廓"开关应用到当前存在的脑区标签层。

        每次切换视图都要重调一次：load_sample_space_view /
        load_sample_atlas_view 会清空并重建图层，新建的 Labels 层是 napari 的
        默认值（contour=0，填充），不会自己记得上次勾了什么。
        """
        width = 1 if getattr(self, 'cb_outline', None) and self.cb_outline.isChecked() else 0
        for name in self.REGION_LAYER_NAMES:
            if name in self.viewer.layers:
                self.viewer.layers[name].contour = width

    def _sync_restored_layer(self, default_on=False):
        """把"碎片搬回原位"这个开关铺到图层上，并且换掉 hover / 点击 / 搜索高亮
        读的那一卷。

        两卷标签图只留一卷可见，而不是叠着看：它们在碎片之外逐体素相同，在碎片
        上一个说"这块在原位"、一个说"这块在合拢后的位置"，同时点亮的话同一块图谱
        会在画面上出现两次，正好是这一层要消除的那种误会。想对着看就在 napari
        的图层列表里手动把另一只眼睛点开 —— 但 hover 回答的仍然是这里选中的那卷。
        """
        has_layer = self.RESTORED_LAYER_NAME in self.viewer.layers
        self.cb_restored.setVisible(has_layer)
        if not has_layer:
            return

        # 默认值只在第一次建出这一层时下，之后归用户的勾选管：切一次视图就把
        # 手动选的状态推翻，比不给默认值还烦。
        if not self._restored_choice_made:
            self._restored_choice_made = True
            self.cb_restored.blockSignals(True)
            self.cb_restored.setChecked(default_on)
            self.cb_restored.blockSignals(False)

        active = self.RESTORED_LAYER_NAME if self.cb_restored.isChecked() else "Atlas Regions"
        for name in ("Atlas Regions", self.RESTORED_LAYER_NAME):
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = (name == active)
        # 让选中的那卷紧挨着另一卷、并且压在它上面，而不是直接顶到图层表最上面：
        # 最上面那格属于 🚩 Flagged Cells（钉的点被 0.5 不透明度的标签层盖住就白钉
        # 了），而这一对整体该在哪由 _apply_grid_layout 决定。napari 的 move 是
        # "按原下标插入、再删掉源"，所以往上挪要 +1。
        other = "Atlas Regions" if active == self.RESTORED_LAYER_NAME else self.RESTORED_LAYER_NAME
        if other in self.viewer.layers:
            i_active = self.viewer.layers.index(active)
            i_other = self.viewer.layers.index(other)
            if i_active < i_other:
                self.viewer.layers.move(i_active, i_other + 1)

        self.current_atlas_labels = self.viewer.layers[active].data
        self.last_hover_val = -1          # 换了卷，上一次的取值不能再拿来去重
        # 细胞点跟着一起走：图谱搬回原位而点还留在合拢后的位置，等于把"碎片上的
        # 细胞去哪了"这个问题从图谱身上挪到了点身上，一点没解决。
        self._apply_cell_geometry(original=self.cb_restored.isChecked())
        self.perform_search()             # 高亮是从 current_atlas_labels 算的，得重算

    def _apply_cell_geometry(self, original):
        """把细胞点摆进两套坐标里的一套：原图几何 / 配准时的合拢几何。

        直接改已有图层的 data，而不是整个重画一遍：一个样本十几个 class、二十万
        个点，重画会把颜色、features（钉细胞要用的 tile/slice 出处）和图层顺序全
        重建一次，而这里要换的只有坐标。每个图层建出来时记下了自己那批点在
        current_cells_df 里的行号（render_cells_from_df 里的 cell_rows），所以换
        的是哪几行不用重新推一遍背景细胞过滤的逻辑。
        """
        df = self.current_cells_df
        if df.empty or 'z_orig' not in df.columns:
            return
        src = ['z_orig', 'y_orig', 'x_orig'] if original else ['z_moved', 'y_moved', 'x_moved']
        df[['z', 'y', 'x']] = df[src].values
        for layer in self.viewer.layers:
            rows = layer.metadata.get('cell_rows')
            if rows is None:
                continue
            layer.data = df.loc[rows, ['z', 'y', 'x']].values
        self._reproject_pins()
        # 热图是从这些坐标算出来的，点搬了它也得跟着重算，否则热团还停在合拢
        # 后的位置，正好是这个开关要消除的那种错位。只在它已经画出来时才重算：
        # 视图加载时这条路径会先于 _refresh_density 跑一次，没这个判断就白算一遍。
        if self.DENSITY_LAYER_NAME in self.viewer.layers:
            self._refresh_density()

    def _reproject_pins(self):
        """钉住的细胞跟着它自己那颗点走。

        flagged_cells 存的 z/y/x 是钉下去那一刻的显示坐标，几何一换就指不到那颗
        细胞了 —— 而每条记录都带着原始像素坐标（raw_x/y/z，导出时回溯 tile 用的
        就是它），拿它去当前的细胞表里查一次就能重新落位。查不到的（细胞表换了、
        或那颗点被背景过滤掉了）保持原样，不去猜。
        """
        df = self.current_cells_df
        matches = [f for f in self.flagged_cells if f['mode'] == self.mode]
        if df.empty or not matches or 'z_orig' not in df.columns:
            return
        lookup = df.set_index(['raw_x', 'raw_y', 'raw_z'])[['z', 'y', 'x']]
        lookup = lookup[~lookup.index.duplicated()]
        for entry in matches:
            try:
                row = lookup.loc[(entry['raw_x'], entry['raw_y'], entry['raw_z'])]
            except KeyError:
                continue
            entry['z'], entry['y'], entry['x'] = (float(row['z']), float(row['y']),
                                                  float(row['x']))
        self.setup_flag_layer()

    def _apply_grid_layout(self, atlas_layer_name):
        # 图谱图层移到最顶层：叠加模式下轮廓要压在原图上面才看得见。
        if atlas_layer_name in self.viewer.layers:
            idx = self.viewer.layers.index(atlas_layer_name)
            self.viewer.layers.move(idx, -1)
        self.viewer.grid.shape = (-1, 3)
        self.viewer.grid.enabled = self.cb_grid.isChecked()

    def on_cell_layer_click(self, event):
        layer = event.source
        if self.viewer.layers.selection.active != layer: return
        if len(layer.selected_data) > 0:
            idx = list(layer.selected_data)[0]
            full_name = layer.features['Region'].iloc[idx]
            self.select_region(layer.features['LabelId'].iloc[idx])

            pt = layer.data[idx]
            self.last_clicked_cell = {
                'sample': self.sample_name,
                'mode': self.mode,
                'class_name': layer.features['Class'].iloc[idx],
                'region': full_name,
                'z': float(pt[0]), 'y': float(pt[1]), 'x': float(pt[2]),
                'raw_x': layer.features['RawX'].iloc[idx],
                'raw_y': layer.features['RawY'].iloc[idx],
                'raw_z': layer.features['RawZ'].iloc[idx],
                'score': layer.features['Score'].iloc[idx],
                'slice_name': layer.features['Slice'].iloc[idx],
                'tile_name': layer.features['Tile'].iloc[idx],
            }
            self.lbl_last_click.setText(self._format_last_click(self.last_clicked_cell))

            layer.selected_data = set()

    # --- 🚩 Flagging: pin suspicious cells, export tile/slice provenance ---
    @staticmethod
    def _fmt(v, nd=1):
        try:
            if v is None or (isinstance(v, float) and np.isnan(v)): return '—'
            if isinstance(v, (int, float, np.floating, np.integer)): return f"{float(v):.{nd}f}"
            return str(v)
        except Exception:
            return '—'

    def _format_last_click(self, c):
        return (f"Region: {c['region']}  |  Class: {c['class_name']}\n"
                f"Tile: {self._fmt(c.get('tile_name'), 0)}   Slice: {self._fmt(c.get('slice_name'), 0)}\n"
                f"Raw XYZ: ({self._fmt(c.get('raw_x'))}, {self._fmt(c.get('raw_y'))}, {self._fmt(c.get('raw_z'))})"
                f"   Score: {self._fmt(c.get('score'), 3)}")

    def setup_flag_layer(self):
        """(Re)create the '🚩 Flagged Cells' points layer for the current
        view mode, restoring any previously-pinned points so flags survive
        switching between Native/Atlas (self.flagged_cells is the durable
        store; this layer is just its visual projection onto the current
        view's coordinate space)."""
        if "🚩 Flagged Cells" in self.viewer.layers:
            self.viewer.layers.remove("🚩 Flagged Cells")
        matches = [f for f in self.flagged_cells if f['mode'] == self.mode]
        pts = np.array([[f['z'], f['y'], f['x']] for f in matches]) if matches else np.empty((0, 3))
        self.flag_layer = self.viewer.add_points(
            pts, ndim=3, name="🚩 Flagged Cells", symbol='star',
            face_color='red', border_color='yellow', border_width=0.1,
            size=self.spin_point_size.value() * 2.2, opacity=0.95
        )

    def pin_last_clicked_cell(self):
        if not self.last_clicked_cell:
            QMessageBox.information(None, "Info", "No cell clicked yet. Click a cell point in "
                                    "the viewer first, then press Pin.")
            return
        entry = dict(self.last_clicked_cell)
        entry['pinned_at'] = pd.Timestamp.now().isoformat(timespec='seconds')
        self.flagged_cells.append(entry)
        if self.flag_layer is not None:
            pt = np.array([[entry['z'], entry['y'], entry['x']]])
            self.flag_layer.data = np.vstack([self.flag_layer.data, pt]) if len(self.flag_layer.data) else pt
        self.lbl_flag_count.setText(f"🚩 {len(self.flagged_cells)} cells flagged")

    def export_flagged_cells(self):
        if not self.flagged_cells:
            QMessageBox.information(None, "Info", "No cells flagged yet.")
            return
        path, _ = QFileDialog.getSaveFileName(None, "Export Flagged Cells", "flagged_cells.csv", "CSV Files (*.csv)")
        if not path: return
        cols = ['sample', 'mode', 'class_name', 'region', 'tile_name', 'slice_name',
                'raw_x', 'raw_y', 'raw_z', 'z', 'y', 'x', 'score', 'pinned_at']
        pd.DataFrame(self.flagged_cells)[cols].to_csv(path, index=False)
        QMessageBox.information(None, "Exported",
                                f"Exported {len(self.flagged_cells)} flagged cells -> {path}")

    def clear_flagged_cells(self):
        if not self.flagged_cells: return
        reply = QMessageBox.question(None, "Confirm",
                                     f"Clear all {len(self.flagged_cells)} flags? "
                                     f"This cannot be undone.",
                                     QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes: return
        self.flagged_cells = []
        if self.flag_layer is not None:
            self.flag_layer.data = np.empty((0, 3))
        self.lbl_flag_count.setText("🚩 0 cells flagged")

    def export_highlighted_cells(self):
        """Bulk export every cell currently highlighted by the region tree --
        for when an entire anomalous region/cluster needs its source
        tiles/slices pulled, not just one outlier cell."""
        df = self.last_highlighted_df
        if df is None or df.empty:
            QMessageBox.information(None, "Info", "No highlighted cells to export. Select "
                                    "a region in the Region tree first (and switch on the Cell: layers you want).")
            return
        path, _ = QFileDialog.getSaveFileName(None, "Export Highlighted Cells", "highlighted_cells.csv", "CSV Files (*.csv)")
        if not path: return
        export_df = df.copy()
        export_df['sample'] = self.sample_name
        cols = ['sample', 'class_name', 'region', 'mapped_id', 'tile_name', 'slice_name',
                'raw_x', 'raw_y', 'raw_z', 'z', 'y', 'x', 'score']
        cols = [c for c in cols if c in export_df.columns]
        export_df[cols].to_csv(path, index=False)
        QMessageBox.information(None, "Exported", f"Exported {len(export_df)} cells -> {path}")

    def setup_callbacks(self):
        @self.viewer.mouse_move_callbacks.append
        def on_mouse_move(viewer, event):
            if self.current_atlas_labels is None:
                self._hover_show(None)
                return
            cursor = viewer.cursor.position
            if len(cursor) != 3:
                return
            c = [int(round(v)) for v in cursor]
            shape = self.current_atlas_labels.shape
            if not all(0 <= c[i] < shape[i] for i in range(3)):
                self._hover_show(None)
                return
            self._hover_show(self.current_atlas_labels[c[0], c[1], c[2]])

        @self.viewer.mouse_drag_callbacks.append
        def on_click(viewer, event):
            active_layer = viewer.layers.selection.active
            if event.type != 'mouse_press' or self.current_atlas_labels is None: return
            if active_layer is not None and active_layer.mode == 'pan_zoom': return
            
            c = np.round(viewer.cursor.position).astype(int)
            shape = self.current_atlas_labels.shape
            if not all(0 <= c[i] < shape[i] for i in range(3)): return
            
            rid = self.current_atlas_labels[c[0], c[1], c[2]]
            if rid > 0: 
                name = self.ontology.get_name(rid)
                print(f"\n📍 Clicked Region: {name} (ID: {rid})")
                for line in self.ontology.get_lineage_lines(rid):
                    print(f"   {line}")

                self.select_region(rid)

    def _add_panel(self, widget, name, stretch=True):
        """右侧一个 dock：可缩窄、起始宽度统一。"""
        try:
            added = self.viewer.window.add_dock_widget(
                widget, area='right', name=name, add_vertical_stretch=stretch)
        except TypeError:   # 老版本 napari 没有 add_vertical_stretch
            added = self.viewer.window.add_dock_widget(widget, area='right', name=name)
        ontology_tree_ui.set_dock_width(added, PANEL_START_WIDTH_PX)
        return added

    @staticmethod
    def _hline(layout):
        layout.addSpacing(5)
        line = QFrame(); line.setFrameShape(QFrame.HLine)
        layout.addWidget(line)
        layout.addSpacing(5)

    def setup_ui(self):
        """右侧面板 + 底部脑区条（默认显隐见 _apply_default_dock_layout）：

          0. Region tree        —— ontology 树：过滤搜索 / 直接展开浏览、高亮、导出
          1. Workspace          —— 视图切换、显示选项
          2. Density & Flags    —— 细胞密度热图、可疑细胞标记
          3. Video Export       —— 滑块扫一遍录成视频
          底部 Region under cursor —— 鼠标下的脑区 + 上级链，涂成该脑区的颜色

        细胞类别不再单列勾选框：每个类别本来就是一个 'Cell: ...' 图层，直接在
        napari 图层列表里开关（见 on_cell_layer_visible）。
        """
        # napari 自己的 layer controls 缩到一半就不肯再缩了（QStackedWidget 的
        # minimumSizeHint 就是最高的那一页控件表单），左侧其他面板等于被它吃掉
        # 一大截高度还要不回来。包进滚动区并给个显式下限，拖到多矮都行，装不下
        # 的行改成滚动而不是被裁掉。
        ontology_tree_ui.free_layer_controls_height(self.viewer)
        self._setup_region_tree_panel()
        self._setup_workspace_panel()
        density_dock = self._setup_density_flag_panel()
        video_dock = self._setup_video_panel()
        self._setup_hover_bar()
        self._apply_default_dock_layout([density_dock, video_dock])

    def _apply_default_dock_layout(self, hidden_docks):
        """打开时的默认布局：
          左侧 —— napari 自己的 layer list + layer controls（原样上下叠）；
          右侧 —— Region tree 和 Workspace 叠成标签页，Workspace 在前；
          底部 —— Region under cursor 脑区条，默认打开；
          其余面板（Density & Flags、Video Export）先关掉，
          要用时从菜单 Window 里重新勾出来。"""
        ontology_tree_ui.tabify(self.viewer, [self.region_tree_dock, self.workspace_dock],
                                current=self.workspace_dock)
        for dock in hidden_docks:
            if dock is not None:
                dock.hide()

    # ---------- 1. Workspace ----------

    def _setup_workspace_panel(self):
        dock = QWidget()
        # 起始宽度用 set_dock_width 给，而不是 setMaximumWidth —— 上限会让面板
        # 永远拖不宽（脑区名一长就只能看开头几个字）。
        ontology_tree_ui.shrinkable(dock)
        layout = QVBoxLayout(dock)

        layout.addWidget(QLabel("<b>🗂 Workspace Mode:</b>"))
        self.combo_sample = QComboBox()
        self.combo_sample.addItem(f"🐭 [Native] {self.sample_name}")
        self.combo_sample.addItem(f"📍 [Atlas ] {self.sample_name}")
        self.combo_sample.currentTextChanged.connect(self.on_mode_change)
        layout.addWidget(self.combo_sample)

        # 叠加 = 图谱轮廓压在（高分辨率的）原图上，一眼看出边界偏没偏；
        # 并排 = 每个图层各占一格、相机联动，适合对着看整体形状。
        self.cb_grid = QCheckBox("Grid side-by-side (unchecked = overlay)")
        self.cb_grid.setChecked(not CONFIG.get('native_image_path'))
        self.cb_grid.stateChanged.connect(
            lambda state: setattr(self.viewer.grid, 'enabled', state == Qt.Checked))
        layout.addWidget(self.cb_grid)

        # 填充 = 看清哪块是哪个脑区（默认）；轮廓 = 只画边界，压在高分辨率原图上
        # 直接看边界偏了多少，判断配准精度时用。
        self.cb_outline = QCheckBox("Region outline only (unchecked = filled)")
        self.cb_outline.setChecked(False)
        self.cb_outline.stateChanged.connect(lambda _state: self._apply_region_contour())
        layout.addWidget(self.cb_outline)

        # 只有带 reposition plan 的样本才看得到这个开关（_sync_restored_layer 负责显隐）。
        self.cb_restored = QCheckBox("Fragments moved back (matches the original stack)")
        self.cb_restored.setToolTip(
            "The registration ran on a stack whose split-off fragments had been swung "
            "shut, so its label volume describes the closed brain. Tick this to read it "
            "back on the geometry the raw stack actually has: each fragment's regions go "
            "where the fragment really sits and the socket it was folded into is left "
            "empty. Hover, click and the region search all follow whichever volume is "
            "showing.")
        self.cb_restored.setVisible(False)
        self.cb_restored.stateChanged.connect(lambda _state: self._sync_restored_layer())
        layout.addWidget(self.cb_restored)

        # 背景细胞 = warp 后落在图谱外的细胞（mapped_id=0）。它们分散在各个类别
        # 图层里，没法靠图层开关单独控制，所以保留这一个勾选框。
        self.cb_show_bg = QCheckBox("Show background cells (outside the atlas)")
        self.cb_show_bg.setChecked(bool(CONFIG.get('show_background_cells', True)))
        self.cb_show_bg.stateChanged.connect(self.on_bg_toggle)
        layout.addWidget(self.cb_show_bg)

        h_size = QHBoxLayout()
        h_size.addWidget(QLabel("Cell size:"))
        self.spin_point_size = QDoubleSpinBox()
        self.spin_point_size.setRange(0.1, 50.0)
        self.spin_point_size.setValue(5.0)
        self.spin_point_size.setSingleStep(1.0)
        self.spin_point_size.valueChanged.connect(self.on_point_size_change)
        h_size.addWidget(self.spin_point_size, 1)
        layout.addLayout(h_size)

        hint = QLabel("Cell classes: toggle the 'Cell: …' layers in the layer list.")
        hint.setStyleSheet("color: #888; font-size: 11px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.workspace_dock = self._add_panel(dock, "Workspace")

    # ---------- 🌳 Region tree（右侧，和 Workspace 叠成标签页） ----------

    def _setup_region_tree_panel(self):
        """左侧整列给脑区树，和 atlas_view 的 Region selection 同一套控件
        （ontology_tree_ui.populate_ontology_tree + atlas_reference.visible_tree_ids）。

        两种用法：
          - 在上面的框里打字过滤：名字 / 缩写 / id 都能搜，空格分开的每个词都要
            出现（顺序随意），命中节点的祖先链一起留着，所以深层的也点得到；
          - 不打字，直接一层层展开树自己找。
        选中节点 = 它和全部后代一起高亮（图谱 + 细胞）；Ctrl/Shift 多选取并集。

        跟 napari 自己的 layer controls 叠成标签页而不是上下挤：树有 2-12 层深，
        只分到半列高度的话大半都得滚动才看得到；layer list（开关 Cell: 图层要
        常用）不动。
        """
        dock = QWidget()
        ontology_tree_ui.shrinkable(dock)
        layout = QVBoxLayout(dock)

        caption = QLabel("Type to filter by name / acronym / id (words in any order), or "
                         "expand the tree and browse. Selecting a node highlights it and every "
                         "region under it; Ctrl/Shift-click to select several.")
        caption.setWordWrap(True)
        caption.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(ontology_tree_ui.shrinkable(caption))

        self.input_region_filter = ontology_tree_ui.shrinkable(QLineEdit())
        self.input_region_filter.setPlaceholderText("Filter regions: name / acronym / id ...")
        self.input_region_filter.setClearButtonEnabled(True)
        layout.addWidget(self.input_region_filter)

        self.cb_region_present_only = ontology_tree_ui.shrinkable(
            QCheckBox("Only regions present in this view (voxels or cells)"))
        self.cb_region_present_only.setChecked(True)
        layout.addWidget(self.cb_region_present_only)

        tree = QTreeWidget()
        tree.setHeaderLabels(["Region", "Voxels", "id", "Cells"])
        tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        tree.setMinimumHeight(300)
        ontology_tree_ui.shrinkable(tree)
        # 先当成"全都有体素"建树（不置灰），真实计数等视图加载完由
        # _refresh_region_counts 填，那时才知道哪些是空的。
        self.region_items = ontology_tree_ui.populate_ontology_tree(
            tree, self.ontology.structures, {sid: 1 for sid in self.ontology.structures})
        # 顶层只有一个 root 时展开一级，打开就能看到大分区而不是孤零零一个 root。
        for i in range(tree.topLevelItemCount()):
            tree.topLevelItem(i).setExpanded(True)
        tree.resizeColumnToContents(0)
        tree.header().setStretchLastSection(False)
        tree.setColumnWidth(0, min(tree.columnWidth(0), REGION_NAME_COLUMN_WIDTH_PX))
        self.region_tree = tree
        layout.addWidget(tree, 1)

        self.lbl_region_status = QLabel()
        self.lbl_region_status.setTextFormat(Qt.RichText)
        layout.addWidget(ontology_tree_ui.shrinkable(
            ontology_tree_ui.scrollable(self.lbl_region_status, 48)))

        h_btns = QHBoxLayout()
        btn_jump = QPushButton("🎯 Jump to selection")
        btn_clear = QPushButton("Clear")
        btn_jump.clicked.connect(self.jump_to_selection)
        btn_clear.clicked.connect(tree.clearSelection)
        h_btns.addWidget(btn_jump, 1)
        h_btns.addWidget(btn_clear)
        layout.addLayout(h_btns)

        btn_export_highlight = QPushButton("📤 Export Highlighted Cells (tile/slice)")
        btn_export_highlight.clicked.connect(self.export_highlighted_cells)
        layout.addWidget(btn_export_highlight)

        self.input_region_filter.textChanged.connect(lambda _t: self._refresh_region_filter())
        self.cb_region_present_only.toggled.connect(lambda _c: self._refresh_region_filter())
        tree.itemSelectionChanged.connect(self._on_region_tree_selection)

        added = self.viewer.window.add_dock_widget(dock, area='right', name="Region tree")
        ontology_tree_ui.set_dock_width(added, REGION_DOCK_START_WIDTH_PX)
        self.region_tree_dock = added
        self._set_region_status("Nothing selected. Pick a region in the tree (Ctrl/Shift-click "
                                "for several) or click one in the image.")

    # ---------- 2. Density & Flags ----------

    def _setup_density_flag_panel(self):
        dock = QWidget()
        ontology_tree_ui.shrinkable(dock)
        layout = QVBoxLayout(dock)

        # 🔥 密度热图：细胞点回答"这颗细胞在哪"，热图回答"哪一片细胞多"。两个视图
        # 都能开，画的都是当前视图那套坐标，所以热团和点永远对得上。
        layout.addWidget(QLabel("<b>🔥 Cell Density Heat Map:</b>"))
        self.cb_density = QCheckBox("Show density (Gaussian-blurred cell counts)")
        self.cb_density.setChecked(bool(CONFIG.get('density_on', False)))
        self.cb_density.setToolTip(
            "Cell counts binned onto the display grid and blurred with a Gaussian, in "
            "cells/mm³. Voxel-wise, so there is no ontology level to pick and no region "
            "boundary involved -- this is NOT the per-region Density in the group stats "
            "tables. The blur spreads counts past the edge of the tissue, so read it for "
            "where the cells are dense, not for an absolute number at the border.")
        self.cb_density.stateChanged.connect(lambda _state: self._refresh_density())
        layout.addWidget(self.cb_density)

        h_dens_cls = QHBoxLayout()
        h_dens_cls.addWidget(QLabel("Cells:"))
        self.combo_density_class = QComboBox()
        self.combo_density_class.setToolTip(
            "Which cells go into the heat map. Independent of which 'Cell:' point layers "
            "are switched on in the layer list.")
        self.combo_density_class.addItem("All classes", ("all", None))
        self.combo_density_class.currentIndexChanged.connect(lambda _i: self._refresh_density())
        h_dens_cls.addWidget(self.combo_density_class, 1)
        layout.addLayout(h_dens_cls)

        h_sigma = QHBoxLayout()
        h_sigma.addWidget(QLabel("Blur σ (µm):"))
        self.spin_density_sigma = QDoubleSpinBox()
        self.spin_density_sigma.setRange(0.0, 2000.0)
        self.spin_density_sigma.setSingleStep(25.0)
        self.spin_density_sigma.setDecimals(0)
        # 100 µm = 20 µm 网格上的 5 个体素：足以把离散的点糊成连续的云，又不至于
        # 把皮层各层（每层约 100~200 µm）抹成一片。
        self.spin_density_sigma.setValue(float(CONFIG.get('density_sigma_um', 100.0)))
        self.spin_density_sigma.setToolTip(
            "Standard deviation of the Gaussian, in microns. Converted to voxels per axis "
            "with this grid's voxel size, so an anisotropic grid still gets an isotropic "
            "blur in real space. 0 = raw counts, no blur.")
        self.spin_density_sigma.valueChanged.connect(lambda _v: self._refresh_density())
        h_sigma.addWidget(self.spin_density_sigma, 1)
        layout.addLayout(h_sigma)

        self.lbl_density = QLabel("")
        self.lbl_density.setStyleSheet("color: #888; font-size: 11px;")
        self.lbl_density.setWordWrap(True)
        layout.addWidget(self.lbl_density)

        self._hline(layout)

        layout.addWidget(QLabel("<b>🚩 Flag Suspicious Cell:</b> click a cell point, then Pin"))
        self.lbl_last_click = QLabel("No cell clicked yet")
        self.lbl_last_click.setStyleSheet("color: #888; font-size: 11px;")
        self.lbl_last_click.setWordWrap(True)
        layout.addWidget(self.lbl_last_click)

        h_flag_btns = QHBoxLayout()
        btn_pin = QPushButton("📌 Pin"); btn_export_flags = QPushButton("💾 Export"); btn_clear_flags = QPushButton("🗑 Clear")
        btn_pin.clicked.connect(self.pin_last_clicked_cell)
        btn_export_flags.clicked.connect(self.export_flagged_cells)
        btn_clear_flags.clicked.connect(self.clear_flagged_cells)
        h_flag_btns.addWidget(btn_pin); h_flag_btns.addWidget(btn_export_flags); h_flag_btns.addWidget(btn_clear_flags)
        layout.addLayout(h_flag_btns)

        self.lbl_flag_count = QLabel("🚩 0 cells flagged")
        self.lbl_flag_count.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(self.lbl_flag_count)

        return self._add_panel(dock, "Density & Flags")

    # ---------- 3. Video Export ----------

    def _setup_video_panel(self):
        dock = QWidget()
        ontology_tree_ui.shrinkable(dock)
        layout = QVBoxLayout(dock)

        # 🎬 导出视频：把滑块（当前层级轴）从起点扫到终点，每一步截一帧画布。
        layout.addWidget(QLabel("<b>🎬 Export Slider Video:</b>"))
        h_vid_range = QHBoxLayout()
        self.spin_video_start = QSpinBox()
        self.spin_video_end = QSpinBox()
        for label, spin in (("From:", self.spin_video_start), ("To:", self.spin_video_end)):
            spin.setRange(0, 0)
            btn_cur = QPushButton("●")
            btn_cur.setFixedWidth(26)
            btn_cur.setToolTip("Use the slider's current position")
            btn_cur.clicked.connect(lambda _c=False, s=spin: s.setValue(self._slider_step()))
            h_vid_range.addWidget(QLabel(label))
            h_vid_range.addWidget(spin, 1)
            h_vid_range.addWidget(btn_cur)
        layout.addLayout(h_vid_range)
        self.viewer.dims.events.range.connect(lambda _e: self._sync_video_range())
        self._sync_video_range()

        h_vid_fps = QHBoxLayout()
        h_vid_fps.addWidget(QLabel("FPS:"))
        self.spin_video_fps = QSpinBox()
        self.spin_video_fps.setRange(1, 120)
        self.spin_video_fps.setValue(int(CONFIG.get('video_fps', 15)))
        h_vid_fps.addWidget(self.spin_video_fps, 1)
        btn_video = QPushButton("🎬 Export")
        btn_video.setToolTip("Sweep the slider from From to To (From > To plays backwards) "
                             "and save what the canvas shows as .mp4 or .gif.")
        btn_video.clicked.connect(self.export_slider_video)
        h_vid_fps.addWidget(btn_video, 1)
        layout.addLayout(h_vid_fps)
        self.btn_video = btn_video

        return self._add_panel(dock, "Video Export")

    # ---------- 底部脑区条 ----------

    def _active_region_layer(self):
        """hover 正在读的那一层标签图（它的 data 就是 current_atlas_labels）。"""
        for name in self.REGION_LAYER_NAMES:
            if name in self.viewer.layers and \
                    self.viewer.layers[name].data is self.current_atlas_labels:
                return self.viewer.layers[name]
        return None

    def _setup_hover_bar(self):
        """底部整宽的一条：鼠标下的脑区 + 全部上级（太长就折叠最浅的几层，最深的
        几层总保留），整条涂成该脑区在标签图层里的颜色。和 atlas_view 是同一个
        控件（shared/hover_bar.py），拖高这条字就跟着变大。"""
        def colour_of(_structure_id):
            # 用标签图里实际读到的数值去问图层要颜色：float32 舍入过的 id 在
            # colormap 里登记的是舍入后的那个数。
            layer = self._active_region_layer()
            raw = self._hover_raw
            try:
                rgba = layer.get_color(raw) if layer is not None and raw else None
            except Exception:
                rgba = None
            if rgba is None:
                return list(self._fallback_region_color(raw or 0))
            return list(rgba)

        self._hover_raw = 0
        self.hover = hover_bar.add_hover_bar(
            self.viewer, self.ontology.structures, colour_of,
            resting="Hover over the image to read the region under the cursor.")

    def _hover_show(self, raw_value):
        """raw_value = 标签图里读到的数值；None = 鼠标不在卷内。"""
        if raw_value is None:
            self.hover.show(None)
            return
        raw = int(raw_value)
        if raw == self.last_hover_val:
            return
        self.last_hover_val = raw
        self._hover_raw = raw
        if raw <= 0:
            self.hover.show(0)
            return
        # float32 舍入过的值换回真实 id；多解时在链尾标明是近似。
        rid, ambiguous = self.ontology.resolve_label_value(raw)
        extra = ("≈ float32-rounded id, first match",) if ambiguous else ()
        self.hover.show(rid if rid is not None else raw, extra)

    # ================= 🎬 滑块视频导出 =================

    def _slider_axis(self):
        """被滑块控制的那根轴 = 当前显示顺序里第一根（2D 显示时就是 z）。"""
        return list(self.viewer.dims.order)[0]

    def _slider_step(self):
        return int(self.viewer.dims.current_step[self._slider_axis()])

    def _sync_video_range(self):
        """图层换了（切视图）滑块长度会变，起止框的上限跟着走，并把越界的值夹回来。"""
        n = int(self.viewer.dims.nsteps[self._slider_axis()])
        last = max(n - 1, 0)
        first_fill = self.spin_video_end.maximum() == 0 and self.spin_video_end.value() == 0
        for spin in (self.spin_video_start, self.spin_video_end):
            spin.setRange(0, last)
        if first_fill:
            self.spin_video_end.setValue(last)

    def export_slider_video(self):
        start, end = self.spin_video_start.value(), self.spin_video_end.value()
        fps = self.spin_video_fps.value()
        step = 1 if end >= start else -1
        steps = list(range(start, end + step, step))

        default = f"{self.sample_name}_{start}-{end}_{fps}fps.mp4"
        path, chosen = QFileDialog.getSaveFileName(
            None, "Save slider video", os.path.join(self.target_dir, default),
            "MP4 video (*.mp4);;GIF (*.gif)")
        if not path:
            return
        # 对话框不一定会补扩展名；没有 .mp4/.gif imageio 会按别的格式（如 tiff）
        # 去写，然后 fps 参数报错。按选中的过滤器补上。
        if not path.lower().endswith(('.mp4', '.gif')):
            path += '.gif' if 'GIF' in chosen else '.mp4'

        axis = self._slider_axis()
        original = self._slider_step()
        self.btn_video.setEnabled(False)
        is_gif = path.lower().endswith('.gif')
        writer = None
        via_imageio = is_gif
        try:
            for i, s in enumerate(steps, 1):
                self.viewer.dims.set_current_step(axis, s)
                frame = self.viewer.screenshot(canvas_only=True, flash=False)
                # H.264 要求宽高为偶数；只裁掉多出来的一行/列。
                frame = np.ascontiguousarray(
                    frame[:frame.shape[0] // 2 * 2, :frame.shape[1] // 2 * 2, :3])
                if writer is None:
                    writer, via_imageio = self._open_video_writer(path, fps, frame.shape, is_gif)
                if via_imageio:
                    writer.append_data(frame)
                else:
                    writer.write(frame[:, :, ::-1])  # cv2 要 BGR
                self.btn_video.setText(f"{i}/{len(steps)}")
                QApplication.processEvents()
        except Exception as e:
            QMessageBox.warning(None, "Export video", f"Export failed:\n{e}")
        else:
            print(f"🎬 Saved {len(steps)} frames @ {fps} fps (slider {start} → {end}): {path}")
        finally:
            if writer is not None:
                writer.close() if via_imageio else writer.release()
            self.viewer.dims.set_current_step(axis, original)
            self.btn_video.setText("🎬 Export")
            self.btn_video.setEnabled(True)

    @staticmethod
    def _open_video_writer(path, fps, shape, is_gif):
        """返回 (writer, 是不是 imageio 写入器)。

        gif 走 imageio（显式指定 GIF 格式，不让它按插件优先级乱选成 tiff）；
        mp4 优先 cv2，没装 cv2 就走 imageio 的 FFMPEG 插件（需要 imageio-ffmpeg）。
        """
        import imageio
        if is_gif:
            return imageio.get_writer(path, format='GIF', fps=fps), True
        try:
            import cv2
        except ImportError:
            try:
                return imageio.get_writer(path, format='FFMPEG', fps=fps), True
            except Exception as e:
                raise RuntimeError(
                    "Writing .mp4 needs either opencv or imageio-ffmpeg in the viewer's "
                    "environment:\n    pip install imageio-ffmpeg\n(or save as .gif)\n\n"
                    f"{e}") from e
        h, w = shape[:2]
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"cv2 could not open {path} for writing")
        return writer, False

    def on_point_size_change(self, val):
        for layer in self.viewer.layers:
            if layer.name.startswith("Cell:") or layer.name == ">> Highlight Cells <<":
                layer.size = val
            elif layer.name == "🚩 Flagged Cells":
                layer.size = val * 2.2

    def on_mode_change(self, text):
        if not text: return
        if "[Native]" in text:
            self.mode = "Native"
            self.load_sample_native_view()
        elif "[Atlas ]" in text:
            self.mode = "Atlas_Sample"
            self.load_sample_atlas_view()
    
    def on_cell_layer_visible(self, name, visible):
        """napari 图层列表里点了某个 Cell: 图层的眼睛：记下来，并让搜索高亮跟上。"""
        if self.cell_visible.get(name) == bool(visible):
            return
        self.cell_visible[name] = bool(visible)
        self.perform_search()

    def on_bg_toggle(self, state):
        """当勾选/取消背景细胞显示时触发，重新渲染细胞图层"""
        # 1. 移除旧的细胞图层
        layers_to_remove = [layer.name for layer in self.viewer.layers if layer.name.startswith("Cell:")]
        for name in layers_to_remove:
            self.viewer.layers.remove(name)
            
        # 2. 找到当前的 Atlas 标签图层（用于赋予对应的脑区颜色）
        labels_layer = None
        for layer in self.viewer.layers:
            if layer.name in ["Atlas Regions", "Atlas Anatomy"]:
                labels_layer = layer
                break
                
        # 3. 根据当前设置重新渲染并恢复搜索高亮
        self.render_cells_from_df(self.current_cells_df, labels_layer)
        self.perform_search()
        # 背景细胞进不进热图跟着同一个开关，见 _density_points。
        self._refresh_density()

def main():
    parser = argparse.ArgumentParser(
        description="napari QC viewer for one registered sample "
                    "(sample/atlas views + cell points + region search)")
    local_config.add_config_arg(parser, "single_sample")
    args = parser.parse_args()

    # 就地更新，而不是重新绑定：MainController 的方法里直接引用模块级 CONFIG，
    # 换成新 dict 的话那些引用还指着旧的空 dict。
    CONFIG.update(local_config.load_config(
        "single_sample", cli_path=args.config, required=_REQUIRED_KEYS))

    viewer = napari.Viewer(title="Spatial Explorer (Single Workspace)")
    controller = MainController(viewer)  # noqa: F841 -- 必须留个引用，否则 Qt 面板会被 GC 掉
    napari.run()


if __name__ == "__main__":
    main()