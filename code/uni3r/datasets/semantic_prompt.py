"""ScanNet v2 semantic-label constants and prompt builders.

ScanNet v2 的逐像素标签来自 ``scannetv2-labels.zip`` 里的 ``label-filt/``
PNG,像素值是 ``scannetv2-labels.combined.tsv`` 的 ``id`` 列(0 = 未标注)。
本模块提供:

* 20 类名(按官方 ``VALID_CLASS_IDS`` 的 nyu40id 顺序)与离散色板(tab20)。
* ``id -> nyu40id`` 的规范对照表(tsv 缺失时的回退)。
* 从 tsv / 对照表构建 ``像素id -> 20类索引`` 的映射。
* 语义文本 prompt 与色板串的构造(Phase 2 时 Wan 直接生成 SegRGB,按
  ``color_to_label`` 反解码为类索引)。

真实数据(需 ScanNet 许可)就位后,loader 优先读用户放置的 tsv;tsv 缺失时
用这里的规范表(与官方 tsv 内容一致),保证合成验证与真实数据自洽。
"""

import os

# --------------------------------------------------------------------------- #
# ScanNet v2 20 类语义标注(官方 VALID_CLASS_IDS 顺序)
# --------------------------------------------------------------------------- #
# 官方 2D/3D 语义评测用这 20 个 nyu40id 作为有效类别;像素标签先映射到 nyu40id,
# 命中列表则为 20 类之一,否则视为未标注。
VALID_CLASS_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                   14, 16, 24, 28, 33, 34, 36, 39]

SCANNET20_NAMES = [
    'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
    'window', 'bookshelf', 'picture', 'counter', 'desk', 'curtain',
    'refrigerator', 'shower curtain', 'toilet', 'sink', 'bathtub',
    'otherfurniture',
]
assert len(SCANNET20_NAMES) == 20

# matplotlib tab20 离散色板(0-255 RGB),类间可区分、可直接反查。
SCANNET20_COLORS = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
    (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
    (188, 189, 34), (23, 190, 207), (174, 199, 232), (255, 187, 120),
    (152, 223, 138), (255, 152, 150), (197, 176, 213), (196, 156, 148),
    (247, 182, 210), (199, 199, 199), (219, 219, 141), (158, 218, 229),
]
assert len(SCANNET20_COLORS) == 20

# 像素 id -> nyu40id 规范对照表(scannetv2-labels.combined.tsv 的 id/nyu40id 列)。
# id 1..20 = 20 个 ScanNet 类;id 21..40 = 非 20 类的其余 NYU40 类。
# 真实数据优先解析用户提供的 tsv;此表仅作回退,内容与官方 tsv 一致。
SCANNET_ID_TO_NYU40ID = {
    0: 0,
    1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10,
    11: 11, 12: 12, 13: 14, 14: 16, 15: 24, 16: 28, 17: 33, 18: 34,
    19: 36, 20: 39,
    21: 13, 22: 15, 23: 17, 24: 18, 25: 19, 26: 20, 27: 21, 28: 22,
    29: 23, 30: 25, 31: 26, 32: 27, 33: 29, 34: 30, 35: 31, 36: 32,
    37: 35, 38: 37, 39: 38, 40: 40,
}


def build_id_to_class(label_table=None):
    """返回 {像素id: 20类索引},其中 0=未标注,1..20=SCANNET20_NAMES 索引。

    ``label_table`` 为 ``scannetv2-labels.combined.tsv`` 路径(可选)。存在则
    用 tsv 的 ``id -> nyu40id`` 映射覆盖规范表;缺失用 :data:`SCANNET_ID_TO_NYU40ID`。
    """
    id_to_nyu40id = dict(SCANNET_ID_TO_NYU40ID)
    if label_table and os.path.isfile(label_table):
        with open(label_table, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('id'):
                    continue
                parts = [p for p in line.split('\t') if p]
                if len(parts) < 5:
                    continue
                try:
                    pix_id = int(parts[0])
                    nyu40id = int(parts[4])
                except ValueError:
                    continue
                id_to_nyu40id[pix_id] = nyu40id

    class_of = {0: 0}
    for pix_id, nyu40id in id_to_nyu40id.items():
        if nyu40id in VALID_CLASS_IDS:
            class_of[pix_id] = VALID_CLASS_IDS.index(nyu40id) + 1
        else:
            class_of[pix_id] = 0
    return class_of


def map_labels_to_classes(labels, id_to_class):
    """把 label-filt 像素值(id 编码)映射为 0..20 的类索引(uint8)。"""
    import numpy as np
    labels = np.asarray(labels)
    out = np.zeros_like(labels, dtype=np.uint8)
    max_id = max(id_to_class)
    for pix_id, cls in id_to_class.items():
        if cls:
            out[labels == pix_id] = cls
    # 任何超出对照表的值(异常编码)一律视为未标注
    out[labels > max_id] = 0
    return out


def build_class_prompt(class_names):
    """把一帧内出现的类名拼成文本条件。

    示例: "A ScanNet indoor scene containing wall, floor, table."
    """
    names = [n.replace(' ', '_') for n in class_names]
    if not names:
        return "A ScanNet indoor scene with no labeled objects."
    return "A ScanNet indoor scene containing " + ", ".join(names) + "."


def build_color_map_str(names=SCANNET20_NAMES, colors=SCANNET20_COLORS):
    """序列化色板映射(类索引 -> 名 -> #RGB),供反解码端重建色板。"""
    entries = ["0:unannotated:#000000"]
    for i, (name, rgb) in enumerate(zip(names, colors), start=1):
        entries.append(f"{i}:{name}:#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}")
    return ";".join(entries)


SCANNET20_COLOR_STR = build_color_map_str()


def color_to_label(rgb):
    """Vision Banana 式反解码:SegRGB -> 类索引(精确 RGB 匹配)。

    给定 (H, W, 3) 的 RGB 可视化(由 :data:`SCANNET20_COLORS` 上色),按
    颜色精确匹配回 0..20 类索引;色板外像素归 0。Path B 起改用
    :func:`segrgb_to_labelmap`(最近色 + void 阈值,容忍 VAE 有损重建)。
    """
    import numpy as np
    rgb = np.asarray(rgb)
    h, w, c = rgb.shape
    color_to_class = {(0, 0, 0): 0}
    for i, color in enumerate(SCANNET20_COLORS, start=1):
        color_to_class[color] = i
    flat = rgb.reshape(-1, 3)
    out = np.zeros(h * w, dtype=np.uint8)
    for color, cls in color_to_class.items():
        out[(flat == color).all(axis=1)] = cls
    return out.reshape(h, w)


# --------------------------------------------------------------------------- #
# SegRGB 反解码(Path B:Wan 生成 SegRGB,最近色 + void 阈值 -> 类索引)
# --------------------------------------------------------------------------- #
# void 判定:最近 SCANNET20 色的距离 > void_dist、或像素本身接近黑(距黑
# < black_dist)判为未标注(class 0)。阈值由 scripts/calib_vae_roundtrip.py 在
# 10 个真 GT 样本上扫描回填(2026-08-23 实测定标 48 / 8,round-trip mIoU 0.9995;
# 伪标签样本 round-trip mIoU 0.037——~72% void 的伪 GT 天花板,别误读)。
SEGRGB_VOID_DIST = 48.0
SEGRGB_BLACK_DIST = 8.0


def build_seg_prompt_nocolors():
    """Exp1 prompt: ask for a segmentation image, no color mapping in text.

    The model must recover the fixed class->color convention from the rendered
    training targets alone (fixed-LUT path).
    """
    return ("Generate a semantic segmentation visualization image of an "
            "indoor ScanNet scene.")


def build_seg_prompt_colors(names=SCANNET20_NAMES, colors=SCANNET20_COLORS):
    """Exp2 prompt (Vision Banana original): give the full class->color map."""
    entries = ["background: #000000"]
    for name, rgb in zip(names, colors):
        entries.append(
            f"{name.replace(' ', '_')}: #{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}")
    return ("Generate a semantic segmentation visualization image using this "
            "color mapping: " + ", ".join(entries) + ".")


def segrgb_to_labelmap(segrgb, colors=SCANNET20_COLORS,
                       void_dist=SEGRGB_VOID_DIST, black_dist=SEGRGB_BLACK_DIST):
    """Wan 生成的 SegRGB -> 类索引 (…,H,W,3) float[-1,1] -> (…,H,W) uint8 0..20。

    每像素对 SCANNET20 取最近色 argmin 得类 1..20;最近距离 > void_dist 或
    距黑(0,0,0) < black_dist 判为 void(class 0)。支持 (H,W,3) 或 (S,H,W,3)。
    """
    import numpy as np
    arr = np.asarray(segrgb, dtype=np.float32)
    rgb = np.clip(arr * 127.5 + 127.5, 0.0, 255.0)             # (…,3)
    cols = np.asarray(colors, dtype=np.float32)                # (20,3)
    shape = rgb.shape
    flat = rgb.reshape(-1, 3)                                  # (N,3)
    d2 = ((flat[:, None, :] - cols[None, :, :]) ** 2).sum(-1)  # (N,20)
    cidx = d2.argmin(-1) + 1                                   # 1..20
    mind = np.sqrt(d2.min(-1))
    void = (mind > void_dist) | (np.sqrt((flat ** 2).sum(-1)) < black_dist)
    return np.where(void, 0, cidx).astype(np.uint8).reshape(shape[:-1])
