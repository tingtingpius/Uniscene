#!/usr/bin/env python3
"""Make three horizontal comparisons; only appearance has ROI/zoom annotations.

Coordinates refer to each original PNG (including any existing white margins).
--roi X Y W H uses a half-open crop [X, X+W) x [Y, Y+H).
--inset-pos X Y is the enlarged crop's top-left in each image panel, excluding
the method title and outer margins. Appearance panels expand to fit the inset.
Geometry and semantic images are concatenated unchanged, with method titles.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont


TASK_DIRS = {"appearance": "appearance", "geometry": "depth", "semantic": "miou"}
METHOD_ORDER = ["pixelsplat", "anysplat", "gen3r", "lsm", "lseg", "uni3r", "gaussiangrouping", "sam", "ours", "gt"]
LABELS = {"pixelsplat": "pixelSplat", "anysplat": "AnySplat", "gen3r": "Gen3R",
          "lsm": "LSM", "lseg": "LSeg", "uni3r": "Uni3R", "ours": "Ours", "gt": "GT", "gaussiangrouping": "Gaussian Grouping", "sam": "SAM (target RGB)"}
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def dashed_line(draw, start, end, fill, width, dash, gap):
    length = math.hypot(end[0] - start[0], end[1] - start[1])
    if length == 0:
        return
    ux, uy = (end[0] - start[0]) / length, (end[1] - start[1]) / length
    distance = 0
    while distance < length:
        stop = min(distance + dash, length)
        draw.line([(round(start[0] + ux * distance), round(start[1] + uy * distance)),
                   (round(start[0] + ux * stop), round(start[1] + uy * stop))],
                  fill=fill, width=width)
        distance += dash + gap


def dashed_box(draw, box, fill, width, dash, gap):
    x0, y0, x1, y1 = box
    for start, end in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                       ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
        dashed_line(draw, start, end, fill, width, dash, gap)


def load_font(size, filename=None):
    if filename:
        return ImageFont.truetype(filename, size)
    for name in ["DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
                 "C:/Windows/Fonts/arial.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def discover_methods(directory):
    files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS]
    if not files:
        raise ValueError(f"No images in {directory}")
    names = [p.stem.lower() for p in files]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate method names in {directory}; keep one image per method")
    def sort_key(path):
        name = path.stem.lower()
        return METHOD_ORDER.index(name) if name in METHOD_ORDER else len(METHOD_ORDER), name
    return sorted(files, key=sort_key)


def resolve_settings(args, task):
    roi = getattr(args, task + "_roi") or args.roi
    if roi is None:
        raise ValueError(f"Set --roi X Y W H, or --{task}-roi X Y W H")
    inset = getattr(args, task + "_inset_pos") or args.inset_pos
    specific_zoom = getattr(args, task + "_zoom")
    zoom = specific_zoom if specific_zoom is not None else args.zoom
    x, y, width, height = roi
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError(f"{task}: ROI requires X,Y >= 0 and W,H > 0")
    if min(inset) < 0:
        raise ValueError(f"{task}: inset position must be nonnegative")
    if not math.isfinite(zoom) or zoom < 1:
        raise ValueError(f"{task}: zoom must be finite and >= 1")
    return tuple(roi), tuple(inset), zoom


def plan_task(args, scene_dir, task):
    source_dir = scene_dir / TASK_DIRS[task]
    if not source_dir.is_dir():
        raise ValueError(f"Missing task directory: {source_dir}")
    paths = discover_methods(source_dir)
    sizes = []
    for path in paths:
        with Image.open(path) as image:
            sizes.append(image.size)
    if len(set(sizes)) != 1:
        raise ValueError(f"{source_dir}: image sizes differ: {dict(zip(map(str, paths), sizes))}")
    if task == "appearance":
        roi, inset, zoom = resolve_settings(args, task)
        x, y, width, height = roi
        source_width, source_height = sizes[0]
        if x + width > source_width or y + height > source_height:
            raise ValueError(f"{task}: ROI {roi} outside source size {sizes[0]}")
        zoom_size = (round(width * zoom), round(height * zoom))
        panel_size = (max(source_width, inset[0] + zoom_size[0]),
                      max(source_height, inset[1] + zoom_size[1]))
    else:
        roi = inset = zoom = zoom_size = None
        panel_size = sizes[0]
    titles = [LABELS.get(p.stem.lower(), p.stem) for p in paths]
    font = load_font(args.font_size, args.font)
    label_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    boxes = [label_draw.textbbox((0, 0), title, font=font) for title in titles]
    panel_width = max(panel_size[0], max(b[2] - b[0] for b in boxes) + 2 * args.border_width)
    label_height = max(b[3] - b[1] for b in boxes) + 2 * args.label_padding
    return {"task": task, "paths": paths, "source_size": sizes[0], "roi": roi,
            "inset_pos": inset, "zoom": zoom, "zoom_size": zoom_size,
            "panel_size": (panel_width, panel_size[1]), "label_height": label_height,
            "titles": titles, "font": font}


def annotate(image, plan, args):
    # Crop before drawing: the magnified image must not contain the ROI annotation.
    x, y, width, height = plan["roi"]
    left, top = plan["inset_pos"]
    enlarged_width, enlarged_height = plan["zoom_size"]
    resampling = {
        "nearest": Image.Resampling.NEAREST, "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC, "lanczos": Image.Resampling.LANCZOS
    }[args.resample]
    enlarged = image.crop((x, y, x + width, y + height)).resize(
        plan["zoom_size"], resample=resampling)
    panel = Image.new("RGB", plan["panel_size"], args.background)
    panel.paste(image, (0, 0))
    draw = ImageDraw.Draw(panel)
    roi_box = (x, y, x + width - 1, y + height - 1)
    inset_box = (left, top, left + enlarged_width - 1, top + enlarged_height - 1)
    if not args.no_connector:
        source_corners = [(roi_box[i], roi_box[j]) for i in (0, 2) for j in (1, 3)]
        inset_corners = [(inset_box[i], inset_box[j]) for i in (0, 2) for j in (1, 3)]
        start, end = min(((a, b) for a in source_corners for b in inset_corners),
                         key=lambda pair: math.dist(*pair))
        dashed_line(draw, start, end, args.box_color, args.border_width,
                    args.dash_length, args.dash_gap)
    panel.paste(enlarged, (left, top))
    draw.rectangle(inset_box, outline=args.box_color, width=args.border_width)
    dashed_box(draw, roi_box, args.box_color, args.border_width,
               args.dash_length, args.dash_gap)
    return panel


def render_task(args, plan, destination):
    panel_width, panel_height = plan["panel_size"]
    margin, gap, label_height = args.margin, args.gap, plan["label_height"]
    count = len(plan["paths"])
    # An extra line-width of safe padding keeps centered dashed strokes unclipped.
    padding = max(margin, args.border_width)
    canvas = Image.new("RGB", (2 * padding + count * panel_width + (count - 1) * gap,
                               2 * padding + label_height + panel_height), args.background)
    draw = ImageDraw.Draw(canvas)
    for index, (path, title) in enumerate(zip(plan["paths"], plan["titles"])):
        with Image.open(path) as image:
            panel = (annotate(image.convert("RGB"), plan, args)
                     if plan["task"] == "appearance" else image.convert("RGB"))
        column_x = padding + index * (panel_width + gap)
        canvas.paste(panel, (column_x, padding + label_height))
        bounds = draw.textbbox((0, 0), title, font=plan["font"])
        title_x = column_x + (panel_width - (bounds[2] - bounds[0])) / 2 - bounds[0]
        title_y = padding + args.label_padding - bounds[1]
        draw.text((title_x, title_y), title, fill=args.text_color, font=plan["font"])
    canvas.save(destination)
    return {"output": str(destination.resolve()), "canvas_size": canvas.size,
            "source_size": plan["source_size"], "panel_size": plan["panel_size"],
            "roi_xywh": plan["roi"], "inset_pos_xy": plan["inset_pos"],
            "zoom": plan["zoom"], "zoom_size": plan["zoom_size"],
            "mode": "roi_zoom" if plan["task"] == "appearance" else "concat",
            "resample": args.resample if plan["task"] == "appearance" else None,
            "methods": [{"label": title, "input": str(path.resolve())}
                        for path, title in zip(plan["paths"], plan["titles"])]}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-root", type=Path,
                        default=Path(__file__).resolve().parents[1] / "ext/visualization_v2")
    scenes = parser.add_mutually_exclusive_group(required=True)
    scenes.add_argument("--scene", help="One scene folder name, e.g. scene0001_01")
    scenes.add_argument("--all-scenes", action="store_true", help="Generate three files per scene")
    parser.add_argument("--output-dir", type=Path, help="Default: input-root sibling visualization_v2_zoom")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="Appearance-only PNG pixel crop; X,Y top-left, W,H size")
    parser.add_argument("--inset-pos", type=int, nargs=2, default=(340, 340), metavar=("X", "Y"),
                        help="Appearance inset top-left relative to each original image (default 340 340)")
    parser.add_argument("--zoom", type=float, default=3, help="Appearance crop magnification (default 3)")
    for task in ("appearance",):
        parser.add_argument(f"--{task}-roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                            help=f"Override --roi for {task}")
        parser.add_argument(f"--{task}-inset-pos", type=int, nargs=2, metavar=("X", "Y"),
                            help=f"Override --inset-pos for {task}")
        parser.add_argument(f"--{task}-zoom", type=float, help=f"Override --zoom for {task}")
    parser.add_argument("--box-color", default="#ff3030", help="Source/inset border color (default #ff3030)")
    parser.add_argument("--border-width", type=int, default=3)
    parser.add_argument("--dash-length", type=int, default=10)
    parser.add_argument("--dash-gap", type=int, default=6)
    parser.add_argument("--no-connector", action="store_true", help="Hide connecting line")
    parser.add_argument("--resample", choices=["nearest", "bilinear", "bicubic", "lanczos"],
                        default="bicubic", help="Appearance inset resize; geometry/semantic are not resized")
    parser.add_argument("--gap", type=int, default=16, help="Horizontal space between methods")
    parser.add_argument("--margin", type=int, default=16)
    parser.add_argument("--font-size", type=int, default=28)
    parser.add_argument("--label-padding", type=int, default=12)
    parser.add_argument("--font", help="Optional TrueType font path")
    parser.add_argument("--background", default="white")
    parser.add_argument("--text-color", default="black")
    parser.add_argument("--overwrite", action="store_true", help="Replace previously generated output files")
    args = parser.parse_args(argv)
    for key in ("border_width", "dash_length", "font_size"):
        if getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be > 0")
    for key in ("dash_gap", "gap", "margin", "label_padding"):
        if getattr(args, key) < 0:
            parser.error(f"--{key.replace('_', '-')} must be >= 0")
    for key in ("box_color", "background", "text_color"):
        try:
            ImageColor.getrgb(getattr(args, key))
        except ValueError as error:
            parser.error(str(error))
    args.input_root = args.input_root.expanduser().resolve()
    if args.output_dir is None:
        args.output_dir = args.input_root.with_name(args.input_root.name + "_zoom")
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.input_root.is_dir():
        raise ValueError(f"Input root does not exist: {args.input_root}")
    if args.all_scenes:
        scene_dirs = sorted(p for p in args.input_root.iterdir() if p.is_dir()
                            and any((p / subdir).is_dir() for subdir in TASK_DIRS.values()))
        if not scene_dirs:
            raise ValueError(f"No scene folders in {args.input_root}")
    else:
        if Path(args.scene).name != args.scene or args.scene in (".", ".."):
            raise ValueError("--scene must be a folder name, not a path")
        scene_dirs = [args.input_root / args.scene]
    # Validate every scene/task and output path before writing anything.
    jobs = []
    for scene_dir in scene_dirs:
        for task in TASK_DIRS:
            plan = plan_task(args, scene_dir, task)
            destination = args.output_dir / scene_dir.name / (task + ".png")
            jobs.append((scene_dir.name, plan, destination))
    source_paths = {path.resolve() for _, plan, _ in jobs for path in plan["paths"]}
    for _, _, destination in jobs:
        if destination.resolve() in source_paths:
            raise ValueError(f"Output would overwrite an input image: {destination}")
        if destination.exists() and not args.overwrite:
            raise ValueError(f"Output exists: {destination}; use --overwrite to replace it")
    for scene_dir in scene_dirs:
        manifest = args.output_dir / scene_dir.name / "comparison_settings.json"
        if manifest.exists() and not args.overwrite:
            raise ValueError(f"Output exists: {manifest}; use --overwrite to replace it")
    records = {}
    for scene_name, plan, destination in jobs:
        destination.parent.mkdir(parents=True, exist_ok=True)
        records.setdefault(scene_name, {})[plan["task"]] = render_task(args, plan, destination)
        print(f"Saved {destination} ({len(plan['paths'])} methods including GT)")
    for scene_name, tasks in records.items():
        metadata = {"scene": scene_name,
                    "coordinate_system": "original PNG pixels, origin top-left; ROI uses X Y W H",
                    "style": {key: getattr(args, key) for key in (
                        "box_color", "border_width", "dash_length", "dash_gap", "no_connector",
                        "gap", "margin", "font_size", "label_padding", "font", "background", "text_color")},
                    "tasks": tasks}
        manifest = args.output_dir / scene_name / "comparison_settings.json"
        manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(2)
