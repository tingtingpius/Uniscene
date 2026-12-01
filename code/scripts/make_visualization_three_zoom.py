#!/usr/bin/env python3
"""Build image-only ScanNet comparisons for one ranked scene or all five."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageDraw

from make_zoom_comparison import TASK_DIRS, dashed_box, discover_methods

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "ext/visualization_three"
OUTPUT = PROJECT / "ext/visualization_three_zoom"
SOURCE_SIZE = (600, 600)
CROP = (12, 12, 588, 588)
PANEL = 576
GAP = 10
YELLOW = "#FFFF00"
OUTLINE = "#171717"
STROKE = 6
OUTLINE_STROKE = 8
DASH = 16
DASH_GAP = 7


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def scene_roi(scene, overrides, output):
    if scene in overrides:
        x, y, width, height = overrides[scene]
    else:
        settings = output / scene / "comparison_settings.json"
        if settings.is_file():
            x, y, width, height = read_json(settings)["tasks"]["appearance"]["roi_xywh"]
            # The former layout allowed the ROI to touch the 12 px source frame.
            x = max(CROP[0], min(x, CROP[2] - width))
            y = max(CROP[1], min(y, CROP[3] - height))
        else:
            width = height = 120
            x = y = (SOURCE_SIZE[0] - width) // 2
    if not (CROP[0] <= x < x + width <= CROP[2] and CROP[1] <= y < y + height <= CROP[3]):
        raise ValueError(f"{scene}: ROI {(x, y, width, height)} must fit inside the image area {CROP}")
    return x, y, width, height


def render(source, output, stage, scenes, overrides):
    columns = {}
    sizes = {}
    for name in scenes:
        roi = scene_roi(name, overrides, output)
        print(name, "ROI", list(roi), flush=True)
        folder = stage / name
        folder.mkdir()
        tasks = {}
        for task, dirname in TASK_DIRS.items():
            inputs = discover_methods(source / name / dirname)
            methods = [path.stem.lower() for path in inputs]
            if columns.setdefault(task, methods) != methods:
                raise ValueError(f"{name}/{dirname}: method columns differ from the first scene")
            width = len(inputs) * (PANEL + GAP) + GAP
            sizes[task] = (width, PANEL + 2 * GAP)
            row = Image.new("RGB", sizes[task], "white")
            for index, path in enumerate(inputs):
                with Image.open(path) as original:
                    if original.size != SOURCE_SIZE or original.mode != "RGB":
                        raise ValueError(f"Unexpected source tile layout: {path}")
                    panel = original.crop(CROP)
                if task == "appearance":
                    x, y, box_width, box_height = roi
                    x, y = x - CROP[0], y - CROP[1]
                    box = (x, y, x + box_width - 1, y + box_height - 1)
                    draw = ImageDraw.Draw(panel)
                    dashed_box(draw, box, OUTLINE, OUTLINE_STROKE, DASH, DASH_GAP)
                    dashed_box(draw, box, YELLOW, STROKE, DASH, DASH_GAP)
                row.paste(panel, (GAP + index * (PANEL + GAP), GAP))
            row.save(folder / (task + ".png"))
            tasks[task] = {
                "output": str(output / name / (task + ".png")),
                "canvas_size": row.size,
                "panel_size": (PANEL, PANEL),
                "roi_xywh": roi if task == "appearance" else None,
                "mode": "roi_outline" if task == "appearance" else "concat",
                "methods": [{"label": method, "input": str(path)}
                            for method, path in zip(methods, inputs)],
            }
        write_json(folder / "comparison_settings.json", {
            "scene": name,
            "coordinate_system": "original 600x600 source PNG, top-left origin, X Y W H",
            "style": {"source_crop": CROP, "gap": GAP, "margin": GAP,
                      "box_color": YELLOW, "border_width": STROKE,
                      "outline_color": OUTLINE, "outline_width": OUTLINE_STROKE,
                      "dash_length": DASH, "dash_gap": DASH_GAP, "show_method_names": False},
            "tasks": tasks,
        })
        debug = output / name / "gaussian_grouping_debug.json"
        if debug.is_file():
            shutil.copy2(debug, folder / debug.name)

    if len(scenes) == 1:
        return
    merged = stage / f"merged_selected{len(scenes)}"
    merged.mkdir()
    for task, (width, _) in sizes.items():
        canvas = Image.new("RGB", (width, len(scenes) * (PANEL + GAP) + GAP), "white")
        y = GAP
        for scene in scenes:
            with Image.open(stage / scene / (task + ".png")) as row:
                canvas.paste(row.crop((0, GAP, width, GAP + PANEL)), (0, y))
            y += PANEL + GAP
        destination = merged / (task + ".png")
        canvas.save(destination)
        with Image.open(destination) as saved:
            if ImageChops.difference(saved, canvas).getbbox() is not None:
                raise ValueError(f"Saved grid does not match rendered pixels: {destination}")
        print(task, canvas.size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", help="Write only this ranked scene's appearance, geometry and semantic PNGs")
    parser.add_argument("--roi", nargs=5, action="append", default=[],
                        metavar=("SCENE", "X", "Y", "W", "H"),
                        help="Set a scene's box in original 600x600 source PNG coordinates (repeatable)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    source = SOURCE.resolve()
    output = args.output_dir.absolute()
    if output.resolve() == source or source in output.resolve().parents:
        parser.error("Output must be separate from the source images")
    scenes = [entry["scene"] for entry in read_json(source / "bestframe_selection.json")]
    if len(scenes) != 5 or len(set(scenes)) != 5:
        raise ValueError("Expected five distinct scenes in the ranked selection")
    if args.scene:
        if args.scene not in scenes:
            parser.error(f"Unknown scene {args.scene}. Choose from: {', '.join(scenes)}")
        scenes = [args.scene]
    overrides = {
    "scene0119_00": (380, 435, 150, 150),
    "scene0143_01": (300, 465, 200, 120),
    "scene0561_01": (470, 12, 100, 200),
    "scene0084_01": (100, 90, 200, 120),
    "scene0436_00": (130, 130, 120, 120),
}
    for scene, *coords in args.roi:
        if scene not in scenes:
            parser.error(f"Unknown scene {scene}")
        try:
            overrides[scene] = tuple(map(int, coords))
        except ValueError:
            parser.error("ROI coordinates must be integers")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".comparison-", dir=output.parent) as temp:
        stage = Path(temp) / "rendered"
        stage.mkdir()
        render(source, output, stage, scenes, overrides)
        output.mkdir(exist_ok=True)
        for folder in stage.iterdir():
            dest = output / folder.name
            dest.mkdir(exist_ok=True)
            for file in folder.iterdir():
                file.replace(dest / file.name)


if __name__ == "__main__":
    main()
