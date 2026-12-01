#!/usr/bin/env python3
"""Stack comparisons with method names only above the first row."""
import hashlib
import json
import shutil
from pathlib import Path
from PIL import Image, ImageChops

ROOT = Path('./ext/visualization_v2_zoom')
OUTPUT = ROOT / 'merged_selected7'
SCENES = ['scene0001_01', 'scene0084_01', 'scene0127_01', 'scene0195_01',
          'scene0343_00', 'scene0414_00', 'scene0640_01']
TASKS = ['appearance', 'geometry', 'semantic']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plans = []
    for task in TASKS:
        paths = [ROOT / scene / (task + '.png') for scene in SCENES]
        sizes = []
        crops = []
        labels = None
        for index, path in enumerate(paths):
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                sizes.append(image.size)
            settings = json.loads((path.parent / 'comparison_settings.json').read_text())
            plan = settings['tasks'][task]
            methods = [m['label'] for m in plan['methods']]
            if labels is None: labels = methods
            assert methods == labels, 'Method column order differs'
            padding = max(settings['style']['margin'], settings['style']['border_width'])
            heading_height = sizes[-1][1] - 2 * padding - plan['panel_size'][1]
            assert heading_height > 0
            crops.append(0 if index == 0 else heading_height)
        if len({s[0] for s in sizes}) != 1:
            raise ValueError(f'Widths differ for {task}: {sizes}')
        target = OUTPUT / (task + '.png')
        backup = OUTPUT / 'backup_repeated_headers'
        backup.mkdir(parents=True, exist_ok=True)
        for old in [target, OUTPUT / 'stitch_manifest.json']:
            if old.exists() and not (backup / old.name).exists(): shutil.copy2(old, backup / old.name)
        plans.append((task, paths, sizes, crops, target))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for task, paths, sizes, crops, target in plans:
        hashes = [sha(path) for path in paths]
        canvas = Image.new('RGB', (sizes[0][0], sum(size[1] - crop for size, crop in zip(sizes, crops))))
        y = 0
        for path, (width, height), crop in zip(paths, sizes, crops):
            with Image.open(path) as image:
                row = image.convert('RGB').crop((0,crop,width,height))
                if crop:
                    row.paste(image.convert('RGB').getpixel((0,0)), (0,0,width,padding))
                canvas.paste(row, (0, y))
            y += height - crop
        temporary = target.with_name(target.stem + '.tmp.png')
        canvas.save(temporary, format='PNG')
        with Image.open(temporary) as saved:
            y = 0
            for path, (width, height), crop, digest in zip(paths, sizes, crops, hashes):
                assert sha(path) == digest, f'Source changed: {path}'
                with Image.open(path) as original:
                    row = saved.crop((0, y, width, y + height - crop)).convert('RGB')
                    expected = original.convert('RGB').crop((0,crop,width,height))
                    if crop:
                        expected.paste(original.convert('RGB').getpixel((0,0)), (0,0,width,padding))
                        blank = Image.new('RGB', (width,padding), original.convert('RGB').getpixel((0,0)))
                        assert ImageChops.difference(row.crop((0,0,width,padding)),blank).getbbox() is None
                    assert ImageChops.difference(row, expected).getbbox() is None, path
                y += height - crop
        temporary.replace(target)
        outputs[task] = dict(path=str(target), size=list(canvas.size), sha256=sha(target),
            retained_image_panels_pixel_identical=True, header_tail_margin_cleared_pixels=padding, header_only_first_row=True, crop_top_pixels=crops,
            inputs=[dict(scene=scene, path=str(path), sha256=digest, size=list(size))
                    for scene, path, digest, size in zip(SCENES, paths, hashes, sizes)])
        print(f'SAVED {target} {canvas.size}; all source rows identical', flush=True)
    manifest = dict(scene_order=SCENES, direction='vertical', extra_text=False,
        resizing=False, added_gap_pixels=0, original_titles_preserved='first row only', outputs=outputs)
    (OUTPUT / 'stitch_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
