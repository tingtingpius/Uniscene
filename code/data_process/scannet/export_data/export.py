import argparse
import os
import re
import shutil
import subprocess
import sys
import multiprocessing
from multiprocessing import Pool
from tqdm import tqdm

# reader.py 导出 color/depth/pose 的原生帧间隔(与 cmd 里的 --frame_skip 一致)
FRAME_SKIP = 10

def find_label_filt_dir(scans_dir, scene_dir, input_dir):
    """Locate the scene's ``label-filt`` dir from scannetv2-labels.zip.

    Candidates, in order:
      1. ``scans_dir/scene_dir/label-filt``  (per-scene unpack, plan layout)
      2. ``input_dir/label-filt/scene_dir``  (zip unpacked at the input root)
    Returns None when the scene has no labels (e.g. ScanNet++).
    """
    candidates = [
        os.path.join(scans_dir, scene_dir, 'label-filt'),
        os.path.join(input_dir, 'label-filt', scene_dir),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return None

def export_labels(scans_dir, scene_dir, output_dir, frame_skip=FRAME_SKIP,
                  input_dir=None):
    """Copy the scene's label-filt PNGs for the exported native frames.

    reader.py exports color/depth/pose for native frames
    ``range(0, num_frames, frame_skip)``, named ``{f}.jpg/.png/.txt``.
    The per-pixel labels live OUTSIDE the .sens, in ``label-filt/{f:06d}.png``
    (native frame rate). We copy the PNGs for exactly the same native frames so
    labels stay frame-aligned with color/depth, using the same ``{f}.png`` name.
    """
    src = find_label_filt_dir(scans_dir, scene_dir,
                              input_dir or os.path.dirname(scans_dir))
    if src is None:
        return 0

    # derive the exported native frame indices from the color dir (source of
    # truth for the actual frames reader.py wrote, whatever frame_skip was)
    color_dir = os.path.join(output_dir, scene_dir, 'color')
    native_frames = []
    for name in os.listdir(color_dir):
        m = re.search(r'(\d+)', name)
        if m:
            native_frames.append(int(m.group(1)))
    native_frames = sorted(set(native_frames))

    dst = os.path.join(output_dir, scene_dir, 'label-filt')
    os.makedirs(dst, exist_ok=True)
    n = 0
    for f in native_frames:
        src_png = os.path.join(src, f'{f:06d}.png')
        if os.path.isfile(src_png):
            shutil.copy2(src_png, os.path.join(dst, f'{f}.png'))
            n += 1
    return n

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--num_workers', type=int, 
                       default=max(1, multiprocessing.cpu_count() // 2),
                       help='number of parallel workers')
    parser.add_argument('--force', action='store_true',
                       help='force reprocessing of already processed scenes')
    args = parser.parse_args()

    print(f"Preprocessing data from {args.input_dir} to {args.output_dir}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    scans_dir = os.path.join(args.input_dir, 'scans')
    scene_dirs = [d for d in os.listdir(scans_dir) if os.path.isdir(os.path.join(scans_dir, d))]
    
    # Filter out already processed scenes
    if not args.force:
        scene_dirs = filter_processed_scenes(scene_dirs, scans_dir, args.output_dir)
        print(f"Found {len(scene_dirs)} scenes to process after filtering")
    
    # Create argument list for parallel processing
    process_args = [(scans_dir, scene_dir, args.output_dir, args.force) for scene_dir in scene_dirs]
    
    # Use process pool for parallel processing
    with Pool(processes=args.num_workers) as pool:
        list(tqdm(
            pool.imap(process_scene_wrapper, process_args),
            total=len(scene_dirs),
            desc="Preprocessing scenes"
        ))

def filter_processed_scenes(scene_dirs, scans_dir, output_dir):
    """Filter out already processed scenes"""
    unprocessed_scenes = []
    input_dir = os.path.dirname(scans_dir)

    for scene_dir in scene_dirs:
        scene_output_dir = os.path.join(output_dir, scene_dir)
        expect_labels = find_label_filt_dir(scans_dir, scene_dir,
                                            input_dir) is not None

        if not is_scene_processed(scene_output_dir, expect_labels=expect_labels):
            unprocessed_scenes.append(scene_dir)

    return unprocessed_scenes

def is_scene_processed(scene_output_dir, expect_labels=False):
    """Check if a scene has been fully processed"""
    required_dirs = ['color', 'depth', 'pose']
    required_files = ['intrinsic/intrinsic_color.txt',
                      'intrinsic/intrinsic_depth.txt',
                      'intrinsic/extrinsic_color.txt',
                      'intrinsic/extrinsic_depth.txt']

    # Check required directories
    for dir_name in required_dirs:
        dir_path = os.path.join(scene_output_dir, dir_name)
        if not os.path.isdir(dir_path):
            return False

        # Check if directory contains files
        if len(os.listdir(dir_path)) == 0:
            return False

    # Check required files
    for file_path in required_files:
        if not os.path.isfile(os.path.join(scene_output_dir, file_path)):
            return False

    # Check frame consistency across different types
    color_dir = os.path.join(scene_output_dir, 'color')
    depth_dir = os.path.join(scene_output_dir, 'depth')
    pose_dir = os.path.join(scene_output_dir, 'pose')

    color_count = len([f for f in os.listdir(color_dir) if f.endswith('.jpg')])
    depth_count = len([f for f in os.listdir(depth_dir) if f.endswith('.png')])
    pose_count = len([f for f in os.listdir(pose_dir) if f.endswith('.txt')])

    if color_count == 0 or depth_count == 0 or pose_count == 0:
        return False

    if color_count != depth_count or color_count != pose_count:
        return False

    # When the source scene carries labels, the exported label-filt must be
    # present and frame-aligned with color/depth
    if expect_labels:
        label_dir = os.path.join(scene_output_dir, 'label-filt')
        if not os.path.isdir(label_dir):
            return False
        label_count = len([f for f in os.listdir(label_dir)
                           if f.endswith('.png')])
        if label_count != color_count:
            return False

    return True

def process_scene_wrapper(args):
    """Wrapper function for handling multiple arguments"""
    return preprocess_scene(*args)

def preprocess_scene(scans_dir, scene_dir, output_dir, force=False):
    # Create output directory for current scene
    scene_output_dir = os.path.join(output_dir, scene_dir)

    # Check if scene is already processed when not forcing reprocessing
    if not force and os.path.exists(scene_output_dir):
        expect_labels = find_label_filt_dir(
            scans_dir, scene_dir,
            os.path.dirname(scans_dir)) is not None
        if is_scene_processed(scene_output_dir, expect_labels=expect_labels):
            print(f"Scene {scene_dir} already processed, skipping...")
            return True

    os.makedirs(scene_output_dir, exist_ok=True)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    reader_path = os.path.join(current_dir, "reader.py")

    # Configure reader.py command with parameters
    # Note: reader.py needs to support these parameters
    cmd = [
        sys.executable, reader_path,
        "--filename", os.path.join(scans_dir, scene_dir, scene_dir + '.sens'),
        "--output_path", scene_output_dir,
        "--export_depth_images",
        "--export_color_images",
        "--export_poses",
        "--export_intrinsics",
        "--use_parallel",
        "--frame_skip", str(FRAME_SKIP),
        "--image_size", "480", "640"
    ]

    try:
        subprocess.run(cmd, check=True)
        # copy the per-pixel labels (outside the .sens) for the same frames
        export_labels(scans_dir, scene_dir, output_dir, FRAME_SKIP,
                      input_dir=os.path.dirname(scans_dir))
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error processing scene {scene_dir}: {e}")
        return False

if __name__ == "__main__":
    main()