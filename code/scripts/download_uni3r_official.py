"""方式 B-v4.2 M0:官方 Uni3R 权重下载(arbitrary_views.pth 19.7GB + VGGT-1B)。

经 hf-mirror.com 拉取(huggingface.co 直连被墙,镜像可达;openai CDN 不需)。

  arbitrary_views.pth -> /nas/models/uni3r_official/(M0 阻塞项;19.7GB,大小
      校验 ≈19710890855)。VGGT-1B model.pt(5.03GB,大小校验 ≈5026874952)->
      ~/.cache/torch/hub/checkpoints/,令 Uni3R.__init__ 的 torch.hub 兜底短路。

重试/续传:curl -C - 续传;循环至文件达到预期大小。若检测到已有 curl 正在写目标
文件(本脚本之外的下载),则打印并退出(避免两个进程同时写同一文件),--force 覆盖。

用法:
  python scripts/download_uni3r_official.py [--mirror https://hf-mirror.com]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

# 目标路径 -> (hf 相对 repo 的 resolve url, 期望字节数下限)
ARBITRARY = ('/nas/models/uni3r_official/arbitrary_views.pth',
             'HorizonRobotics/Uni3R', 'arbitrary_views.pth', 19710890855)
VGGT1B = (os.path.expanduser('~/.cache/torch/hub/checkpoints/model.pt'),
          'facebook/VGGT-1B', 'model.pt', 5026874952)


def _live_curl(path: str) -> bool:
    try:
        out = subprocess.run(['pgrep', '-af', 'curl'],
                             capture_output=True, text=True).stdout
    except Exception:
        return False
    return any(path in ln for ln in out.splitlines())


def download(mirror: str, path: str, repo: str, fname: str,
             want: int, tries: int = 2000, force: bool = False) -> bool:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.isfile(path) and os.path.getsize(path) >= want:
        print(f'[download] {path} 已存在且大小达标 ({os.path.getsize(path)}B)',
              flush=True)
        return True
    if _live_curl(path) and not force:
        print(f'[download] 检测到已有 curl 正在写 {path};'
              f'跳过(避免并发写同一文件)。若已无进程请删残留或 --force。',
              flush=True)
        return False
    url = f'{mirror}/{repo}/resolve/main/{fname}'
    print(f'[download] target {path} ({want / 1e9:.2f}GB)\n  url {url}',
          flush=True)
    for attempt in range(1, tries + 1):
        if os.path.isfile(path) and os.path.getsize(path) >= want:
            break
        have = os.path.getsize(path) if os.path.isfile(path) else 0
        print(f'[download] attempt {attempt} resume from {have / 1e9:.2f}GB',
              flush=True)
        r = subprocess.run(['curl', '-sS', '-L', '-C', '-', '-o', path, url])
        if r.returncode not in (0, 33):
            print(f'[download] curl rc={r.returncode}, retrying in 5s', flush=True)
            time.sleep(5)
    size = os.path.getsize(path) if os.path.isfile(path) else 0
    if size >= want:
        print(f'[download] OK {path} {size} bytes (>= {want})', flush=True)
        return True
    print(f'[download] FAIL {path} 只有 {size} bytes,需 >= {want}。'
          f'网络太慢或镜像不可达,稍后重跑续传。', flush=True)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mirror', default='https://hf-mirror.com')
    ap.add_argument('--skip-vggt', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--only', default=None,
                    help='arbitrary|vggt(只下单个;默认两个都下)')
    args = ap.parse_args()

    ok = True
    if args.only in (None, 'arbitrary'):
        p, repo, fn, want = ARBITRARY
        ok &= download(args.mirror, p, repo, fn, want, force=args.force)
    if args.only in (None, 'vggt') and not args.skip_vggt:
        p, repo, fn, want = VGGT1B
        ok &= download(args.mirror, p, repo, fn, want, force=args.force)
    print('DOWNLOAD_UNI3R_DONE' if ok else 'DOWNLOAD_UNI3R_FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
