"""Render a comparison only after checking the frozen evaluation identities."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ours', required=True)
    ap.add_argument('--uni3r', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    ours, baseline = [json.loads(Path(p).read_text()) for p in [args.ours, args.uni3r]]
    for key in ['protocol', 'protocol_sha256', 'manifest_sha256', 'samples', 'observed_views', 'target_views']:
        if ours[key] != baseline[key]:
            raise ValueError(f'Incompatible evaluation: {key}')
    if ours['backend'] != 'visionbanana' or baseline['backend'] != 'uni3r':
        raise ValueError('Expected Vision-Banana and Uni3R results')
    if ours['samples'] != 24266 or ours['observed_views'] != 48532 or ours['target_views'] != 24266:
        raise ValueError('This report requires the frozen full test manifest, not a smoke subset')
    lines = [f'# ScanNet20 同数据集横向对比：Vision-Banana step {ours["global_step"]} / Uni3R', '',
             '固定输入为两张观测RGB与同一目标相机，分辨率256×256。完整测试清单包含71个物理场景、24,266组三帧；帧可能跨组重复。', '',
             f'协议hash：`{ours["protocol_sha256"]}`。样本清单hash：`{ours["manifest_sha256"]}`。', '',
             f'我们的权重：`{ours["checkpoint"]}`。Uni3R权重：`{baseline["checkpoint"]}`。', '',
             '## 目标视角 RGB', '', '|指标|我们的模型|Uni3R|差值（我们−Uni3R）|', '|---|---:|---:|---:|']

    def row(label, a, b):
        if a is None or b is None:
            return f'|{label}|{a if a is not None else "N/A"}|{b if b is not None else "N/A"}|N/A|'
        return f'|{label}|{a:.6f}|{b:.6f}|{a-b:+.6f}|'

    for metric in ['PSNR', 'SSIM', 'LPIPS-VGG', 'LPIPS-Alex']:
        lines.append(row(metric, ours['target_rgb'][metric], baseline['target_rgb'][metric]))
    lines += ['', 'PSNR与SSIM越高越好；两种LPIPS越低越好。', '']
    for role, name in [('observed', '观测视角'), ('target', '目标视角')]:
        lines += [f'## {name}深度', '']
        for alignment, title in [('raw', '原始尺度'), ('median_aligned', '逐视角尺度对齐')]:
            lines += [f'### {title}', '', '|指标|我们的模型|Uni3R|差值（我们−Uni3R）|', '|---|---:|---:|---:|']
            for metric in ['AbsRel', 'RMSE_m', 'delta_1.03', 'delta_1.25', 'invalid_depth_fraction']:
                lines.append(row(metric, ours[role]['geometry'][alignment][metric], baseline[role]['geometry'][alignment][metric]))
            lines += ['']
        lines += ['AbsRel、RMSE和无效比例越低越好；两个δ越高越好。无效预测计入惩罚，未从有效GT中剔除。', '',
                  f'## {name}语义', '', '|指标|我们的模型|Uni3R|差值（我们−Uni3R）|', '|---|---:|---:|---:|']
        for metric in ['mIoU', 'pixel_accuracy', 'predicted_void_fraction']:
            lines.append(row(metric, ours[role]['semantics'][metric], baseline[role]['semantics'][metric]))
        lines += ['', '|类别 IoU|我们的模型|Uni3R|差值（我们−Uni3R）|', '|---|---:|---:|---:|']
        for name in ours['protocol']['class_names']:
            lines.append(row(name, ours[role]['semantics']['class_iou'][name], baseline[role]['semantics']['class_iou'][name]))
        lines += ['', f'纳入mIoU的类别（我们）：{", ".join(ours[role]["semantics"]["classes_in_mean"])}。',
                  f'纳入mIoU的类别（Uni3R）：{", ".join(baseline[role]["semantics"]["classes_in_mean"])}。', '']
    better, worse = [], []
    comparisons = [(f'目标RGB {key}', ours['target_rgb'][key], baseline['target_rgb'][key], key in ['PSNR', 'SSIM'])
                   for key in ['PSNR', 'SSIM', 'LPIPS-VGG', 'LPIPS-Alex']]
    for role, title in [('observed', '观测'), ('target', '目标')]:
        comparisons.append((f'{title}语义mIoU', ours[role]['semantics']['mIoU'], baseline[role]['semantics']['mIoU'], True))
        comparisons.append((f'{title}尺度对齐AbsRel', ours[role]['geometry']['median_aligned']['AbsRel'], baseline[role]['geometry']['median_aligned']['AbsRel'], False))
    for label, a, b, higher in comparisons:
        if a is not None and b is not None and abs(a-b) > 1e-6:
            (better if (a > b) == higher else worse).append(label)
    lines += ['## 数值上的优势与短板', '', f'我们的模型更优项：{ "、".join(better) or "无" }。', '',
              f'我们的模型较弱项：{ "、".join(worse) or "无" }。', '',
              '上述判断逐指标比较，不构造临时综合分数。语义与δ数值为0–1比例；乘100后为百分比。', '',
              '## 结果解释范围', '',
              '本表衡量固定双观测协议下的实际输出表现。当前我们的checkpoint按单观测训练，双观测属于其推理泛化测试。Uni3R使用20类文本解码预训练语义特征，没有在本测试集微调。', '',
              '不能把历史单观测或GT深度warp结果混入本表。没有多次独立训练与统计显著性检验，表中差异不能作为显著性或架构因果结论。官方Uni3R预训练场景与本测试集是否重叠仍未完全确认。', '',
              f'原始JSON：`{Path(args.ours).resolve()}`、`{Path(args.uni3r).resolve()}`。', '']
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')
    print('COMPARISON SAVED', path.resolve(), flush=True)


if __name__ == '__main__':
    main()
