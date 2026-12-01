"""Join unchanged frozen-generator outputs and projected readouts on exact manifests."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'exp/ablation_projected_readouts'


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.compose-next')
    tmp.write_text(data, encoding='utf-8')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compose(cohort):
    manifest = (ROOT/'configs/evaluation_unified_v1.json' if cohort=='full'
                else Path('configs/evaluation_unified_v1.json'))
    n = len(json.loads(manifest.read_text())['samples'])
    g_path = OUT/'vggt-g-lseg-s'/cohort/'evaluation.json'
    g = load(g_path)
    w_path = OUT/'wan-g-lseg-s'/cohort/'evaluation.json'
    w = load(w_path)
    a_path = (ROOT/'exp/v3_appearance_lpips_s16500_test_unified_v1/evaluation.json' if cohort=='full'
              else ROOT/'exp/baseline-evaluation-audit/benchmark71/ours/evaluation.json')
    a = load(a_path)
    if cohort=='benchmark71':
        jobs = load(ROOT/'exp/baseline-evaluation-audit/jobs.json')
        if not jobs or jobs['jobs'].get('ours-fixed71-rescore', {}).get('status')!='complete':
            a = None
    for value in [g, w]:
        if value is not None:
            assert value['samples']==n and value['status']=='complete'
            assert value['identity']['manifest_sha256']==digest(manifest)
    if a is not None:
        assert a['samples']==n and a['global_step']==16500
        am = Path(a['manifest'])
        am = am if am.is_absolute() else ROOT/am
        assert digest(am)==digest(manifest)
        assert not a['target_GT_in_conditions']
        if g is not None:
            assert Path(a['checkpoint']).resolve()==Path(g['identity']['wan_reference']).resolve()
        for side in ['observed', 'target']:
            if g is not None:
                assert a[side]['semantics']['valid_gt_pixels']==g[side]['semantics']['valid_gt_pixels']
                assert a[side]['geometry']['median_aligned']['valid_gt_pixels']==g[side]['geometry']['median_aligned']['valid_gt_pixels']
    rows = []
    for geom, semantic in [('VGGT','LSeg'), ('Wan','LSeg'), ('VGGT','Wan'), ('Wan','Wan')]:
        gr = g if geom=='VGGT' else a
        sr = g if semantic=='LSeg' else a
        target_sr = (g if geom=='VGGT' else w) if semantic=='LSeg' else a
        row = dict(geometry_source=geom, semantic_source=semantic,
                   appearance_source='unchanged frozen Wan step16500',
                   geometry_target_method='observation reprojection' if geom=='VGGT' else 'Wan generation',
                   semantic_target_method='observation reprojection' if semantic=='LSeg' else 'Wan generation',
                   observed=dict(geometry=copy.deepcopy(gr['observed']['geometry']) if gr else None,
                                 semantics=copy.deepcopy(sr['observed']['semantics']) if sr else None),
                   target=dict(geometry=copy.deepcopy(gr['target']['geometry']) if gr else None,
                               semantics=copy.deepcopy(target_sr['target']['semantics']) if target_sr else None),
                   aligned_pointcloud=copy.deepcopy(gr['aligned_pointcloud']) if gr else None,
                   target_rgb=copy.deepcopy(a['target_rgb']) if a else None)
        rows.append(row)
    result = dict(samples=n, cohort=cohort, manifest_sha256=digest(manifest),
                  status='complete' if g is not None and w is not None and a is not None else 'partial',
                  rows=rows, sources={key:str(path) for key,path in [('projected_vggt_lseg',g_path),
                        ('projected_wan_lseg',w_path),('unchanged_wan',a_path)]})
    folder = OUT/'combined'/cohort
    write(folder/'results.json', json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    template = (OUT/'ablation_template.tex').read_text()
    header = template[:template.index('\\midrule')+len('\\midrule')]
    header = header.replace('on ScanNet.', f'on {n:,} ScanNet test triplets.')
    body = []

    def metric(value, *keys, pct=False, digits=4):
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        return '\\abpending' if value is None else f'{value*(100 if pct else 1):.{digits}f}'

    for i, row in enumerate(rows):
        if i==3:
            body.extend(['\\addlinespace[2pt]', '\\midrule'])
        active = [row['geometry_source']=='Wan', row['geometry_source']=='VGGT',
                  row['semantic_source']=='Wan', row['semantic_source']=='LSeg']
        cells = ['\\textbf{Ours}' if i==3 else f'({i+1})']
        cells.extend('\\abcheck' if ok else '\\aboff' for ok in active)
        cells += [metric(row,'observed','semantics','mIoU',pct=True,digits=2),
                  metric(row,'target','semantics','mIoU',pct=True,digits=2),
                  metric(row,'aligned_pointcloud','observed_reconstruction','CD_m'),
                  metric(row,'aligned_pointcloud','target','CD_m'),
                  metric(row,'observed','geometry','median_aligned','AbsRel'),
                  metric(row,'target','geometry','median_aligned','AbsRel')]
        cells += [metric(row,'target_rgb',key,digits=2 if key=='PSNR' else 4)
                  for key in ['PSNR','SSIM','LPIPS-VGG','LPIPS-Alex']]
        assert len(cells)==15
        body.append(' & '.join(cells)+' \\\\')
    tail = '\n\\bottomrule\n\\end{tabular*}\n\\endgroup\n\\end{table*}\n'
    write(folder/'ablation_table.tex', header+'\n'+'\n'.join(body)+tail)
    print('COMPOSED',cohort,result['status'],n,str(folder),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cohort',choices=['benchmark71','full'],required=True)
    compose(p.parse_args().cohort)
