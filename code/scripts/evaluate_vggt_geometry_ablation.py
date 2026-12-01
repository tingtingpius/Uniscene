"""Evaluate observed VGGT geometry; reuse fixed Wan/LSeg semantics on identical cohorts."""
import argparse,json,os,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from uni3r.vggt_geometry_ablation import ObservedGeometryData,FrozenVGGTGeometry,geometry_sums,geometry_result,sha
from uni3r.vggt_geometry_readout import VGGTGeometryReadout
from scripts.unified_eval_metrics import SPEC_HASH,atomic_json


def linked_results(result,output,cohort,semantic_sources):
    """Combining unchanged components is permitted only for the exact same samples."""
    expected=result['samples'];manifest_hash=result['identity']['manifest_sha256'];reference=result['identity']['training_identity']['wan_reference']
    ours=ROOT/'exp/v3_appearance_lpips_s16500_test_unified_v1/evaluation.json' if cohort=='full' else ROOT/'exp/baseline-evaluation-audit/benchmark71/ours/evaluation.json'
    full=None
    if ours.exists():
        candidate=json.loads(ours.read_text())
        mpath=Path(candidate['manifest']);mpath=mpath if mpath.is_absolute() else ROOT/mpath
        if candidate['samples']!=expected or sha(mpath)!=manifest_hash or candidate['global_step']!=16500 or Path(candidate['checkpoint']).resolve()!=Path(reference).resolve():raise ValueError('Wan reference population/checkpoint mismatch')
        full=candidate
    for semantic_source in (['wan','lseg'] if semantic_sources=='both' else [semantic_sources]):
        sem=None;sem_source=ours;target_sem=None
        if semantic_source=='wan':
            if full is not None:sem=full['observed']['semantics'];target_sem=full['target']['semantics']
        else:
            sem_source=ROOT/'exp/ablation_wan16500_lseg_decoder'/cohort/'evaluation.json'
            if sem_source.exists():
                candidate=json.loads(sem_source.read_text());ident=candidate['identity']
                if candidate['samples']!=expected or ident['manifest_sha256']!=manifest_hash or Path(ident['decoder_training_identity']['wan_reference']).resolve()!=Path(reference).resolve():raise ValueError('LSeg decoder population/checkpoint mismatch')
                sem=candidate['observed']['semantics']
        variant=dict(result)
        variant['backend']='VGGT_G_Wan_S' if semantic_source=='wan' else 'VGGT_G_LSeg_decoder_S'
        variant['experiment_type']='frozen-Wan observed-output-source comparison'
        variant['observed']=dict(result['observed'],semantics=sem)
        variant['target']=dict(geometry=None,semantics=target_sem)
        variant['target_rgb']=full['target_rgb'] if full is not None else None
        variant['component_references']=dict(Wan_checkpoint=reference,Wan_evaluation=str(ours),semantic_source=str(sem_source),
            target_geometry_supported=False,target_semantic_source='unchanged Wan RGB palette readout' if semantic_source=='wan' else None,
            note='Observed geometry is replaced. Wan appearance is unchanged. LSeg decoder has no target semantic output. No target GT enters inference.')
        variant['status']='complete' if sem is not None and full is not None else 'geometry_complete_reference_metrics_pending'
        atomic_json(output/('variant-wan-s.json' if semantic_source=='wan' else 'variant-lseg-s.json'),variant)


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--manifest',default='configs/evaluation_unified_v1.json')
    p.add_argument('--semantic-sources',choices=['both','wan','lseg'],default='both')
    p.add_argument('--data-root',default='data/scannet/scans');p.add_argument('--split-file',default=str(ROOT/'configs/scannet_full_split.json'))
    p.add_argument('--index-dir',default='cache/sens_index_full');p.add_argument('--label-table',default=str(ROOT/'configs/scannetv2-labels.combined.tsv'))
    a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7'
    torch.set_num_threads(2);device=torch.device('cuda:0');torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(16*1024**3/torch.cuda.get_device_properties(0).total_memory)
    state=torch.load(str(a.checkpoint),map_location='cpu');trained=state['identity'];metadata=trained['vggt_metadata']
    encoder=FrozenVGGTGeometry(metadata['checkpoint'],device)
    if encoder.metadata!=metadata:raise ValueError('VGGT source/weights changed after training')
    decoder=VGGTGeometryReadout(**state['decoder_config']).to(device).eval();decoder.load_state_dict(state['decoder'],strict=True)
    manifest=json.loads(Path(a.manifest).read_text());assert manifest['protocol_sha256']==SPEC_HASH
    data=ObservedGeometryData(a.data_root,a.split_file,'test',a.index_dir,a.label_table)
    if trained['split_sha256']!=sha(a.split_file) or trained['label_table_sha256']!=sha(a.label_table):raise ValueError('Dataset changed since training')
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    identity=dict(training_identity=trained,checkpoint_sha256=sha(a.checkpoint),manifest_sha256=sha(a.manifest),protocol_sha256=SPEC_HASH,
        evaluation_source_sha256=sha(__file__),test_fingerprint=data.base.fingerprint,observed_RGB_count=2,target_RGB_read=False)
    if (out/'identity.json').exists() and json.loads((out/'identity.json').read_text())!=identity:raise ValueError('Existing evaluation identity differs')
    atomic_json(out/'identity.json',identity);rows=[];began=time.monotonic()
    for slot,sample in enumerate(manifest['samples']):
        assert data.sample(sample['index'])==sample
        record=out/f'sample-{slot:05d}.json'
        if record.exists():
            r=json.loads(record.read_text());assert r['identity']==identity and r['sample']==sample;rows.append(r['totals']);continue
        item=data[sample['index']]
        with torch.no_grad():
            feature,native=encoder(item['images'][None].to(device))
            pred=decoder(feature.flatten(0,1),native.flatten(0,1))
            sums=geometry_sums(pred,item['depth'].to(device),item['valid'].to(device),item['intrinsics'].to(device),item['extrinsics'].to(device),sample['index'])
        row=dict(slot=slot,sample=sample,identity=identity,status='success' if sums['pointcloud_error'] is None else 'pointcloud_failed',totals=sums)
        atomic_json(record,row);rows.append(sums)
        if len(rows)%20==0:print('GEOMETRY_EVAL',len(rows),len(manifest['samples']),flush=True)
    result=geometry_result(rows);result.update(backend='official_VGGT_residual_geometry_readout',identity=identity,
        status='complete_with_pointcloud_failures' if result['failed_pointcloud_samples'] else 'complete',expected_samples=len(manifest['samples']),
        wall_seconds=time.monotonic()-began,target_geometry_supported=False)
    atomic_json(out/'evaluation.json',result)
    cohort='full' if len(manifest['samples'])==24266 else 'benchmark71'
    linked_results(result,out,cohort,a.semantic_sources)
    print('GEOMETRY_EVALUATION_FINISHED',len(rows),result['aligned_pointcloud']['observed_reconstruction']['CD_m'],flush=True)


if __name__=='__main__':main()
