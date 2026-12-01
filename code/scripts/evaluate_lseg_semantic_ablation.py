"""Score only the substituted observed semantic branch; reuse fixed Wan A/G separately."""
import argparse,json,os,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from uni3r.lseg_semantic_ablation import ObservedSemanticData,load_semantic_branch,sha
from scripts.unified_eval_metrics import SPEC_HASH,CLASSES,confusion_matrix,semantic_result,atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--manifest',default='configs/evaluation_unified_v1.json')
    p.add_argument('--data-root',default='data/scannet/scans')
    p.add_argument('--split-file',default=str(ROOT/'configs/scannet_full_split.json'))
    p.add_argument('--index-dir',default='cache/sens_index_full')
    p.add_argument('--label-table',default=str(ROOT/'configs/scannetv2-labels.combined.tsv'))
    p.add_argument('--lseg-checkpoint',default='checkpoints/pretrained_models/demo_e200.ckpt')
    a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES') in ['4','5','6','7']
    device=torch.device('cuda:0');torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(12*1024**3/torch.cuda.get_device_properties(0).total_memory)
    manifest=json.loads(Path(a.manifest).read_text());assert manifest['protocol_sha256']==SPEC_HASH
    data=ObservedSemanticData(a.data_root,a.split_file,'test',a.index_dir,a.label_table)
    model,decoder,state=load_semantic_branch(a.lseg_checkpoint,a.checkpoint,device)
    assert state['identity']['split_sha256']==sha(a.split_file) and state['identity']['label_table_sha256']==sha(a.label_table)
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    identity=dict(protocol_sha256=SPEC_HASH,manifest_sha256=sha(a.manifest),decoder_checkpoint_sha256=sha(a.checkpoint),
        decoder_training_identity=state['identity'],evaluation_source_sha256=sha(__file__),target_semantics_supported=False,
        semantic_source='frozen LSeg observed dense features + trained decoder',observed_RGB_count=2)
    if (out/'identity.json').exists():assert json.loads((out/'identity.json').read_text())==identity
    atomic_json(out/'identity.json',identity)
    cm=torch.zeros(21,21,dtype=torch.float64);count=0;started=time.monotonic()
    for slot,sample in enumerate(manifest['samples']):
        assert data.sample(sample['index'])==sample
        record=out/f'sample-{slot:05d}.json'
        if record.exists():
            row=json.loads(record.read_text());assert row['identity']==identity and row['sample']==sample
            cm+=torch.tensor(row['confusion'],dtype=torch.float64);count+=1;continue
        item=data[sample['index']]
        with torch.no_grad():
            features=model.extract_features(item['images'].to(device));labels=decoder(features,output_size=(256,256)).argmax(1)+1
        matrix=confusion_matrix(labels.cpu(),item['labels']);cm+=matrix;count+=1
        atomic_json(record,dict(status='success',slot=slot,sample=sample,identity=identity,confusion=matrix.tolist()))
        if count%20==0:print('SEMANTIC_EVAL',count,len(manifest['samples']),flush=True)
    atomic_json(out/'evaluation.json',dict(backend='Wan16500_G_LSeg_decoder_observed_S',experiment_type='frozen-generator semantic-branch replacement',
        identity=identity,samples=count,expected_samples=len(manifest['samples']),status='complete',observed=dict(semantics=semantic_result(cm)),target=None,
        target_RGB_read=False,confusion=cm.tolist(),wall_seconds=time.monotonic()-started,
        unchanged_outputs=dict(appearance_geometry_checkpoint=state['identity']['wan_reference'],
            full_evaluation_source=str(ROOT/'exp/v3_appearance_lpips_s16500_test_unified_v1/evaluation.json'),
            note='Wan appearance and geometry are fixed. Reuse their scores only on the same manifest; target semantics from Wan are not outputs of this replacement branch.')))
    print('SEMANTIC_EVALUATION_FINISHED',count,semantic_result(cm)['mIoU'],flush=True)


if __name__=='__main__':main()
