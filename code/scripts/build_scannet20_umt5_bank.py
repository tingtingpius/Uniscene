import argparse, json, torch, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uni3r.configs import WanConfig
from uni3r.wan_diffusion import load_wan_t5
from uni3r.datasets.semantic_prompt import SCANNET20_NAMES

p=argparse.ArgumentParser(); p.add_argument('--t5-ckpt',required=True); p.add_argument('--tokenizer',required=True); p.add_argument('--output',required=True); a=p.parse_args()
cfg=WanConfig(t5_ckpt=a.t5_ckpt,t5_tokenizer=a.tokenizer,skip_t5=False)
t5=load_wan_t5(cfg)
t5.model.to('cuda')
prompts=['a ScanNet indoor scene containing '+name for name in SCANNET20_NAMES]
with torch.no_grad():
    values=t5(prompts, torch.device('cuda'))
length=max(x.shape[0] for x in values)
emb=torch.zeros(len(values),length,4096,dtype=torch.bfloat16)
lengths=[]
for i,x in enumerate(values): emb[i,:x.shape[0]]=x.to(torch.bfloat16); lengths.append(x.shape[0])
Path(a.output).parent.mkdir(parents=True,exist_ok=True)
torch.save({'embeddings':emb,'lengths':torch.tensor(lengths),'classes':SCANNET20_NAMES,'prompts':prompts},a.output)
print(json.dumps({'output':a.output,'shape':list(emb.shape),'lengths':lengths}))
