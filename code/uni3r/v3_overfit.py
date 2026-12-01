"""Fixed-frame fitting experiment; frozen encoders are cached, trainable paths are not."""
import hashlib
import json
import numpy as np
import torch
from torch.utils.data import Dataset


class FixedTrios(Dataset):
    def __init__(self, source, scene, samples):
        choices = [i for i,(scan,_,_) in enumerate(source.entries)
                   if source.scans[scan]['scene'] == scene]
        if not choices or samples < 1 or samples > len(choices):
            raise ValueError(f'{scene}: requested {samples} fixed trios, available {len(choices)}')
        self.indices = [choices[i] for i in np.linspace(0,len(choices)-1,samples,dtype=int)]
        self.frames = [list(source.frame_ids(i,0)[1]) for i in self.indices]
        self.items = [source[(0,i)] for i in self.indices]
        descriptor = dict(scene=scene,indices=self.indices,frames=self.frames)
        self.fingerprint = hashlib.sha256((source.fingerprint+json.dumps(descriptor)).encode()).hexdigest()
        self.summary = dict(split='overfit_train',scans=1,trios_per_epoch=len(self),
                            fingerprint=self.fingerprint,**descriptor)

    def __len__(self):return len(self.items)

    def __getitem__(self, index):
        # EpochBatches supplies (epoch,index); fitting must keep exact frames fixed.
        return self.items[index[1] if isinstance(index,tuple) else index]


def fixed_collate(samples):
    from scripts.train_unified_scene import collate
    batch = collate(samples)
    for key in ('_latent','_teacher','_clip'):
        if key in samples[0]:batch[key] = torch.stack([x[key] for x in samples])
    return batch


@torch.no_grad()
def cache_frozen(data,v3,vae,clip,device):
    from uni3r.depth_colormap import normalize_depth
    for index,item in enumerate(data.items):
        batch = {k:v.to(device) for k,v in fixed_collate([item]).items()}
        relative,_ = normalize_depth(batch['depth'],batch['valid_mask'])
        latent,_ = v3.encode_canvas(vae,batch['imgs'],relative,batch['labelmap'])
        with torch.autocast(device.type,dtype=torch.bfloat16):
            teacher = v3.dino(batch['imgs'].flatten(0,1)).reshape(1,3,32,32,1024)
        mask = batch['imgs'].new_tensor([[1.,1.,0.]])
        image = v3.build_clip(clip,batch['imgs'],mask)
        if index == 0:
            direct = v3.encode_condition(vae,batch['imgs'],mask)
            cached = v3.build_y(latent,mask)
            torch.testing.assert_close(cached[0],direct[0],rtol=1e-4,atol=1e-5)
            changed = latent.clone();changed[...,32:] = 999;changed[:,:,2] = 999
            assert torch.equal(v3.build_y(changed,mask)[0],cached[0]), 'Target or G/S leaked through cached condition'
        for key,value in zip(('_latent','_teacher','_clip'),(latent,teacher,image)):
            item[key] = value[0].detach().cpu()
            if device.type == 'cuda':item[key] = item[key].pin_memory()
    return sum(x.numel()*x.element_size() for item in data.items
               for key,x in item.items() if key.startswith('_'))


def save_preview(directory,index,imgs,rgb,relative,relative_gt,labels,gt_labels,seg_rgb):
    from pathlib import Path
    from PIL import Image,ImageDraw,ImageFont
    from uni3r.depth_colormap import relative_depth_to_rgb
    from uni3r.datasets.semantic_prompt import SCANNET20_COLORS
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    def image(x):
        return Image.fromarray((x.detach().float().cpu().clamp(0,1).numpy()*255).round().astype('uint8'))
    def appearance(x):return image(((x+1)/2).movedim(0,-1))
    def depth(x):return image(relative_depth_to_rgb(x.detach().cpu()))
    table=torch.tensor([(0,0,0),*SCANNET20_COLORS])/255.
    def semantic(x):return image(table[x.detach().cpu().long()])
    tiles=[
        ('Observed RGB 1',appearance(imgs[0])),('Observed RGB 2',appearance(imgs[1])),
        ('Target RGB GT',appearance(imgs[2])),('Target RGB prediction',appearance(rgb[2])),
        ('Observed 1 GT relative depth',depth(relative_gt[0])),('Observed 1 predicted relative depth',depth(relative[0])),
        ('Target GT relative depth',depth(relative_gt[2])),('Target predicted relative depth',depth(relative[2])),
        ('Observed 1 GT segmentation',semantic(gt_labels[0])),('Observed 1 generated SegRGB',appearance(seg_rgb[0])),
        ('Target GT segmentation',semantic(gt_labels[2])),('Target generated SegRGB',appearance(seg_rgb[2])),
        ('Observed 2 GT classes',semantic(gt_labels[1])),('Observed 2 decoded classes',semantic(labels[1])),
        ('Target GT classes',semantic(gt_labels[2])),('Target decoded classes',semantic(labels[2]))]
    width,height=288,286
    canvas=Image.new('RGB',(width*4,height*4+64),'white');draw=ImageDraw.Draw(canvas)
    try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
    except OSError:font=ImageFont.load_default()
    draw.text((12,8),f'Fixed training trio {index}: fitting diagnostic, not test/generalization',fill='black',font=font)
    draw.text((12,30),'Depth shown in raw relative units; GT only supplies losses, metrics and this display.',fill='black',font=font)
    for i,(title,tile) in enumerate(tiles):
        x=(i%4)*width;y=64+(i//4)*height
        draw.text((x+8,y+3),title,fill='black',font=font)
        canvas.paste(tile.resize((256,256)),(x+16,y+24))
    canvas.save(directory/f'trio-{index:05d}.png')
