"""Numerical/gradient equivalence of the memory optimizations; no GPU needed."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('losses',ROOT/'uni3r/losses_v3.py')
losses=importlib.util.module_from_spec(spec);spec.loader.exec_module(losses)
torch.set_num_threads(2)
torch.manual_seed(17)
colors=[tuple(x) for x in torch.randint(1,255,(20,3)).tolist()]


def reference(rgb):
    table=rgb.new_tensor([(0,0,0),*colors]).float()/255.
    pixel=((rgb.float()+1)*.5).movedim(-3,-1)
    return (-((pixel.unsqueeze(-2)-table).square().sum(-1))/.02).movedim(-1,-3)


for dtype in (torch.float32,torch.bfloat16):
    a=(torch.rand(2,3,3,9,11)*2-1).to(dtype).requires_grad_()
    b=a.detach().clone().requires_grad_()
    old=reference(a);new=losses.training_palette_logits(b,colors)
    torch.testing.assert_close(new,old,rtol=3e-5,atol=4e-5)
    # Inference arithmetic and exact ties retain the previous metric definition.
    assert torch.equal(losses.palette_logits(a,colors),old)
    torch.testing.assert_close(new.softmax(2),old.softmax(2),rtol=5e-5,atol=6e-6)
    labels=torch.randint(0,21,(2,3,9,11))
    old_loss=F.cross_entropy(old.flatten(0,1),labels.flatten(0,1),ignore_index=0)
    new_loss=losses.palette_ce_loss(b,labels,colors,logits=new)
    # Include the second semantic use: sharing must accumulate both gradients.
    teacher=torch.randn_like(old).softmax(2)
    old_loss=old_loss+.3*(old.softmax(2)-teacher).square().mean()
    new_loss=new_loss+.3*(new.softmax(2)-teacher).square().mean()
    old_loss.backward();new_loss.backward()
    torch.testing.assert_close(new_loss,old_loss,rtol=2e-5,atol=4e-5)
    torch.testing.assert_close(b.grad,a.grad,rtol=.003 if dtype==torch.bfloat16 else 5e-5,
                               atol=.001 if dtype==torch.bfloat16 else 2e-6)

zero=torch.zeros(1,3,3,5,7,requires_grad=True)
value=losses.palette_ce_loss(zero,torch.zeros(1,3,5,7,dtype=torch.long),colors,
                             logits=losses.training_palette_logits(zero,colors))
value.backward();assert value.item()==0 and torch.count_nonzero(zero.grad)==0

tree=ast.parse((ROOT/'uni3r/v3_inference.py').read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='text_context')
namespace={'torch':torch}
exec(compile(ast.Module(body=[node],type_ignores=[]),'<text_context>','exec'),namespace)


class CountingEmbedding:
    def __init__(self):self.copies=0;self.value=torch.randn(5,7)
    def to(self,device):self.copies+=1;return self.value.to(device)


source=CountingEmbedding();t5=SimpleNamespace(_v3_context=source)
first=namespace['text_context'](t5,torch.device('cpu'),8)
second=namespace['text_context'](t5,torch.device('cpu'),1)
assert source.copies==1 and len(first)==8 and len(second)==1
assert all(x.data_ptr()==second[0].data_ptr() for x in first)
assert torch.equal(second[0],source.value)
print('PASS train logits/loss/gradients, unchanged inference/ties, ignored classes, shared prompt cache')
