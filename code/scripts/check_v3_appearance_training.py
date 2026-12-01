"""CPU checks for real CLI, strict weight loading and micro-batch backward code."""
import argparse
import ast
import contextlib
import copy
import io
import math
from pathlib import Path
import sys

import torch


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default=str(Path(__file__).resolve().parents[1]))
    args=parser.parse_args()
    path=Path(args.root)/'scripts/train_v3.py'
    tree=ast.parse(path.read_text())
    names={'parse_args','microbatch_slices','validate_trainable_state'}
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    ns=dict(argparse=argparse,math=math,torch=torch)
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),str(path),'exec'),ns)
    def cli(*tokens):
        before=sys.argv
        try:
            sys.argv=['train_v3.py',*tokens]
            with contextlib.redirect_stderr(io.StringIO()):return ns['parse_args']()
        finally:sys.argv=before
    assert not cli().appearance_recovery and cli().lpips_weight==0
    common=['--appearance-recovery','--batch-size','8','--micro-batch-size','4',
            '--wan-lr','2.5e-6','--v3-lr','2.5e-5']
    for extra in [[],['--lpips-weight','.1'],['--init-from','model.pt'],['--resume','last.pt']]:
        parsed=cli(*common,*extra)
        assert parsed.batch_size==8 and parsed.micro_batch_size==4
    for bad in [['--resume','a','--init-from','b'],['--batch-size','8','--micro-batch-size','3'],
                ['--lpips-weight','nan'],['--lpips-weight','-1'],['--batch-size','0'],
                ['--appearance-recovery','--wan-lr','1e-8'],
                ['--appearance-recovery','--lr-patience','4']]:
        try:cli(*bad)
        except SystemExit as e:assert e.code==2
        else:raise AssertionError(f'Invalid configuration accepted: {bad}')
    # Execute the actual backward expression from the production loop.
    main_fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    micro_loop=next(n for n in ast.walk(main_fn) if isinstance(n,ast.For) and
                    isinstance(n.target,ast.Tuple) and any(isinstance(x,ast.Name) and x.id=='micro_start' for x in n.target.elts))
    calls=[ast.unparse(n.func) for n in ast.walk(micro_loop) if isinstance(n,ast.Call)]
    assert not any(n.endswith('.zero_grad') or n=='optimizer.step' for n in calls)
    backward=next(n for n in ast.walk(micro_loop) if isinstance(n,ast.Expr) and
                  isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='backward')
    code=compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(backward)],type_ignores=[])),str(path),'exec')
    torch.manual_seed(7)
    model=torch.nn.Linear(3,2,bias=False)
    reference=copy.deepcopy(model)
    x,y=torch.randn(10,3),torch.randn(10,2)
    full=(reference(x)-y).square().mean();full.backward()
    optimizer=torch.optim.SGD(model.parameters(),lr=.05)
    optimizer.zero_grad(set_to_none=True)
    bounds=ns['microbatch_slices'](10,4)
    assert bounds==[(0,4),(4,8),(8,10)]
    assert ns['microbatch_slices'](8,0)==[(0,8)]
    for begin,end in bounds:
        total=(model(x[begin:end])-y[begin:end]).square().mean()
        exec(code,dict(total=total,fraction=(end-begin)/len(x)))
    assert torch.allclose(model.weight.grad,reference.weight.grad,atol=1e-6)
    optimizer.step()
    expected=reference.weight.detach()-.05*reference.weight.grad
    assert torch.allclose(model.weight,expected,atol=1e-6)
    # Reject incomplete or incompatible LoRA state before the shared loader can skip it.
    validate=ns['validate_trainable_state']
    state={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    validate(model,state)
    for invalid in [{},{'other':torch.zeros(1)},{'weight':torch.zeros(1)}]:
        try:validate(model,invalid)
        except ValueError:pass
        else:raise AssertionError('Invalid trainable weights accepted')
    print('PASS: CLI contracts, weighted micro-batch backward/update, strict weight loading; no GPU/model experiment')


if __name__=='__main__':main()
