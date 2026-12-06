"""Audit and report H2: robustness to doubled training radius on WRN-28-10."""

import argparse
import ast
from contextlib import redirect_stdout
from datetime import datetime, timezone
import csv
import hashlib
from importlib.metadata import version
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
import statistics
import sys

PROJECT = Path(__file__).resolve().parent
if (PROJECT / '.analysis_deps').is_dir():
    sys.path.append(str(PROJECT / '.analysis_deps'))
ARCH = 'WideResNet28x10Standard'
RADII = (.2, .4)
OPTIMIZERS = ('SAM', 'FriendlySAM')
METRICS = ('train loss', 'train err', 'test loss', 'test err', 'time')
HYPOTHESIS = ('For WideResNet-28-10 trained on CIFAR-100 for 200 epochs, increasing '
              'the training perturbation radius from 0.2 to 0.4 produces a smaller '
              'decrease in final test accuracy with F-SAM than with SAM.')
PROTOCOL = 'H3_WRN28x10_radius_v1'
TRAINING_SOURCES = ('train.py', 'utils.py', 'models/wide_resnet.py')
LABELS = {'SAM': 'SAM', 'FriendlySAM': 'F-SAM'}
DECISIONS = {
    'pending': 'Pending: all requested matched four-run comparisons are not yet verified',
    'preliminary_support': 'Preliminary descriptive support for H2',
    'preliminary_not_supported': 'H2 is not supported by the observed radius response',
    'no_observed_difference': 'No observed difference in radius-induced accuracy change',
    'supports_H2': 'Evidence supporting H2 under the stated assumptions',
    'opposes_H2': 'Evidence against the predicted radius-robustness advantage',
    'inconclusive': 'Inconclusive: the 95% paired interval includes zero',
}
_VERIFIED = {}
_INITIALS = {}
LOAD_ERRORS = (ValueError, SyntaxError, RuntimeError, KeyError, TypeError, OSError,
               EOFError, pickle.UnpicklingError)


def expected_config(optimizer, seed, rho):
    return dict(protocol=PROTOCOL, arch=ARCH, dataset='CIFAR100', optimizer=optimizer,
                seed=seed, rho=rho, epochs=200, batch_size=128, lr=.05, momentum=.9,
                weight_decay=.001, schedule='cosine', cutout=True, pretrained=False,
                sigma=1. if optimizer == 'FriendlySAM' else None,
                lmbda=.9 if optimizer == 'FriendlySAM' else None,
                train_images=50000, test_images=10000,
                normalization=dict(mean=[.4914,.4822,.4465],std=[.2023,.1994,.2010]),
                residual_units_per_group=4, dropout=0.)


def run_directory(root, optimizer, seed, rho):
    if optimizer not in OPTIMIZERS or rho not in RADII or seed < 0:
        raise ValueError('H2 fixes SAM/FriendlySAM and radii 0.2/0.4 with nonnegative seeds')
    return Path(root) / optimizer / f'seed{seed}' / f'rho{rho:.1f}'


def sha256(path):
    digest=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_run(root, optimizer, seed, rho, command):
    directory=run_directory(root,optimizer,seed,rho)
    config=expected_config(optimizer,seed,rho)
    config.update(command=command,started_utc=datetime.now(timezone.utc).isoformat(),
                  data_root=str((PROJECT/'datasets').resolve()),
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  packages={name:version(name) for name in ('torch','torchvision','timm','numpy','Pillow')},
                  source_sha256={name:sha256(PROJECT/name) for name in
                                 ('train.py','utils.py','models/wide_resnet.py','evaluate_h2.py','run_h2.sh')})
    directory.mkdir(parents=True,exist_ok=False)
    (directory/'run_config.json').write_text(json.dumps(config,indent=2)+'\n')
    return directory


def inspect_run(root, optimizer, seed, rho, verify=True):
    directory=run_directory(root,optimizer,seed,rho)
    record=dict(optimizer=optimizer,seed=seed,rho=rho,directory=str(directory),
                status='missing',detail='Not started',completed_epochs=0,
                final_accuracy_pct=None,final_test_loss=None,training_hours=None,
                checkpoint_sha256=None,curves={})
    if not directory.exists(): return record
    if not directory.is_dir():
        record.update(status='invalid',detail='Run path must be a directory')
        return record
    if not any(directory.iterdir()): return record
    record.update(status='incomplete',detail='Run has not passed the completion audit')
    try:
        config=json.loads((directory/'run_config.json').read_text())
        for key,value in expected_config(optimizer,seed,rho).items():
            if key not in config or config[key]!=value:
                raise ValueError(f'Protocol mismatch: {key}')
        if not config.get('data_root'): raise ValueError('Missing data-root provenance')
        record['data_root']=config['data_root']
        record['source_sha256']=config.get('source_sha256',{})
        if not isinstance(record['source_sha256'],dict):raise ValueError('Invalid source hashes')
        if any(not isinstance(record['source_sha256'].get(name),str) or
               not re.fullmatch(r'[0-9a-f]{64}',record['source_sha256'].get(name,''))
               for name in TRAINING_SOURCES):
            raise ValueError('Missing training-source hashes')
        log=directory/'log'
        if not log.is_file(): return record
        text=log.read_text()
        starts=list(re.finditer(r'^save dir:',text,re.MULTILINE))
        if starts:text=text[starts[-1].start():]
        epochs=re.findall(r'^Total time for epoch \[(\d+)\]',text,re.MULTILINE)
        record['completed_epochs']=len(epochs)
        curves={}
        for name in METRICS:
            matches=re.findall(r'^'+re.escape(name)+r':\s*(.*)$',text,re.MULTILINE)
            if matches:
                values=ast.literal_eval(matches[-1])
                if not isinstance(values,list) or any(isinstance(v,bool) or not isinstance(v,(int,float))
                                                     or not math.isfinite(v) or v<0 for v in values):
                    raise ValueError(f'Invalid metric array: {name}')
                curves[name]=values
        record['curves']=curves
        checkpoint=directory/'checkpoints/model.th'
        initial=directory/'checkpoints/0.pt'
        if not checkpoint.is_file() or not initial.is_file() or len(curves)!=len(METRICS):return record
        if not checkpoint.stat().st_size or not initial.stat().st_size:return record
        if any(len(v)!=200 for v in curves.values()):raise ValueError('Expected 200 values in every final metric array')
        if epochs!=[str(i) for i in range(200)]:raise ValueError('Expected exactly epochs 0 through 199')
        if not re.search(r'Start training:\s+0\s+->\s+200\b',text):raise ValueError('Expected training from scratch for 200 epochs')
        header=text.split('Start training:')[0]
        for token in (f'Model: {ARCH}','cifar100 dataset!','cutout: True',f'optimizer: {optimizer}'):
            if token not in header:raise ValueError(f'Missing log setting: {token}')
        for count in (391,50000):
            if not re.search(r'^'+str(count)+r'\s*$',header,re.MULTILINE):raise ValueError('Expected batch 128 and all 50000 training images')
        for key,value in [('rho',rho),('lr',.05),('momentum',.9),('weight_decay',.001)]:
            match=re.search(r'^\s+'+key+r':\s*(\S+)',header,re.MULTILINE)
            if match is None or not math.isclose(float(match[1]),value):raise ValueError(f'Incorrect {key}')
        if optimizer=='FriendlySAM':
            match=re.search(r'FriendlySAM sigma:\s*(\S+)\s+lambda:\s*(\S+)',header)
            if match is None or not math.isclose(float(match[1]),1.) or not math.isclose(float(match[2]),.9):
                raise ValueError('Expected F-SAM sigma 1 and lambda 0.9')
        # The historical loop prints the LR at each epoch. Its expected cosine
        # sequence identifies the schedule without changing the shared trainer.
        lrs=re.findall(r'^current lr\s+(\S+)',text,re.MULTILINE)
        if len(lrs)!=200:raise ValueError('Missing cosine learning-rate trace')
        for epoch,value in enumerate(lrs):
            expected=.05*.5*(1+math.cos(epoch/200*math.pi))
            if not math.isclose(float(value),expected,rel_tol=1e-5,abs_tol=1e-10):
                raise ValueError('Learning-rate trace is not the fixed cosine schedule')
        for metric in ('train err','test err'):
            if any(not 0<=v<=1 for v in curves[metric]):raise ValueError('Error rates must be fractions in [0,1]')
        accuracy=100*(1-curves['test err'][-1])
        validations=re.findall(r'^ \* Prec@1\s+([\d.]+)',text,re.MULTILINE)
        if len(validations)!=200 or abs(float(validations[-1])-accuracy)>.001:
            raise ValueError('Final error array and logged validation accuracy disagree')
        if verify:
            import torch
            from types import SimpleNamespace
            from utils import get_model
            signature=tuple((str(path.resolve()),path.stat().st_mtime_ns,path.stat().st_size)
                            for path in (checkpoint,initial))
            if signature not in _VERIFIED:
                with redirect_stdout(io.StringIO()):
                    model=get_model(SimpleNamespace(arch=ARCH,datasets='CIFAR100'))
                state=torch.load(checkpoint,map_location='cpu',weights_only=True)
                model.load_state_dict(state['state_dict'],strict=True)
                initial_state=torch.load(initial,map_location='cpu',weights_only=True)
                model.load_state_dict(initial_state,strict=True)
                _VERIFIED[signature]=dict(checkpoint_sha256=sha256(checkpoint),
                                          initial_sha256=sha256(initial),
                                          parameter_count=sum(p.numel() for p in model.parameters()))
            record.update(_VERIFIED[signature])
        record.update(status='complete',detail='Protocol, final metrics and architecture checkpoints verified',
                      final_accuracy_pct=accuracy,final_test_loss=curves['test loss'][-1],
                      training_hours=sum(curves['time'])/3600,log_sha256=sha256(log),
                      checkpoint_sha256=record.get('checkpoint_sha256') or sha256(checkpoint))
    except LOAD_ERRORS as error:
        record.update(status='invalid',detail=str(error))
    return record


def initial_fingerprint(path):
    """Hash tensors, not serialization details, to compare model initializations."""
    import torch
    signature=(str(path.resolve()),path.stat().st_mtime_ns,path.stat().st_size)
    if signature not in _INITIALS:
        state=torch.load(path,map_location='cpu',weights_only=True)
        if not isinstance(state,dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
            raise ValueError('Initial checkpoint is not a tensor state dictionary')
        digest=hashlib.sha256()
        for name in sorted(state):
            tensor=state[name].detach().cpu().contiguous()
            digest.update(json.dumps([name,str(tensor.dtype),list(tensor.shape)]).encode())
            digest.update(tensor.numpy().tobytes())
        _INITIALS[signature]=digest.hexdigest()
    return _INITIALS[signature]


def seed_results(records, seeds):
    results=[]
    for seed in seeds:
        row=dict(seed=seed,status='pending',initialization_match=None,
                 sam_reference=None,sam_large=None,fsam_reference=None,fsam_large=None,
                 sam_drop_pp=None,fsam_drop_pp=None,robustness_advantage_pp=None,
                 baseline_fsam_minus_sam_pp=None,large_fsam_minus_sam_pp=None)
        runs={(r['optimizer'],r['rho']):r for r in records if r['seed']==seed and r['status']=='complete'}
        if len(runs)==4:
            quartet=[runs[(opt,rho)] for opt in OPTIMIZERS for rho in RADII]
            if len({r.get('data_root') for r in quartet})!=1 or not quartet[0].get('data_root'):
                row['status']='invalid_data_match'
            elif len({r.get('checkpoint_sha256') for r in quartet})!=4:
                row['status']='invalid_checkpoint_reuse'
            elif any(tuple(r.get('source_sha256',{}).get(k) for k in TRAINING_SOURCES)!=
                     tuple(quartet[0].get('source_sha256',{}).get(k) for k in TRAINING_SOURCES) for r in quartet):
                row['status']='invalid_source_match'
            else:
                try:
                    same=len({initial_fingerprint(Path(r['directory'])/'checkpoints/0.pt') for r in quartet})==1
                    row['initialization_match']=same
                    row['status']='complete' if same else 'invalid_initialization'
                except LOAD_ERRORS:
                    row.update(status='invalid_initialization',initialization_match=False)
                if row['status']=='complete':
                    a=runs[('SAM',.2)]['final_accuracy_pct'];b=runs[('SAM',.4)]['final_accuracy_pct']
                    c=runs[('FriendlySAM',.2)]['final_accuracy_pct'];d=runs[('FriendlySAM',.4)]['final_accuracy_pct']
                    row.update(sam_reference=a,sam_large=b,fsam_reference=c,fsam_large=d,
                               sam_drop_pp=a-b,fsam_drop_pp=c-d,robustness_advantage_pp=(a-b)-(c-d),
                               baseline_fsam_minus_sam_pp=c-a,large_fsam_minus_sam_pp=d-b)
        results.append(row)
    return results


def summarize(rows):
    effects=[r['robustness_advantage_pp'] for r in rows if r['status']=='complete']
    mean=statistics.mean(effects) if effects else None
    sd=statistics.stdev(effects) if len(effects)>1 else None
    low=high=None
    if len(effects)>=3 and sd>0:
        from scipy.stats import t
        margin=float(t.ppf(.975,len(effects)-1))*sd/math.sqrt(len(effects))
        low,high=mean-margin,mean+margin
    decision='pending'
    if rows and len(effects)==len(rows):
        if low is not None:
            decision='supports_H2' if low>0 else ('opposes_H2' if high<0 else 'inconclusive')
        else:
            decision='preliminary_support' if mean>0 else ('no_observed_difference' if mean==0 else 'preliminary_not_supported')
    return dict(protocol=PROTOCOL,hypothesis=HYPOTHESIS,decision=decision,
                n_requested_seeds=len(rows),n_complete_seeds=len(effects),mean_robustness_advantage_pp=mean,
                sample_sd_pp=sd,ci95_low_pp=low,ci95_high_pp=high,
                statistical_interval_assessed=low is not None,
                primary_endpoint='(SAM accuracy at rho=.2 minus at .4) minus (F-SAM accuracy at .2 minus at .4)',
                statistical_unit='Matched quartet of four trained models per independent training seed',
                scope='Two fixed radii on standard-depth WRN-28-10; final epoch; CIFAR-100',
                assumptions='Inference assumes independent training seeds and approximately normal paired radius-response differences. '
                            'The interval describes training variability conditional on this fixed test set. '
                            'It is estimated only with at least three complete seeds and nonzero sample SD.')


def write_csv(path,rows,fields=None):
    with open(path,'w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields or list(rows[0]),extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def figures(records,seeds,output):
    available=[r for r in records if r['status']=='complete']
    # Remove only this script's old figures, so pending studies cannot show stale results.
    names=('H2_radius_accuracy.png','H2_radius_drop.png','H2_learning_curves.png')
    for name in names:(output/name).unlink(missing_ok=True)
    if not available:return []
    os.environ.setdefault('MPLCONFIGDIR','/tmp/fsam-h2-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'SAM':'#2878b5','FriendlySAM':'#e28c26'}
    fig,ax=plt.subplots(figsize=(7,5))
    for opt in OPTIMIZERS:
        means=[];errors=[]
        for rho in RADII:
            values=[r['final_accuracy_pct'] for r in available if r['optimizer']==opt and r['rho']==rho]
            means.append(statistics.mean(values) if values else math.nan)
            errors.append(statistics.stdev(values) if len(values)>1 else 0)
        ax.plot(RADII,means,'o-',label=LABELS[opt],color=colors[opt])
        for rho,mean,error in zip(RADII,means,errors):
            if math.isfinite(mean):
                if error:ax.errorbar(rho,mean,yerr=error,capsize=4,color=colors[opt])
    ax.set(xlabel='Training perturbation radius rho',ylabel='Final CIFAR-100 test accuracy (%)',
           title='H2: WRN-28-10 radius response',xticks=RADII,xlim=(.17,.43))
    ax.grid(alpha=.25);ax.legend()
    fig.text(.04,.02,'Available completed runs; error bars = training-seed SD when n > 1. Missing radii are not zero.',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(output/names[0],dpi=300);plt.close(fig)
    produced=[names[0]]
    valid=[r for r in seeds if r['status']=='complete']
    if valid:
        fig,ax=plt.subplots(figsize=(6,4.5))
        for index,(key,opt) in enumerate([('sam_drop_pp','SAM'),('fsam_drop_pp','FriendlySAM')]):
            values=[r[key] for r in valid];mean=statistics.mean(values)
            sd=statistics.stdev(values) if len(values)>1 else None
            ax.bar(index,mean,yerr=sd,capsize=4,color=colors[opt])
            ax.annotate(f'{mean:+.3f} pp',(index,mean),xytext=(0,7 if mean>=0 else -15),
                        textcoords='offset points',ha='center')
        ax.set(xticks=[0,1],xticklabels=['SAM','F-SAM'],ylabel='Accuracy at rho=.2 minus accuracy at rho=.4 (pp)',
               title=f'Radius-induced accuracy change; n={len(valid)} seeds')
        ax.axhline(0,color='black',linewidth=.8);ax.margins(y=.25);ax.grid(axis='y',alpha=.25)
        fig.tight_layout();fig.savefig(output/names[1],dpi=300);plt.close(fig);produced.append(names[1])
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for row in available:
        label=f"{LABELS[row['optimizer']]}, rho={row['rho']}, seed={row['seed']}"
        style='-' if row['rho']==.2 else '--'
        axes[0].plot(range(1,201),[100*(1-v) for v in row['curves']['test err']],style,
                     color=colors[row['optimizer']],label=label,alpha=.8)
        axes[1].plot(range(1,201),row['curves']['train loss'],style,color=colors[row['optimizer']],label=label,alpha=.8)
    for ax,ylabel in zip(axes,['Test accuracy (%)','Training cross-entropy']):
        ax.set(xlabel='Epoch',ylabel=ylabel);ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(output/names[2],dpi=300);plt.close(fig);produced.append(names[2])
    return produced


def write_report(records,rows,summary,args,plots):
    def fmt(v):return 'pending' if v is None else f'{v:.3f}'
    text=['# H2: robustness to perturbation radius across architectures','',f'> **H2:** {HYPOTHESIS}','',
          '## Conclusion','',f"**{DECISIONS[summary['decision']]}**.",'',
          f"Verified seed comparisons: {summary['n_complete_seeds']}/{summary['n_requested_seeds']}.",'']
    if summary['mean_robustness_advantage_pp'] is None:
        text += ['The primary robustness effect is not yet available.','']
    else:
        text += [f"Mean robustness advantage: **{summary['mean_robustness_advantage_pp']:+.3f} pp**.",'']
    if summary['ci95_low_pp'] is not None:
        text += [f"95% paired t interval: [{summary['ci95_low_pp']:.3f}, {summary['ci95_high_pp']:.3f}] pp. "
                 f"Training-seed SD: {summary['sample_sd_pp']:.3f} pp.",'']
    else:
        text += ['No training-seed confidence interval is available. One seed is a descriptive comparison; '
                 'three or more complete seeds with nonzero sample SD are needed for this report’s interval.','']
    text += ['A reference-radius accuracy advantage alone does not test radius robustness. Missing larger-radius '
             'runs leave H2 pending. No result is inferred from a different architecture or the earlier corruption study.','',
             '## Rationale and hypothesis construction','',
             'Li et al. report reduced radius sensitivity in Section 6.3.2 and show ResNet-18 training curves '
             'in Appendix A6. Their paper already evaluates WRN-28-10 at its usual radius. This experiment '
             'extends the radius-change comparison to WRN-28-10, rather than claiming its first evaluation '
             'with F-SAM. The prediction is restricted to increasing rho from 0.2 to 0.4.','',
             'For method m and seed i, define D(m,i) = accuracy(m,i,0.2) − accuracy(m,i,0.4). '
             'The primary effect is T(i) = D(SAM,i) − D(F-SAM,i). Positive T means that F-SAM retains '
             'more accuracy under the prescribed increase in radius. This also equals the F-SAM–SAM '
             'accuracy gap at 0.4 minus that gap at 0.2. Negative drops mean accuracy improved; they '
             'are retained rather than clipped to zero.','',
             '## Fixed protocol','',
             'Standard-depth WideResNet-28-10 (four residual units in each of three groups), CIFAR-100 '
             'train/test splits 50,000/10,000; SAM and F-SAM at rho 0.2 and 0.4. Each configuration '
             'starts from random weights and trains 200 epochs with batch 128, LR 0.05, cosine schedule, '
             'momentum 0.9, weight decay 0.001, flipping, cropping, normalization and Cutout. F-SAM sigma '
             'is 1 and lambda is 0.9, fixed across radii. No pretrained initialization. Final epoch is '
             'the selected endpoint. The radius is used during training; each radius requires a separate run.','',
             'The architecture key is `WideResNet28x10Standard`. The older key `WideResNet28x10` adds '
             'an extra residual unit per group; its historical checkpoints are preserved but excluded '
             'from this standard-depth study. H2 uses a separate training root and protocol metadata.','',
             '## Run status and measured results','',
             '| Seed | Optimizer | Radius | Status | Final test accuracy (%) | Test loss | Training hours |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for r in records:
        text.append(f"| {r['seed']} | {LABELS[r['optimizer']]} | {r['rho']:.1f} | {r['status']} | "
                    f"{fmt(r['final_accuracy_pct'])} | {fmt(r['final_test_loss'])} | {fmt(r['training_hours'])} |")
    text += ['', 'Training hours exclude validation, checkpointing and other overhead.', '',
             '| Seed | SAM drop (pp) | F-SAM drop (pp) | T: SAM drop − F-SAM drop (pp) | Initialization match | Status |',
             '| --- | --- | --- | --- | --- | --- |']
    for r in rows:
        initialization='pending' if r['initialization_match'] is None else str(r['initialization_match'])
        text.append(f"| {r['seed']} | {fmt(r['sam_drop_pp'])} | {fmt(r['fsam_drop_pp'])} | "
                    f"{fmt(r['robustness_advantage_pp'])} | {initialization} | {r['status']} |")
    for name in plots:
        link=os.path.relpath(args.output_dir/name,args.report.parent)
        text += ['',f'![{name}]({link})','']
    text += ['', '## Writing the results','',
             'After completing all four configurations for each requested seed, use: “On WRN-28-10, '
             'increasing rho from 0.2 to 0.4 changed SAM accuracy from [a]% to [b]% and F-SAM '
             'accuracy from [c]% to [d]%. The corresponding drops were [D_SAM] and [D_FSAM] '
             'percentage points. F-SAM’s radius-robustness advantage was [T] pp across [n] '
             'training seeds [with a 95% paired interval of L to U, when estimable]. These '
             'results [provide preliminary support / support / are inconclusive / oppose] H2.” '
             'Replace every bracket using measured values.','',
             'If T is positive for one seed, describe preliminary support for this radius increase. '
             'If T is zero or negative, the directional prediction is not supported by that observation. '
             'With an estimated interval, an interval above zero supports H2, below zero opposes it, '
             'and one spanning zero is inconclusive, conditional on the statistical assumptions. '
             'Do not substitute a favorable single-radius accuracy gap for the primary interaction.','',
             '## Limits and reproducibility','',summary['assumptions'],'',
             'The reference radius is fixed, not assumed optimal for WRN. A two-radius test does not '
             'establish low sensitivity over a full radius sweep, all architectures, or all datasets. '
             'This is a controlled extension, not a bit-for-bit reproduction of the published numbers. '
             'Settings must not be changed after inspecting test results. The inherited trainer evaluates '
             'the test set each epoch; disclose this and use the final checkpoint, not historical '
             '`best_prec1`. A training-derived validation split would strengthen a future confirmatory study.','',
             'The statistical unit is one independent seed’s matched quartet, not four independent '
             'replications or 10,000 independent training trials. The analyzer verifies metadata, '
             '200 completed epochs, optimizer settings, cosine trace, final metrics, strict checkpoint '
             'shapes, distinct final weights, and identical initial tensors across all four runs. '
             'Matching initialization and saved settings do not independently reconstruct historical '
             'minibatch order or augmentation draws.','',
             f"See [H2_README.md](H2_README.md). Machine-readable outputs: `{args.output_dir}`. "
             'No training or dataset download is launched by this report command.','',
             '## References','',
             '- [Li et al. (2024), Friendly Sharpness-Aware Minimization, Sections 6.1 and 6.3.2 and Appendix A6](https://arxiv.org/html/2403.12350v1).',
             '- [Wide Residual Networks: original depth and group construction](https://github.com/szagoruyko/wide-residual-networks/blob/master/models/wide-resnet.lua).','']
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text('\n'.join(text))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/H2_radius'))
    parser.add_argument('--output-dir',type=Path,default=Path('reports/h2_radius'))
    parser.add_argument('--report',type=Path,default=Path('H2_REPORT.md'))
    parser.add_argument('--seeds',nargs='+',type=int,default=[1])
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--no-plots',action='store_true')
    parser.add_argument('--check-run',action='store_true')
    parser.add_argument('--optimizer',choices=OPTIMIZERS)
    parser.add_argument('--rho',type=float,choices=RADII)
    args=parser.parse_args(argv)
    if not args.seeds or len(set(args.seeds))!=len(args.seeds) or min(args.seeds)<0:
        parser.error('Seeds must be distinct nonnegative integers')
    if args.threads<1:parser.error('Threads must be positive')
    # Missing-run inspection and dry-run planning need no torch/CUDA imports.
    if any(run_directory(args.root,opt,seed,rho).exists() for opt in OPTIMIZERS for seed in args.seeds for rho in RADII):
        import torch
        torch.set_num_threads(args.threads)
    if args.check_run:
        if args.optimizer is None or args.rho is None or len(args.seeds)!=1:
            parser.error('--check-run needs --optimizer, --rho and one seed')
        row=inspect_run(args.root,args.optimizer,args.seeds[0],args.rho)
        print(f"{args.optimizer} seed={args.seeds[0]} rho={args.rho}: {row['status']}: {row['detail']}")
        return 0 if row['status']=='complete' else (3 if row['status']=='missing' else 4)
    records=[inspect_run(args.root,opt,seed,rho) for seed in args.seeds for opt in OPTIMIZERS for rho in RADII]
    rows=seed_results(records,args.seeds)
    summary=summarize(rows)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    write_csv(args.output_dir/'run_results.csv',records,[k for k in records[0] if k!='curves'])
    write_csv(args.output_dir/'seed_results.csv',rows)
    (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (args.output_dir/'run_audit.json').write_text(json.dumps(records,indent=2)+'\n')
    plots=[] if args.no_plots else figures(records,rows,args.output_dir)
    write_report(records,rows,summary,args,plots)
    print(f"H2: {summary['n_complete_seeds']}/{len(rows)} verified seed comparisons; {summary['decision']}; report: {args.report}")
    return 0


if __name__=='__main__':
    sys.exit(main())
