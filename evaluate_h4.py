"""Audit and report H4: SGD/SAM/F-SAM training from scratch on SVHN."""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import version
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
import ast
import statistics
import sys


PROJECT = Path(__file__).resolve().parent
if (PROJECT / '.analysis_deps').is_dir():
    sys.path.append(str(PROJECT / '.analysis_deps'))
MODELS = ('resnet18', 'VGG16BN')
OPTIMIZERS = ('SGD', 'SAM', 'FriendlySAM')
DISPLAY = {'resnet18': 'ResNet-18', 'VGG16BN': 'VGG16-BN',
           'SGD': 'SGD', 'SAM': 'SAM', 'FriendlySAM': 'F-SAM'}
HYPOTHESIS = ('Under a fixed 200-epoch training protocol on SVHN, F-SAM achieves higher '
              'final test accuracy than SAM within each of two architectures trained from '
              'scratch: ResNet-18 and VGG16-BN. SGD is an additional reference baseline.')
METRICS = ('train loss', 'train err', 'test loss', 'test err', 'time')
_VERIFIED = {}


def expected_config(optimizer, seed, model="resnet18"):
    return dict(protocol='H4_SVHN_scratch_v1', dataset='SVHN', model=model,
                optimizer=optimizer, seed=seed, epochs=200, batch_size=128, initial_lr=.05,
                momentum=.9, weight_decay=.001, schedule='cosine', rho=None if optimizer=='SGD' else .1,
                sigma=None if optimizer=='SGD' else 1., lmbda=None if optimizer=='SGD' else .6, pretrained=False, cutout=False, train_split='train', test_split='test',
                use_extra=False, train_images=73257, test_images=26032,
                normalization=dict(mean=[.5]*3, std=[.5]*3), augmentation='none')


def run_directory(root, optimizer, seed, model='resnet18'):
    # Retain the paths of completed ResNet-18 SAM/F-SAM runs.
    settings = 'lr0.05' if optimizer == 'SGD' else '0.1_1_0.6'
    name = f'{optimizer}_plain_{settings}_200_{model}_bz128_wd0.001_SVHN_cosine_seed{seed}'
    return Path(root) / optimizer / 'SVHN' / model / name


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_run(root, optimizer, seed, data_root, command, model="resnet18"):
    directory = run_directory(root, optimizer, seed, model)
    directory.mkdir(parents=True, exist_ok=False)
    config = expected_config(optimizer, seed, model)
    config.update(data_root=str(data_root.resolve()), command=command,
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  package_versions={name:version(name) for name in
                                    ('torch','torchvision','timm','numpy','Pillow','scipy')},
                  source_sha256={name:sha256(PROJECT/name) for name in
                                 ('train.py','utils.py','run_h4.sh','evaluate_h4.py')})
    (directory/'run_config.json').write_text(json.dumps(config,indent=2)+'\n')
    return directory


def inspect_run(root, optimizer, seed, verify=True, model="resnet18"):
    directory = run_directory(root, optimizer, seed, model)
    record = dict(model=model, optimizer=optimizer, seed=seed, directory=str(directory), status='missing',
                  detail='Not started', final_test_accuracy_pct=None, final_test_loss=None,
                  completed_epochs=0, curves={}, checkpoint_sha256=None)
    if not directory.exists() or not any(directory.iterdir()):
        return record
    record.update(status='incomplete', detail='Training artifacts exist but completion is not verified')
    try:
        config_path = directory/'run_config.json'
        if not config_path.is_file():
            raise ValueError('Missing SVHN protocol metadata; do not reuse an unrelated checkpoint')
        config = json.loads(config_path.read_text())
        for key,value in expected_config(optimizer,seed,model).items():
            if config.get(key) != value:
                raise ValueError(f'Protocol mismatch: {key}')
        record['data_root'] = config['data_root']
        log = directory/'log'
        if not log.is_file():
            return record
        text = log.read_text()
        starts = list(re.finditer(r'^save dir:',text,re.MULTILINE))
        if starts:
            text = text[starts[-1].start():]
        record['completed_epochs'] = len(re.findall(r'^Total time for epoch \[\d+\]',text,re.MULTILINE))
        curves = {}
        for metric in METRICS:
            lines = re.findall(r'^'+re.escape(metric)+r':\s*(.*)$',text,re.MULTILINE)
            if lines:
                values = ast.literal_eval(lines[-1])
                if not isinstance(values,list) or any(not isinstance(x,(int,float)) or isinstance(x,bool)
                                                     or not math.isfinite(x) or x<0 for x in values):
                    raise ValueError(f'Invalid array: {metric}')
                curves[metric] = values
        record['curves'] = curves
        checkpoint = directory/'checkpoints/model.th'
        if not checkpoint.is_file() or not checkpoint.stat().st_size or len(curves) != len(METRICS):
            return record
        if any(len(x)!=200 for x in curves.values()):
            raise ValueError('Expected exactly 200 epochs in every final metric array')
        if re.findall(r'^Total time for epoch \[(\d+)\]',text,re.MULTILINE) != [str(i) for i in range(200)]:
            raise ValueError('Incomplete or repeated training epoch sequence')
        if re.search(r'Start training:\s+0\s+->\s+200\b',text) is None:
            raise ValueError('Expected training from epoch 0 to 200')
        header = text.split('Start training:')[0]
        for token in (f'Model: {model}', 'svhn dataset!', 'cutout: False', f'optimizer: {optimizer}'):
            if token not in header:
                raise ValueError(f'Missing expected log setting: {token}')
        if not re.search(r'^73257\s*$',header,re.MULTILINE):
            raise ValueError('Expected the complete official SVHN training split')
        settings = [('lr',.05),('momentum',.9),('weight_decay',.001)]
        if optimizer != 'SGD': settings.append(('rho',.1))
        for key,value in settings:
            match = re.search(r'^\s+'+key+r':\s*(\S+)',header,re.MULTILINE)
            if match is None or not math.isclose(float(match[1]),value):
                raise ValueError(f'Incorrect optimizer setting: {key}')
        match = re.search(r'^lambda:\s*(\S+)',header,re.MULTILINE)
        if optimizer != 'SGD' and (match is None or not math.isclose(float(match[1]),.6)):
            raise ValueError('Incorrect lambda')
        if optimizer == 'FriendlySAM':
            match = re.search(r'FriendlySAM sigma:\s*(\S+)',header)
            if match is None or not math.isclose(float(match[1]),1):
                raise ValueError('Incorrect F-SAM sigma')
        if any(not 0 <= value <= 1 for metric in ('train err','test err') for value in curves[metric]):
            raise ValueError('Expected fractional error rates')
        accuracy = 100*(1-curves['test err'][-1])
        validations = re.findall(r'^ \* Prec@1\s+([\d.]+)',text,re.MULTILINE)
        if len(validations)!=200 or abs(float(validations[-1])-accuracy)>.001:
            raise ValueError('Final test accuracy does not match validation output')
        if verify:
            import torch
            from types import SimpleNamespace
            from utils import get_model
            signature=(model,str(checkpoint.resolve()),checkpoint.stat().st_mtime_ns,checkpoint.stat().st_size)
            if signature not in _VERIFIED:
                state = torch.load(checkpoint,map_location='cpu',weights_only=True)
                with redirect_stdout(io.StringIO()):
                    network=get_model(SimpleNamespace(arch=model,datasets='SVHN'))
                network.load_state_dict(state['state_dict'],strict=True)
                _VERIFIED[signature]=sha256(checkpoint)
            record['checkpoint_sha256']=_VERIFIED[signature]
        record.update(status='complete',detail='SVHN protocol, final metrics, and checkpoint verified',
                      final_test_accuracy_pct=accuracy,final_test_loss=curves['test loss'][-1],
                      log_sha256=sha256(log))
    except (ValueError,SyntaxError,RuntimeError,KeyError,TypeError,OSError,EOFError,pickle.UnpicklingError) as error:
        record.update(status='invalid',detail=str(error))
    return record


def paired_results(records, seeds, models=None):
    """Compare optimizers only within the same architecture, data root, and seed."""
    import torch
    models = models or list(dict.fromkeys(r.get('model','resnet18') for r in records)) or list(MODELS)
    pairs=[]
    for model in models:
        for seed in seeds:
            methods={r['optimizer']:r for r in records if r.get('model','resnet18')==model
                     and r['seed']==seed and r['status']=='complete'}
            for treatment,baseline in [('FriendlySAM','SAM'),('FriendlySAM','SGD'),('SAM','SGD')]:
                row=dict(model=model,seed=seed,treatment=treatment,baseline=baseline,
                         primary=treatment=='FriendlySAM' and baseline=='SAM',
                         treatment_accuracy=None,baseline_accuracy=None,difference_pp=None,
                         initialization_match=None,status='pending')
                if treatment in methods and baseline in methods:
                    left,right=methods[treatment],methods[baseline]
                    row.update(treatment_accuracy=left['final_test_accuracy_pct'],
                               baseline_accuracy=right['final_test_accuracy_pct'])
                    if left.get('data_root')!=right.get('data_root'):
                        row['status']='invalid_data_pair'
                    else:
                        initial=[Path(r['directory'])/'checkpoints/0.pt' for r in (left,right)]
                        if not all(path.is_file() for path in initial):
                            row['status']='unverified_initialization'
                        else:
                            try:
                                states=[torch.load(path,map_location='cpu',weights_only=True) for path in initial]
                                valid=all(isinstance(v,dict) and v and all(torch.is_tensor(t) for t in v.values())
                                          for v in states)
                                same=bool(valid and states[0].keys()==states[1].keys() and
                                          all(torch.equal(states[0][k],states[1][k]) for k in states[0]))
                            except (ValueError,RuntimeError,OSError,EOFError,TypeError,pickle.UnpicklingError):
                                same=False
                            row.update(initialization_match=same,status='complete' if same else 'invalid_initialization')
                            if same:
                                row['difference_pp']=row['treatment_accuracy']-row['baseline_accuracy']
                pairs.append(row)
    return pairs


def effect_summary(rows):
    differences=[r['difference_pp'] for r in rows if r['status']=='complete']
    mean=statistics.mean(differences) if differences else None
    decision='pending'
    if rows and len(differences)==len(rows):
        decision='preliminary_support' if mean>0 else ('no_observed_difference' if mean==0 else 'not_supported')
    return dict(n_requested_pairs=len(rows),n_complete_pairs=len(differences),mean_difference_pp=mean,
                sample_sd_pp=statistics.stdev(differences) if len(differences)>1 else None,decision=decision)


def summarize(pairs):
    models=list(dict.fromkeys(r['model'] for r in pairs))
    primary=[r for r in pairs if r['primary']]
    by_model={model:effect_summary([r for r in primary if r['model']==model]) for model in models}
    decisions=[v['decision'] for v in by_model.values()]
    decision='pending'
    architecture_scope_complete=set(models)==set(MODELS)
    if architecture_scope_complete and decisions and 'pending' not in decisions:
        if all(d=='preliminary_support' for d in decisions): decision='preliminary_support'
        elif all(d=='no_observed_difference' for d in decisions): decision='no_observed_difference'
        elif 'preliminary_support' in decisions: decision='mixed_not_supported_overall'
        else: decision='not_supported'
    return dict(hypothesis=HYPOTHESIS,decision=decision,by_model=by_model,
                architecture_scope_complete=architecture_scope_complete,
                n_requested_pairs=len(primary),n_complete_pairs=sum(r['status']=='complete' for r in primary),
                n_requested_comparisons=len(pairs),n_complete_comparisons=sum(r['status']=='complete' for r in pairs),
                statistical_significance_assessed=False,
                primary_endpoint='Final-epoch SVHN test accuracy; 200 epochs; paired within architecture and seed',
                secondary_comparisons=['F-SAM minus SGD','SAM minus SGD'],
                scope_note='Architecture-specific effects; architectures are not pooled as training repetitions.')


def write_csv(path,rows,fields=None):
    with open(path,'w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields or list(rows[0]),extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def figures(records,pairs,output):
    complete=[r for r in records if r['status']=='complete']
    if not complete: return False
    os.environ.setdefault('MPLCONFIGDIR','/tmp/fsam-h4-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models=list(dict.fromkeys(r['model'] for r in records))
    colors={'SGD':'#777777','SAM':'#2878b5','FriendlySAM':'#f39c35'}
    fig,axes=plt.subplots(1,len(models),figsize=(6*len(models),4.8),squeeze=False)
    for ax,model in zip(axes[0],models):
        values=[]
        for index,opt in enumerate(OPTIMIZERS):
            found=[r['final_test_accuracy_pct'] for r in complete if r['model']==model and r['optimizer']==opt]
            if found:
                mean=statistics.mean(found)
                sd=statistics.stdev(found) if len(found)>1 else None
                ax.bar(index,mean,yerr=sd,capsize=4,color=colors[opt])
                values.append(mean)
                ax.annotate(f'{mean:.3f}% (n={len(found)})',(index,mean),xytext=(0,6),textcoords='offset points',ha='center',fontsize=9)
            else:
                ax.text(index,.5,'pending',transform=ax.get_xaxis_transform(),ha='center')
        ax.set(xticks=range(3),xticklabels=[DISPLAY[o] for o in OPTIMIZERS],
               title=DISPLAY[model],ylabel='Final SVHN test accuracy (%)',xlim=(-.6,2.6))
        if values: ax.set_ylim(max(0,min(values)-1),min(100,max(values)+.6))
        else: ax.set_ylim(0,100)
        ax.grid(axis='y',alpha=.25)
    fig.text(.03,.015,'Available runs only. Truncated y-axes; error bars = training-seed SD when n > 1; no statistical test.',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1))
    fig.savefig(output/'H4_final_accuracy.png',dpi=300)
    plt.close(fig)
    fig,axes=plt.subplots(len(models),2,figsize=(11,4*len(models)),squeeze=False)
    for index,model in enumerate(models):
        found=[r for r in complete if r['model']==model]
        for row in found:
            label=f"{DISPLAY[row['optimizer']]}, seed {row['seed']}"
            for axis,metric in zip(axes[index],('test err','test loss')):
                values=row['curves'][metric]
                if metric=='test err': values=[100*(1-x) for x in values]
                axis.plot(range(1,201),values,label=label,color=colors[row['optimizer']],alpha=.8)
        for axis,ylabel in zip(axes[index],('Test accuracy (%)','Test cross-entropy loss')):
            axis.set(xlabel='Epoch',ylabel=ylabel,title=DISPLAY[model])
            if found: axis.legend(fontsize=8)
            else: axis.text(.5,.5,'No completed runs',transform=axis.transAxes,ha='center')
            axis.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(output/'H4_test_curves.png',dpi=300)
    plt.close(fig)
    return True


def write_report(records,pairs,summary,args,has_plots):
    labels={'pending':'Pending: requested comparisons are not all complete and verified',
            'preliminary_support':'Preliminary descriptive support',
            'mixed_not_supported_overall':'Mixed evidence; H4 is not supported across both architectures',
            'not_supported':'Not supported by the observed accuracy differences',
            'no_observed_difference':'No observed accuracy advantage'}
    def display(value): return 'not available' if value is None else f'{value:.4f}'
    text=['# H4: optimizer comparison on SVHN','',f'> **H4:** {HYPOTHESIS}','',
          '## Conclusion','',f"**{labels[summary['decision']]}**.",'']
    for model,effect in summary['by_model'].items():
        difference=effect['mean_difference_pp']
        text += [f"- **{DISPLAY[model]}:** {labels[effect['decision']]}. "
                 f"F-SAM minus SAM = **{display(difference)} pp**, "
                 f"{effect['n_complete_pairs']}/{effect['n_requested_pairs']} verified seed pairs."]
    if not summary['architecture_scope_complete']:
        text += ['', 'This output covers only a subset of the two H4 architectures. '
                 'Run `python evaluate_h4.py` to assess the full architecture scope.']
    text += ['',f"Primary comparisons: {summary['n_complete_pairs']}/{summary['n_requested_pairs']} complete. "
             f"All requested pairwise comparisons: {summary['n_complete_comparisons']}/{len(pairs)} complete.",
             'A completed architecture result remains visible while other runs are pending. '
             'One training seed gives a descriptive comparison, not statistical confirmation.','',
             '## Research question and study status','',
             'This is an incremental evaluation of optimizer performance on street-view digits. '
             'The paper also investigates transfer learning by fine-tuning ImageNet-pretrained DeiT-small; '
             'here both architectures start from random weights and train entirely on SVHN. '
             'SVHN contains natural-scene images; this is not zero-shot CIFAR-to-SVHN transfer.','',
             'The ResNet-18 SAM/F-SAM runs were available before the scope was extended to a second '
             'architecture and SGD. The extension is exploratory, not a preregistered confirmation. '
             'The existing results are retained. New comparisons cannot retroactively change the '
             'original ResNet-18 observation, and architectures are never pooled as independent seeds.','',
             '## Fixed protocol','',
             'Full cropped SVHN train/test splits: 73,257 / 26,032; no extra split. '
             'ResNet-18 and VGG16-BN each have 10 outputs and use 200 epochs, batch 128, '
             'LR 0.05 with per-minibatch cosine scheduling, momentum 0.9, and weight decay 0.001. '
             'SGD uses one forward/backward pass; SAM and F-SAM use two, with radius 0.1. '
             'F-SAM uses sigma 1 and lambda 0.6. No pretrained weights, flips, crops, or Cutout. '
             'ToTensor plus mean/std (0.5,0.5,0.5) maps pixels to [-1,1]. '
             'Architecture definitions, including VGG dropout, are retained. These are fixed comparison '
             'settings, not independently optimized SVHN hyperparameters for each optimizer.','',
             '## Measured results','',
             '| Architecture | Seed | Optimizer | Status | Final accuracy (%) | Test loss | Training hours |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for row in records:
        hours=sum(row['curves']['time'])/3600 if row['status']=='complete' else None
        text.append(f"| {DISPLAY[row['model']]} | {row['seed']} | {DISPLAY[row['optimizer']]} | {row['status']} | "
                    f"{display(row['final_test_accuracy_pct'])} | {display(row['final_test_loss'])} | {display(hours)} |")
    text += ['', 'Training hours exclude evaluation and other overhead. Missing values are not zero.', '',
             '| Architecture | Seed | Comparison | Role | Accuracy difference (pp) | Initialization match | Status |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for row in pairs:
        comparison=f"{DISPLAY[row['treatment']]} − {DISPLAY[row['baseline']]}"
        role='primary' if row['primary'] else 'secondary'
        text.append(f"| {DISPLAY[row['model']]} | {row['seed']} | {comparison} | {role} | "
                    f"{display(row['difference_pp'])} | {row['initialization_match']} | {row['status']} |")
    if has_plots:
        text += ['', 'Figures include available completed runs and explicitly mark pending configurations.']
        for filename in ('H4_final_accuracy.png','H4_test_curves.png'):
            link=os.path.relpath(args.output_dir/filename,args.report.parent)
            text += ['',f'![{filename}]({link})','']
    text += ['', '## How to write the findings','',
             'For each architecture, report final accuracies for SGD, SAM, and F-SAM, then '
             'F-SAM minus SAM in percentage points. Give the separate F-SAM minus SGD and SAM minus SGD '
             'differences as baseline comparisons. Discuss test loss and curves as secondary evidence. '
             'H4 receives descriptive support across both architectures only when the mean primary '
             'difference is positive within each; mixed signs do not support that broader claim. '
             'A win against SGD alone does not establish a win against SAM.','',
             'Suggested wording after all runs: “On [architecture], SGD, SAM, and F-SAM achieved '
             '[x]%, [y]%, and [z]% final test accuracy. The F-SAM–SAM difference was [d] percentage '
             'points across [n] training seeds (SD [s], if n > 1). Across the two architectures, '
             'these results [provide preliminary support / provide mixed evidence / do not support] '
             'the directional prediction.” Replace brackets only with measured values.','',
             '## Limitations and reproducibility','',
             'A tiny difference can reflect training variability. This analysis supplies descriptive '
             'effects and sample SD across seeds, without significance tests. Default n=1 per configuration '
             'does not estimate training variability. Fixed equal epochs do not imply equal compute, '
             'and fixed hyperparameters do not establish superiority over separately tuned baselines. '
             'The inherited trainer evaluates the test set each epoch; use the final checkpoint, '
             'not the historical best accuracy, and do not tune against these test results. '
             'Independent repetitions and a training-derived validation split would strengthen inference. '
             'The same initialization is checked separately for each architecture and seed. VGG dropout '
             'and the different number of forward passes mean identical seeds do not guarantee identical '
             'minibatch orders or random trajectories across optimizers.','',
             f"See [H4_README.md](H4_README.md). Artifacts: `{args.output_dir}`. "
             '`model.th` is the final checkpoint; `best_prec1` is not the selected endpoint. '
             'Audits verify configuration, all 200 epochs, final metrics, model shape and hashes; '
             'pairwise effects require matching saved initial tensors.','',
             '- [Friendly Sharpness-Aware Minimization, Section 6.2](https://arxiv.org/html/2403.12350v1).',
             '- [SVHN dataset](https://ufldl.stanford.edu/housenumbers/).',
             '- [Torchvision SVHN](https://docs.pytorch.org/vision/0.15/generated/torchvision.datasets.SVHN.html).','']
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text('\n'.join(text))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results'))
    parser.add_argument('--output-dir',type=Path,default=Path('reports/h4_svhn'))
    parser.add_argument('--report',type=Path,default=Path('H4_REPORT.md'))
    parser.add_argument('--seeds',nargs='+',type=int,default=[1])
    parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    parser.add_argument('--no-plots',action='store_true')
    parser.add_argument('--check-run',action='store_true')
    parser.add_argument('--model',choices=MODELS,default='resnet18',help='Architecture for --check-run')
    parser.add_argument('--optimizer',choices=OPTIMIZERS)
    args=parser.parse_args(argv)
    if len(set(args.seeds))!=len(args.seeds) or any(x<0 for x in args.seeds):
        parser.error('Seeds must be distinct nonnegative integers')
    if len(set(args.models))!=len(args.models): parser.error('Models must be distinct')
    if args.check_run:
        if args.optimizer is None or len(args.seeds)!=1: parser.error('Specify optimizer and one seed')
        row=inspect_run(args.root,args.optimizer,args.seeds[0],model=args.model)
        print(f"{args.model} {args.optimizer} seed={args.seeds[0]} {row['status']}: {row['detail']}")
        return 0 if row['status']=='complete' else (3 if row['status']=='missing' else 4)
    rows=[inspect_run(args.root,opt,seed,model=model) for model in args.models for seed in args.seeds for opt in OPTIMIZERS]
    pairs=paired_results(rows,args.seeds,args.models)
    summary=summarize(pairs)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    write_csv(args.output_dir/'run_results.csv',rows,[key for key in rows[0] if key!='curves'])
    write_csv(args.output_dir/'pair_results.csv',pairs)
    (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (args.output_dir/'run_audit.json').write_text(json.dumps(rows,indent=2)+'\n')
    has_plots=not args.no_plots and figures(rows,pairs,args.output_dir)
    write_report(rows,pairs,summary,args,has_plots)
    print(f"H4: {summary['n_complete_pairs']}/{summary['n_requested_pairs']} verified primary pairs; "
          f"{summary['decision']}; report: {args.report}")
    return 0


if __name__=='__main__':
    sys.exit(main())
