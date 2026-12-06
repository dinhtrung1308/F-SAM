#!/usr/bin/env python3
"""H3: inference-only directional weight sensitivity of existing SVHN models."""
import argparse
from contextlib import redirect_stdout
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
from statistics import mean, stdev
import sys
import time
from types import SimpleNamespace

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

PROJECT=Path(__file__).resolve().parent
if (PROJECT/'.analysis_deps').is_dir():sys.path.append(str(PROJECT/'.analysis_deps'))
HYPOTHESIS=('F-SAM-trained models exhibit a smaller mean increase in test cross-entropy '
            'under random, globally L2-normalized weight perturbations than SAM-trained models.')
PROTOCOL=dict(samples=2000,directions=10,radii=[.1,.5,1.,2.],seed=42,batch_size=128)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss=correct=total=0
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        logits=model(x)
        value=F.cross_entropy(logits,y,reduction='sum').item()
        if not math.isfinite(value):raise ValueError('Nonfinite test cross-entropy')
        loss+=value;correct+=(logits.argmax(1)==y).sum().item();total+=y.numel()
    if total==0:raise ValueError('Empty evaluation dataset')
    return loss/total,100.*correct/total


def make_direction(params, seed):
    rng=torch.Generator(device='cpu').manual_seed(seed)
    z=[torch.randn(p.shape,generator=rng,dtype=torch.float32) for p in params]
    norm=math.sqrt(sum(v.double().square().sum().item() for v in z))
    if not math.isfinite(norm) or norm<=0:raise ValueError('Invalid direction norm')
    return [v.div_(norm).to(device=p.device,dtype=p.dtype) for v,p in zip(z,params)]


def tensor_norm(values):
    return math.sqrt(sum(v.detach().double().square().sum().item() for v in values))


def tensor_digest(values):
    h=hashlib.sha256()
    for v in values:
        v=v.detach().cpu().contiguous()
        h.update(json.dumps([str(v.dtype),list(v.shape)]).encode());h.update(v.numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def measure(model, loader, device, radii, directions, seed, audit=None):
    """Always restore all parameters and buffers, including on evaluation failure."""
    model.eval()
    params=list(model.parameters())
    original=[p.detach().clone() for p in params]
    buffers=list(model.buffers());original_buffers=[b.detach().clone() for b in buffers]
    rows=[];norm_records=[];direction_hashes=[]
    try:
        base_loss,base_acc=evaluate(model,loader,device)
        rows.append(dict(radius=0.,direction=-1,loss=base_loss,accuracy=base_acc,
                         loss_increase=0.,accuracy_drop_pp=0.,effective_norm=0.))
        for k in range(directions):
            u=make_direction(params,seed+k)
            norm=tensor_norm(u)
            if not math.isclose(norm,1.,rel_tol=1e-6,abs_tol=1e-6):raise ValueError('Direction is not globally unit length')
            direction_hashes.append(tensor_digest(u))
            for radius in radii:
                for p,w,v in zip(params,original,u):p.copy_(w).add_(v,alpha=radius)
                effective=tensor_norm([p-w for p,w in zip(params,original)])
                if not math.isclose(effective,radius,rel_tol=5e-4,abs_tol=1e-6):
                    raise ValueError('Applied perturbation does not have the requested global L2 norm')
                loss,acc=evaluate(model,loader,device)
                if any(not torch.equal(b,w) for b,w in zip(buffers,original_buffers)):
                    raise ValueError('Evaluation changed a model buffer')
                rows.append(dict(radius=radius,direction=k,loss=loss,accuracy=acc,
                                 loss_increase=loss-base_loss,accuracy_drop_pp=base_acc-acc,
                                 effective_norm=effective))
                norm_records.append(dict(direction=k,radius=radius,direction_norm=norm,effective_norm=effective))
                for p,w in zip(params,original):p.copy_(w)
            del u
    finally:
        for p,w in zip(params,original):p.copy_(w)
        for b,w in zip(buffers,original_buffers):b.copy_(w)
        restored=all(torch.equal(p,w) for p,w in zip(params,original))
        buffers_restored=all(torch.equal(b,w) for b,w in zip(buffers,original_buffers))
        if audit is not None:
            audit.update(parameters_restored=restored,buffers_restored=buffers_restored,
                         parameter_gradients_absent=all(p.grad is None for p in params),
                         direction_sha256=direction_hashes,perturbation_norms=norm_records)
    return rows


def write_csv(path,rows):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def summarize(rows,radii,directions):
    methods=list(dict.fromkeys(r['optimizer'] for r in rows))
    expected={(0.,-1)}|{(radius,k) for radius in radii for k in range(directions)}
    summaries=[]
    for opt in methods:
        values=[r for r in rows if r['optimizer']==opt]
        if len(values)!=len(expected) or {(r['radius'],r['direction']) for r in values}!=expected:
            raise ValueError('Missing or duplicate optimizer/radius/direction measurements')
        for radius in [0.]+list(radii):
            found=[r for r in values if r['radius']==radius]
            summary=dict(optimizer=opt,radius=radius,n_directions=0 if radius==0 else len(found))
            for field in ['loss','accuracy','loss_increase','accuracy_drop_pp']:
                x=[r[field] for r in found]
                summary[field+'_mean']=mean(x)
                summary[field+'_sd']=stdev(x) if len(x)>1 else None
            summaries.append(summary)
    if not {'SAM','F-SAM'}<=set(methods):raise ValueError('SAM and F-SAM are both required')
    paired=[]
    for k in range(directions):
        changes={opt:mean(r['loss_increase'] for r in rows if r['optimizer']==opt and r['direction']==k)
                 for opt in ('SAM','F-SAM')}
        paired.append(dict(direction=k,sam_mean_loss_increase=changes['SAM'],
                           fsam_mean_loss_increase=changes['F-SAM'],
                           sam_minus_fsam_mean_loss_increase=changes['SAM']-changes['F-SAM']))
    effects=[r['sam_minus_fsam_mean_loss_increase'] for r in paired]
    effect=mean(effects)
    result=dict(hypothesis=HYPOTHESIS,primary_effect=effect,
                directional_sample_sd=stdev(effects) if len(effects)>1 else None,
                decision='descriptive_support' if effect>0 else ('no_observed_advantage' if effect==0 else 'not_supported'),
                unit='cross-entropy units per test example',training_seed_count=1,
                statistical_significance_assessed=False,
                scope='Conditional on the saved checkpoint pair, selected test images, directions and radii')
    return summaries,paired,result


def audit_checkpoints(paths,arch,data_root):
    """Reuse the existing H1 protocol verifier without writing to its outputs."""
    import evaluate_h1 as h1
    records=[]
    for label,path in paths.items():
        path=Path(path).resolve();opt='FriendlySAM' if label=='F-SAM' else label
        config=json.loads((path.parent.parent/'run_config.json').read_text())
        if config.get('dataset')!='SVHN' or config.get('model')!=arch:raise ValueError(f'{label}: dataset/architecture mismatch')
        seed=config['seed']
        root=path.parents[5]
        if h1.run_directory(root,opt,seed,arch).resolve()!=path.parent.parent:
            raise ValueError('Checkpoint path does not match the documented H1 training configuration')
        record=h1.inspect_run(root,opt,seed,model=arch)
        if record['status']!='complete':raise ValueError(f'{label}: {record["detail"]}')
        if Path(record['data_root']).resolve()!=Path(data_root).resolve():raise ValueError('Evaluation and training data roots differ')
        config_fields={key:config.get(key) for key in h1.expected_config(opt,seed,arch)}
        records.append(dict(label=label,checkpoint=str(path),training_config=config_fields,
                            initial_checkpoint=str(path.parent/'0.pt'),
                            initial_sha256=sha256(path.parent/'0.pt'),**record))
    if len({r['seed'] for r in records})!=1:raise ValueError('Training seeds must match within architecture')
    if len({r['checkpoint_sha256'] for r in records})!=len(records):raise ValueError('Checkpoint contents must be distinct')
    pairs=h1.paired_results(records,[records[0]['seed']],[arch])
    required=[r for r in pairs if r['treatment'] in ('FriendlySAM','SAM') and
              (r['baseline']=='SAM' or 'SGD' in paths)]
    if any(r['status']!='complete' for r in required):raise ValueError('Saved initial tensors or training-data provenance do not match')
    for r in records:r.pop('curves',None)
    return records


def verify_full_test(model,loader,device,trained):
    """Keep H3 precision fixed; reproduce a historical log under its precision."""
    loss,acc=evaluate(model,loader,device)
    def matches(loss,acc):
        return (abs(acc-trained['final_test_accuracy_pct'])<=.001 and
                abs(loss-trained['final_test_loss'])<=1e-5)
    result=dict(loss=loss,accuracy_pct=acc,matches_log=matches(loss,acc))
    if not result['matches_log']:
        if str(device).startswith('cuda') and not torch.backends.cudnn.allow_tf32:
            original=torch.backends.cudnn.allow_tf32
            try:
                torch.backends.cudnn.allow_tf32=True
                old_loss,old_acc=evaluate(model,loader,device)
            finally:
                torch.backends.cudnn.allow_tf32=original
            if not matches(old_loss,old_acc):
                raise ValueError('Full-test measurements do not reproduce the training log under either precision setting')
            result['historical_precision_verification']=dict(cudnn_allow_tf32=True,
                loss=old_loss,accuracy_pct=old_acc,matches_log=True)
            result['precision_note']=('The training-log accuracy is reproduced with historical TF32 convolutions. '
                                      'H3 measurements consistently keep TF32 disabled.')
        else:
            raise ValueError('Full-test measurements do not reproduce the training log')
    result['checkpoint_validated']=True
    return result


def plot_results(summary,output):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/fsam-h3-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'SGD':'#777777','SAM':'#2878b5','F-SAM':'#e28c26'}
    for metric,ylabel,name in [('loss_increase','Mean change in cross-entropy','H3_loss_increase.png'),
                               ('accuracy_drop_pp','Mean accuracy drop (percentage points)','H3_accuracy_drop.png')]:
        fig,ax=plt.subplots(figsize=(7,4.8))
        for opt in dict.fromkeys(r['optimizer'] for r in summary):
            found=sorted([r for r in summary if r['optimizer']==opt],key=lambda r:r['radius'])
            ax.errorbar([r['radius'] for r in found],[r[metric+'_mean'] for r in found],
                        yerr=[r[metric+'_sd'] or 0. for r in found],fmt='o-',capsize=3,
                        label=opt,color=colors[opt])
        ax.axhline(0,color='black',linewidth=.7);ax.set(xlabel='Global L2 weight-perturbation radius',ylabel=ylabel)
        ax.grid(alpha=.25);ax.legend();ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3))
        fig.text(.03,.015,'Error bars: SD across random directions, conditional on a single trained model; no significance test.',fontsize=8)
        fig.tight_layout(rect=(0,.045,1,1));fig.savefig(output/name,dpi=300);plt.close(fig)


def write_report(config,summary,result,output):
    descriptions={'descriptive_support':'Descriptive support for H3 for this checkpoint pair',
                  'not_supported':'H3 is not supported by the measured signed loss changes',
                  'no_observed_advantage':'No observed loss-sensitivity advantage'}
    fmt=lambda v:'not estimable' if v is None else f'{v:.10f}'
    text=[f'# H3: {config["arch"]} on SVHN','',f'> **H3:** {HYPOTHESIS}','',
          f'**{descriptions[result["decision"]]}**. The primary SAM minus F-SAM effect is '
          f'**{result["primary_effect"]:+.10f} cross-entropy units**.','',
          'This is a descriptive, within-architecture comparison of one training seed. '
          f"The {config['directions']} perturbation directions are conditional repeats, not independent training repetitions.",'',
          '## Protocol','',
          ('Fixed main protocol.' if config['fixed_main_protocol'] else 'Validation or exploratory configuration; excluded from the combined main report.'),'',
          f"Existing SGD/SAM/F-SAM models as available; {len(config['subset_indices'])} fixed SVHN test images; "
          f"evaluation seed {config['seed']}; {config['directions']} matched Gaussian directions; "
          f"global L2 radii {config['radii']}; batch {config['batch_size']}. "
          'All registered parameters, including biases and BatchNorm affine parameters, are perturbed. '
          'BatchNorm buffers remain fixed; dropout is disabled. Each radius starts from the original weights. '
          'Loss changes retain their signs. No training, backward pass or optimizer step is performed.','',
          'Preprocessing matches H1: ToTensor and mean/std (0.5,0.5,0.5). The primary endpoint averages '
          f"SAM loss increase minus F-SAM loss increase equally over {len(config['radii'])} nonzero radii and "
          f"{config['directions']} directions. SGD is a secondary reference. Checkpoints are the final 200-epoch models.",'',
          '## Baselines and provenance','',
          '| Optimizer | Subset accuracy (%) | Subset CE | Full-test accuracy (%) | Logged final accuracy (%) |',
          '| --- | --- | --- | --- | --- |']
    for r in summary:
        if r['radius']!=0:continue
        record=next(a for a in config['checkpoint_audit'] if a['label']==r['optimizer'])
        full=config['full_test_verification'].get(r['optimizer'],{})
        text.append(f"| {r['optimizer']} | {r['accuracy_mean']:.4f} | {r['loss_mean']:.8f} | "
                    f"{full.get('accuracy_pct','not run')} | {record['final_test_accuracy_pct']:.4f} |")
    for label,full in config['full_test_verification'].items():
        if 'precision_note' in full:
            text += ['',f"{label} baseline precision check: {full['precision_note']} "
                     f"Historical-precision full accuracy: {full['historical_precision_verification']['accuracy_pct']:.6f}%."]
    text += ['', '| Radius | Optimizer | Mean loss change | Directional SD | Mean accuracy drop (pp) |',
             '| --- | --- | --- | --- | --- |']
    for r in summary:
        if r['radius']==0:continue
        text.append(f"| {r['radius']} | {r['optimizer']} | {fmt(r['loss_increase_mean'])} | "
                    f"{fmt(r['loss_increase_sd'])} | {r['accuracy_drop_pp_mean']:.5f} |")
    text += ['', '![Loss sensitivity](H3_loss_increase.png)','',
             '![Accuracy sensitivity](H3_accuracy_drop.png)','',
             '## Interpretation','',
             f"Mean paired directional contrast: {result['primary_effect']:+.10f}; "
             f"directional sample SD: {fmt(result['directional_sample_sd'])}. "
             'These are signed changes in cross-entropy units per example, not percentages or percentage points. '
             'A positive contrast favors H3 under this fixed protocol; a negative contrast does not. '
             'Report per-radius patterns and magnitude along with the overall sign. Negative loss changes '
             'mean that sampled perturbations improved loss and are not clipped.','',
             'This experiment measures one-sided random-direction sensitivity, not adversarial maximization '
             'or a Hessian spectrum. Appendix A7 of the F-SAM paper motivates a complementary landscape '
             'analysis, but this is not its exact reproduction. Global radii are parameterization-dependent; '
             'raw effects must not rank different architectures by intrinsic flatness. Small effects can '
             'depend on the finite sample of directions, test subset and floating-point precision. '
             'No statistical significance or consistent advantage over training seeds is claimed.','',
             '## Reproducibility and checks','',
             f"Measured evaluation runtime: {config['evaluation_seconds']:.2f} s (including requested full-test verification). "
             f"End-to-end runtime including auditing and plotting: {config['total_seconds']:.2f} s. "
             f"Device: {config['device_name']}. Precision: float32 weights and inputs; TF32 disabled; "
             'deterministic algorithms enabled. Cross-entropy batch totals are accumulated in Python double precision.','',
             'Verified checkpoints and metadata, matching initialization, same subset and direction hashes '
             'across optimizers, requested perturbation norms, unchanged BatchNorm buffers, exact parameter '
             'restoration, absent gradients, and unchanged checkpoint SHA256 hashes. Configuration, indices, '
             'hashes and detailed checks are in `config.json`; per-model measurements are in '
             '`direction_results.csv` and the primary paired effects in `paired_directions.csv`.','']
    for record in config['checkpoint_audit']:
        text += [f"- {record['label']}: `{record['checkpoint']}`; training seed {record['seed']}; "
                 f"checkpoint SHA256 `{record['checkpoint_sha256']}`."]
    text += ['', 'The evaluator uses the existing H1 protocol audit. Saved settings and matching initial '
             'weights do not reconstruct historical augmentation or minibatch-order trajectories. '
             'The checkpoint files and trainer are unchanged.','',
             '[Friendly Sharpness-Aware Minimization, Appendix A7](https://arxiv.org/html/2403.12350v1).','']
    (output/'H3_REPORT.md').write_text('\n'.join(text))




def plot_combined_results(studies, output):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/fsam-h3-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'SGD':'#777777','SAM':'#2878b5','F-SAM':'#e28c26'}
    labels={'resnet18':'ResNet-18','VGG16BN':'VGG16-BN'}
    names=[]
    for metric,ylabel,name in [('loss_increase','Mean signed change in cross-entropy','H3_loss_increase.png'),
                               ('accuracy_drop_pp','Mean accuracy drop (percentage points)','H3_accuracy_drop.png')]:
        fig,axes=plt.subplots(1,len(studies),figsize=(12,4.7),squeeze=False)
        for ax,(_,config,_,summary) in zip(axes[0],studies):
            for opt in ('SGD','SAM','F-SAM'):
                found=sorted([r for r in summary if r['optimizer']==opt],key=lambda r:float(r['radius']))
                ax.errorbar([float(r['radius']) for r in found],
                            [float(r[metric+'_mean']) for r in found],
                            yerr=[float(r[metric+'_sd'] or 0) for r in found],
                            fmt='o-',capsize=3,label=opt,color=colors[opt])
            ax.set(title=labels[config['arch']],xlabel='Global L2 weight-perturbation radius',ylabel=ylabel)
            ax.axhline(0,color='black',linewidth=.7);ax.grid(alpha=.25)
            if metric=='loss_increase':ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3))
        handles,legend_labels=axes[0][0].get_legend_handles_labels()
        fig.legend(handles,legend_labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.01))
        fig.text(.03,.015,'Error bars: SD across 10 matched directions, conditional on saved weights; independent panel scales; no significance test.',fontsize=8)
        fig.tight_layout(rect=(0,.055,1,.91))
        fig.savefig(output/name,dpi=300);plt.close(fig);names.append(name)
    return names


def write_combined_report(directories, report=Path('H3_REPORT.md')):
    studies=[]
    for directory in map(Path,directories):
        config=json.loads((directory/'config.json').read_text())
        result=json.loads((directory/'result.json').read_text())
        if config['status']!='complete' or not config['fixed_main_protocol']:
            raise ValueError('Combined report requires complete main-protocol results')
        with (directory/'summary.csv').open(newline='') as stream:summary=list(csv.DictReader(stream))
        studies.append((directory,config,result,summary))
    if [c['arch'] for _,c,_,_ in studies]!=['resnet18','VGG16BN']:
        raise ValueError('Combine ResNet-18 first and VGG16-BN second')
    if studies[0][1]['subset_indices']!=studies[1][1]['subset_indices']:
        raise ValueError('The architecture reports must use the same test subset')
    decisions=[r['decision'] for _,_,r,_ in studies]
    if all(v=='descriptive_support' for v in decisions):
        conclusion='Descriptive support for H3 in both tested checkpoint pairs.'
    elif 'descriptive_support' in decisions:
        conclusion='Mixed evidence: H3 is not consistently supported across both tested checkpoint pairs.'
    elif all(v=='no_observed_advantage' for v in decisions):
        conclusion='No observed mean loss-sensitivity advantage in either checkpoint pair.'
    else:conclusion='H3 is not supported by the measured signed loss changes across these checkpoint pairs.'
    labels={'resnet18':'ResNet-18','VGG16BN':'VGG16-BN'}
    artifact_root=studies[0][0].parent
    if any(directory.parent!=artifact_root for directory,_,_,_ in studies):
        raise ValueError('Consolidated architecture folders must share one parent')
    figure_names=plot_combined_results(studies,artifact_root)
    text=['# H3: post-training directional weight sensitivity','',f'> **H3:** {HYPOTHESIS}','',
          '## Conclusion','',f'**{conclusion}**','',
          '| Architecture | Mean SAM − F-SAM loss-change contrast | Directional SD | Descriptive decision |',
          '| --- | --- | --- | --- |']
    for _,c,r,_ in studies:
        text.append(f"| {labels[c['arch']]} | {r['primary_effect']:+.10f} | {r['directional_sample_sd']:.10f} | {r['decision']} |")
    text += ['', 'Contrasts are cross-entropy units per test example. A positive value favors H3. '
             'The architectures are evaluated separately and are not pooled as independent training seeds. '
             'Directional SD describes the sampled perturbations conditional on saved weights; no '
             'statistical significance across training repetitions is claimed.','',
             '## Study and evaluation','',
             'This complements the F-SAM paper’s Appendix A7 landscape analysis using fixed random '
             'weight directions rather than Hessian eigenvalues. Existing final-epoch H1 SVHN '
             'checkpoints are reused: SGD, SAM and F-SAM for ResNet-18, then VGG16-BN. All models '
             'were trained for 200 epochs; each architecture uses one matched training seed, recorded in its provenance. There are zero additional training '
             'epochs, backward passes or optimizer updates.','',
             'The primary comparison is SAM versus F-SAM; SGD is an additional reference. '
             'A shared random subset of 2,000 SVHN test images is selected without replacement '
             'with evaluation seed 42. Each saved model is evaluated clean and under 10 shared '
             'Gaussian directions at global L2 radii 0.1, 0.5, 1.0 and 2.0. The same direction '
             'is used at each radius and matched across optimizers within an architecture. '
             'All parameters, including biases and BatchNorm affine weights, are included; '
             'buffers are fixed. Preprocessing maps pixels to [-1,1] with mean/std (0.5,0.5,0.5).','',
             'For each direction and radius, loss change is CE(perturbed weights) minus '
             'CE(original weights). T is the equally weighted mean of SAM change minus F-SAM '
             'change over the four radii and 10 directions. Signed negative changes are retained. '
             'Inference is deterministic float32 with TF32 disabled.','',
             '## Measured results','']
    for directory,c,r,summary in studies:
        name=labels[c['arch']]
        text += [f'### {name}','', '| Optimizer | Subset accuracy (%) | Subset CE | Full-test accuracy (%) |',
                 '| --- | --- | --- | --- |']
        for row in summary:
            if float(row['radius'])!=0:continue
            full=c['full_test_verification'][row['optimizer']]
            text.append(f"| {row['optimizer']} | {float(row['accuracy_mean']):.4f} | {float(row['loss_mean']):.8f} | {full['accuracy_pct']:.4f} |")
        text += ['', '| Radius | SGD mean ΔCE | SAM mean ΔCE ± SD | F-SAM mean ΔCE ± SD | SAM − F-SAM |',
                 '| --- | --- | --- | --- | --- |']
        for radius in c['radii']:
            group={row['optimizer']:row for row in summary if float(row['radius'])==radius}
            a,b=group['SAM'],group['F-SAM']
            x,y=float(a['loss_increase_mean']),float(b['loss_increase_mean'])
            text.append(f"| {radius} | {float(group['SGD']['loss_increase_mean']):+.10f} | "
                        f"{x:+.10f} ± {float(a['loss_increase_sd']):.10f} | "
                        f"{y:+.10f} ± {float(b['loss_increase_sd']):.10f} | {x-y:+.10f} |")
        sam_mean=mean(float(row['loss_increase_mean']) for row in summary if row['optimizer']=='SAM' and float(row['radius'])>0)
        fsam_mean=mean(float(row['loss_increase_mean']) for row in summary if row['optimizer']=='F-SAM' and float(row['radius'])>0)
        text += ['',f"Across the prescribed directions and radii, {name} had mean signed loss changes "
                 f"of {sam_mean:+.10f} for SAM and {fsam_mean:+.10f} for F-SAM. "
                 f"The primary contrast was **{r['primary_effect']:+.10f}**, giving **{r['decision']}** "
                 'for this trained checkpoint pair.','']
        if sam_mean<0 and fsam_mean<0:
            text += ['Both average signed changes are negative: the sampled perturbations reduced '
                     'test loss on average. This comparison ranks signed loss changes, not absolute '
                     'sensitivity. It does not isolate curvature or demonstrate flatter minima.','']
            if r['primary_effect']>0:
                text += ['Here the positive contrast arises from a larger average loss decrease '
                         'for F-SAM, rather than smaller deterioration when both losses increase. '
                         'Retain that distinction when describing support for the predefined metric.','']
        links=[]
        for filename,label in [('config.json','configuration and checkpoint audit'),
                               ('direction_results.csv','raw measurements'),('summary.csv','per-radius statistics'),
                               ('paired_directions.csv','paired directional contrasts')]:
            link=os.path.relpath(directory/filename,Path(report).parent)
            links.append(f'[{label}]({link})')
        text += ['Artifacts: '+', '.join(links)+'.','']
    text += ['## Consolidated figures','']
    for filename in figure_names:
        link=os.path.relpath(artifact_root/filename,Path(report).parent)
        text += [f'![{filename}]({link})','']
    total=sum(c['total_seconds'] for _,c,_,_ in studies)
    text += ['## Training provenance','',
             'The checkpoints use the H1 protocol: batch 128; initial LR 0.05 with cosine '
             'scheduling; momentum 0.9; weight decay 0.001. SAM/F-SAM used training radius '
             '0.1; F-SAM used sigma 1 and lambda 0.6. Initialization tensors match across '
             'optimizers within each architecture. These are existing final-epoch checkpoints.','']
    for _,c,_,_ in studies:
        for record in c.get('checkpoint_audit',[]):
            text += [f"- **{labels[c['arch']]} / {record['label']}**, training seed {record['seed']}: "
                     f"`{record['checkpoint']}`. SHA256: `{record['checkpoint_sha256']}`."]
    text += ['']
    text += ['## Runtime and implementation verification','',
             f"Measured main-evaluation wall times, including auditing, full-test checks and plotting: "
             +'; '.join(f"{labels[c['arch']]} {c['total_seconds']:.1f} s" for _,c,_,_ in studies)
             +f'. Total recorded process time: **{total:.1f} s ({total/60:.2f} min)**.','',
             'All six models also received a full 26,032-image clean evaluation and were checked '
             'against their final training-log accuracy and loss. These full-test checks validate '
             'checkpoint loading; the H3 sensitivity experiment still uses the fixed 2,000-image subset. '
             'A separate smaller pilot validated integration without changing the main protocol.','',
             'Checks verify matching initial states and training metadata, strict checkpoint loading, '
             'shared subset indices, parameter layout and direction hashes, unit direction norms and '
             'effective applied perturbation norms, unchanged BatchNorm buffers, exact parameter '
             'restoration, absent gradients, and source checkpoint hashes before and after evaluation. '
             'The original checkpoint files, trainer and optimizer implementations are unchanged.','',
             '## Limitations and report wording','',
             'One checkpoint pair per architecture cannot establish a consistent effect over '
             'independent training seeds. The 10 directions measure conditional directional variability. '
             'Different architectures have different parameterizations, so raw loss changes do not '
             'rank their intrinsic flatness. Random one-sided changes contain both gradient and '
             'curvature contributions; they are not worst-case sharpness or Hessian eigenvalues. '
             'The four radii and one subset define this evaluation; small or negative changes '
             'must be reported as observed. No radii, directions, checkpoints or architectures '
             'were selected based on favorable outcomes.','',
             'Use the per-architecture results paragraphs above in the report, followed by the '
             'overall conclusion. Describe a positive contrast as descriptive support under this '
             'fixed protocol, not statistical confirmation or a universal flatness claim. '
             'If signs differ between architectures, retain both and report mixed evidence.','',
             '## Reproduce and inspect','',
             'This is the single consolidated H3 report. Completed main artifacts are stored '
             f"under `{studies[0][0]}` and `{studies[1][0]}`. Each architecture keeps "
             'its raw measurements, per-radius statistics, paired contrasts, result and immutable '
             'evaluation configuration. Original command paths in configuration files record '
             'where evaluation actually ran, before consolidation.','',
             'Regenerate this report and the two combined figures from the saved measurements '
             '(no inference or training):','',
             '```bash','conda activate fsam','bash run_h3.sh report','```','',
             'Repeat the fixed evaluation into a fresh artifact folder using the same saved checkpoints:',
             '', '```bash','OUTPUT_ROOT=reports/h3_repeat REPORT=H3_repeat_REPORT.md bash run_h3.sh all','```','',
             'Use `bash run_h3.sh resnet18` or `bash run_h3.sh VGG16BN` for a single architecture '
             'with a fresh output root. `bash run_h3.sh pilot` is optional validation only. '
             'The wrapper supports `PYTHON`, `DEVICE`, `TRAINING_SEED`, `DATA_ROOT`, `OUTPUT_ROOT` '
             'and `REPORT`. It never starts model training. Run all repository checks with '
             '`python -m unittest discover -s tests -v`.','',
             'The main results retain only the completed fixed-protocol measurements. '
             'Redundant standalone reports and architecture-specific figures were removed. '
             f"`{artifact_root}/manifest.json` records hashes of retained raw files.",'',
             '[Friendly Sharpness-Aware Minimization, Appendix A7](https://arxiv.org/html/2403.12350v1).','']
    if (artifact_root/'verification_history.json').is_file():
        history_link=os.path.relpath(artifact_root/'verification_history.json',Path(report).parent)
        text += ['',f'[Consolidated validation and precision-check history]({history_link}). '
                 'Pilot and interrupted-run outputs are excluded from the main results.','']
    precision_notes=[]
    for _,c,_,_ in studies:
        for opt,full in c['full_test_verification'].items():
            if 'historical_precision_verification' in full:
                old=full['historical_precision_verification']
                precision_notes.append(f"- {labels[c['arch']]} {opt}: H3-precision clean accuracy "
                    f"{full['accuracy_pct']:.6f}%; historical-convolution-precision accuracy "
                    f"{old['accuracy_pct']:.6f}%, reproducing the training log.")
    if precision_notes:
        text += ['', '## Baseline precision verification', '', *precision_notes, '',
                 'These rechecks validate checkpoint provenance. H3 consistently retains its original '
                 'TF32-disabled precision, samples, directions, radii and primary metric. '
                 'Per-model details are recorded in config.json. No sensitivity result is '
                 'selected using the alternative precision.','']
    Path(report).parent.mkdir(parents=True,exist_ok=True)
    Path(report).write_text('\n'.join(text))
    retained=['config.json','direction_results.csv','summary.csv','paired_directions.csv','result.json']
    manifest=dict(status='consolidated',report=str(Path(report)),
                  report_sha256=sha256(report),figures=figure_names,architectures=[])
    for directory,c,r,_ in studies:
        manifest['architectures'].append(dict(architecture=c['arch'],directory=directory.name,
            primary_effect=r['primary_effect'],decision=r['decision'],
            file_sha256={name:sha256(directory/name) for name in retained if (directory/name).is_file()}))
    (artifact_root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    # Only generated duplicates are removed; raw measurements/configuration remain intact.
    for directory,_,_,_ in studies:
        for filename in ['H3_REPORT.md','H3_loss_increase.png','H3_accuracy_drop.png']:
            path=directory/filename
            if path.resolve()!=Path(report).resolve():path.unlink(missing_ok=True)
    print(f'H3 consolidated report: {report}; {conclusion}',flush=True)


def main(argv=None):
    started=time.perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['SVHN'],default='SVHN')
    p.add_argument('--arch',choices=['resnet18','VGG16BN'],default='resnet18')
    p.add_argument('--sam',required=True,type=Path);p.add_argument('--fsam',required=True,type=Path)
    p.add_argument('--sgd',type=Path)
    p.add_argument('--data-root',type=Path,default=Path('datasets'))
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--samples',type=int,default=2000,help='0 means all test images')
    p.add_argument('--directions',type=int,default=10)
    p.add_argument('--radii',nargs='+',type=float,default=[.1,.5,1.,2.])
    p.add_argument('--seed',type=int,default=42);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--verify-full-test',action='store_true')
    args=p.parse_args(argv)
    if args.output_dir is None:args.output_dir=Path('reports/h3')/args.arch
    if args.samples<0 or args.directions<1 or args.batch_size<1 or args.threads<1 or args.seed<0 or any(not math.isfinite(r) or r<=0 for r in args.radii) or len(set(args.radii))!=len(args.radii):
        p.error('Require nonnegative samples/seed, positive directions/batch/threads, and distinct positive finite radii')
    paths={'SAM':args.sam,'F-SAM':args.fsam}
    if args.sgd is not None:paths={'SGD':args.sgd,**paths}
    if any(not path.is_file() for path in paths.values()):p.error('Missing checkpoint')
    if len({path.resolve() for path in paths.values()})!=len(paths):p.error('Distinct checkpoints are required')
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        p.error('Output directory is not empty; choose a fresh directory')
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    audit=audit_checkpoints(paths,args.arch,args.data_root)
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.5,)*3,(.5,)*3)])
    test=datasets.SVHN(str(args.data_root/'SVHN'),split='test',download=False,transform=transform)
    count=args.samples or len(test)
    if count>len(test):p.error('Requested subset exceeds the test split')
    indices=torch.randperm(len(test),generator=torch.Generator().manual_seed(args.seed))[:count].tolist()
    loader=DataLoader(Subset(test,indices),batch_size=args.batch_size,shuffle=False,num_workers=0)
    full_loader=DataLoader(test,batch_size=args.batch_size,shuffle=False,num_workers=0)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    config=dict(status='running',hypothesis=HYPOTHESIS,arch=args.arch,dataset=args.dataset,
                samples=count,directions=args.directions,radii=args.radii,seed=args.seed,batch_size=args.batch_size,
                subset_indices=indices,checkpoint_audit=audit,full_test_verification={},measurement_checks={},
                started_utc=datetime.now(timezone.utc).isoformat(),
                device_name=torch.cuda.get_device_name(0) if args.device=='cuda' else 'CPU',
                torch_version=torch.__version__,python=platform.python_version(),script_sha256=sha256(__file__),
                command=[sys.executable,str(Path(__file__).resolve()),*(argv if argv is not None else sys.argv[1:])],
                fixed_main_protocol=(count==2000 and args.directions==10 and args.radii==[.1,.5,1.,2.] and args.seed==42 and args.batch_size==128),
                normalization=dict(mean=[.5]*3,std=[.5]*3),precision='float32; TF32 disabled',
                deterministic_algorithms=True)
    config_path=args.output_dir/'config.json'
    config_path.write_text(json.dumps(config,indent=2)+'\n')
    records=[];reference_directions=None;reference_layout=None
    from utils import get_model
    evaluation_started=time.perf_counter()
    try:
        for label,path in paths.items():
            model=get_model(SimpleNamespace(arch=args.arch,datasets=args.dataset))
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'],strict=True)
            model.to(args.device).eval().requires_grad_(False)
            layout=[(name,list(t.shape)) for name,t in model.named_parameters()]
            if reference_layout is None:reference_layout=layout
            if layout!=reference_layout:raise ValueError('Parameter ordering differs across models')
            config['parameter_layout']=layout
            if args.verify_full_test:
                trained=next(r for r in audit if r['label']==label)
                config['full_test_verification'][label]=verify_full_test(model,full_loader,args.device,trained)
            checks={}
            rows=measure(model,loader,args.device,args.radii,args.directions,args.seed,checks)
            if not all(checks[k] for k in ['parameters_restored','buffers_restored','parameter_gradients_absent']):
                raise ValueError('Model restoration or gradient check failed')
            if reference_directions is None:reference_directions=checks['direction_sha256']
            if checks['direction_sha256']!=reference_directions:raise ValueError('Directions differ across optimizers')
            checks['directions_match']=True
            expected_hash=next(r['checkpoint_sha256'] for r in audit if r['label']==label)
            checks['checkpoint_unchanged']=sha256(path)==expected_hash
            if not checks['checkpoint_unchanged']:raise ValueError('Source checkpoint changed')
            config['measurement_checks'][label]=checks
            records.extend(dict(optimizer=label,**r) for r in rows)
            write_csv(args.output_dir/'direction_results.csv',records)
            config_path.write_text(json.dumps(config,indent=2)+'\n')
            print(f"{args.arch} {label}: {len(rows)} conditions complete; clean subset accuracy={rows[0]['accuracy']:.3f}%",flush=True)
            del model
        config['evaluation_seconds']=time.perf_counter()-evaluation_started
        summary,paired,result=summarize(records,args.radii,args.directions)
        write_csv(args.output_dir/'summary.csv',summary);write_csv(args.output_dir/'paired_directions.csv',paired)
        plot_results(summary,args.output_dir)
        config.update(status='complete',total_seconds=time.perf_counter()-started,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        (args.output_dir/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        config_path.write_text(json.dumps(config,indent=2)+'\n')
        write_report(config,summary,result,args.output_dir)
        print(f"H3 {args.arch}: T={result['primary_effect']:+.10f}; {result['decision']}; {config['total_seconds']:.1f}s",flush=True)
    except Exception as error:
        config.update(status='failed',error=str(error),total_seconds=time.perf_counter()-started)
        config_path.write_text(json.dumps(config,indent=2)+'\n')
        raise
    return 0


if __name__=='__main__':sys.exit(main())
