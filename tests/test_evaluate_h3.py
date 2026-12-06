"""Scientific and integration checks for the WRN radius study; no full training."""

import ast
import contextlib
import csv
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
import evaluate_h3 as h3
import utils
from models.wide_resnet import Block


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc=nn.Linear(3,100)

    def forward(self,x):
        return self.fc(x.mean(dim=(2,3)))


def fixture_run(root,opt,rho,accuracy,seed=1):
    directory=h3.run_directory(root,opt,seed,rho)
    (directory/'checkpoints').mkdir(parents=True)
    config=h3.expected_config(opt,seed,rho)
    config.update(data_root=str(root/'data'),source_sha256={name:'0'*64 for name in h3.TRAINING_SOURCES})
    (directory/'run_config.json').write_text(json.dumps(config))
    header=(f'save dir: fixture\nModel: {h3.ARCH}\nlambda: 0.9\ncutout: True\n'
            f'cifar100 dataset!\n391\n50000\noptimizer: {opt}\n'
            f'FriendlySAM sigma: 1.0 lambda: 0.9\n'
            f'    rho: {rho}\n    lr: 0.05\n    momentum: 0.9\n    weight_decay: 0.001\n'
            'Start training:  0 -> 200\n')
    for epoch in range(200):
        lr=.05*.5*(1+math.cos(epoch/200*math.pi))
        header+=f'current lr {lr:.5e}\nTotal time for epoch [{epoch}] : 1.0\n * Prec@1 {accuracy:.3f}\n'
    for metric in h3.METRICS:
        value=1-accuracy/100 if 'err' in metric else .5
        header+=f'{metric}: {[value]*200}\n'
    (directory/'log').write_text(header)
    # Initial tensors match even though independently serialized. Final tensors differ.
    torch.manual_seed(seed)
    model=TinyClassifier()
    torch.save(model.state_dict(),directory/'checkpoints/0.pt')
    with torch.no_grad():model.fc.bias.add_((1 if opt=='SAM' else 2)+rho)
    torch.save({'state_dict':model.state_dict()},directory/'checkpoints/model.th')
    return directory


def fixture_quartet(root,accuracies=(85.,82.,85.3,84.5)):
    records=[]
    for (opt,rho),accuracy in zip([(o,r) for o in h3.OPTIMIZERS for r in h3.RADII],accuracies):
        fixture_run(root,opt,rho,accuracy)
        records.append(h3.inspect_run(root,opt,1,rho,verify=False))
    return records


class H3RadiusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_standard_wrn_has_four_units_and_legacy_shapes_remain_compatible(self):
        for arch,units in [(h3.ARCH,4),('WideResNet28x10',5)]:
            with contextlib.redirect_stdout(io.StringIO()):
                model=utils.get_model(SimpleNamespace(arch=arch,datasets='CIFAR100')).eval()
            self.assertEqual([len(m.block) for m in model.modules() if isinstance(m,Block)],[units]*3)
            if units==4:
                with torch.inference_mode():self.assertEqual(model(torch.zeros(1,3,32,32)).shape,(1,100))
                self.assertLess(sum(p.numel() for p in model.parameters()),37_000_000)
            else:self.assertGreater(sum(p.numel() for p in model.parameters()),46_000_000)

    def test_strict_loading_checks_final_and_initial_checkpoint_shapes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);directory=fixture_run(root,'SAM',.2,85.)
            with patch.object(utils,'get_model',side_effect=lambda args:TinyClassifier()):
                self.assertEqual(h3.inspect_run(root,'SAM',1,.2)['status'],'complete')
                torch.save({'state_dict':nn.Linear(3,10).state_dict()},directory/'checkpoints/model.th')
                self.assertEqual(h3.inspect_run(root,'SAM',1,.2)['status'],'invalid')
            fixture_initial=directory/'checkpoints/0.pt'
            torch.save(nn.Linear(3,10).state_dict(),fixture_initial)
            torch.save({'state_dict':TinyClassifier().state_dict()},directory/'checkpoints/model.th')
            with patch.object(utils,'get_model',side_effect=lambda args:TinyClassifier()):
                self.assertEqual(h3.inspect_run(root,'SAM',1,.2)['status'],'invalid')

    def test_wrong_dataset_depth_radius_or_ema_cannot_be_reused(self):
        for key,value in [('dataset','SVHN'),('arch','WideResNet28x10'),('rho',.4),('lmbda',.6)]:
            with self.subTest(key=key),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);directory=fixture_run(root,'FriendlySAM',.2,85.)
                path=directory/'run_config.json';config=json.loads(path.read_text());config[key]=value
                path.write_text(json.dumps(config))
                self.assertEqual(h3.inspect_run(root,'FriendlySAM',1,.2,verify=False)['status'],'invalid')

    def test_partial_epochs_and_latest_interrupted_session_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);directory=fixture_run(root,'SAM',.2,85.)
            log=directory/'log';original=log.read_text()
            log.write_text(original+'test err: [0.1]\n')
            self.assertEqual(h3.inspect_run(root,'SAM',1,.2,verify=False)['status'],'invalid')
            log.write_text(original+'save dir: new interrupted attempt\nStart training: 0 -> 200\n')
            self.assertEqual(h3.inspect_run(root,'SAM',1,.2,verify=False)['status'],'incomplete')

    def test_wrong_schedule_or_inconsistent_final_accuracy_is_rejected(self):
        for before,after in [('current lr 5.00000e-02','current lr 1.00000e-01'),
                             ('* Prec@1 85.000','* Prec@1 84.000')]:
            with self.subTest(before=before),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);directory=fixture_run(root,'SAM',.2,85.)
                path=directory/'log';path.write_text(path.read_text().replace(before,after))
                self.assertEqual(h3.inspect_run(root,'SAM',1,.2,verify=False)['status'],'invalid')

    def test_primary_effect_is_drop_difference_and_matches_gap_interaction(self):
        with tempfile.TemporaryDirectory() as folder:
            records=fixture_quartet(Path(folder))
            self.assertTrue(all(r['status']=='complete' for r in records))
            row=h3.seed_results(records,[1])[0]
            self.assertEqual(row['status'],'complete')
            self.assertAlmostEqual(row['sam_drop_pp'],3.)
            self.assertAlmostEqual(row['fsam_drop_pp'],.8)
            self.assertAlmostEqual(row['robustness_advantage_pp'],2.2)
            self.assertAlmostEqual(row['robustness_advantage_pp'],
                                   row['large_fsam_minus_sam_pp']-row['baseline_fsam_minus_sam_pp'])

    def test_higher_accuracy_at_both_radii_does_not_imply_less_radius_sensitivity(self):
        with tempfile.TemporaryDirectory() as folder:
            records=fixture_quartet(Path(folder),(85.,84.9,85.5,84.95))
            rows=h3.seed_results(records,[1]);row=rows[0]
            self.assertGreater(row['baseline_fsam_minus_sam_pp'],0)
            self.assertGreater(row['large_fsam_minus_sam_pp'],0)
            self.assertLess(row['robustness_advantage_pp'],0)
            self.assertEqual(h3.summarize(rows)['decision'],'preliminary_not_supported')

    def test_improved_accuracy_at_larger_radius_retains_signed_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            row=h3.seed_results(fixture_quartet(Path(folder),(85.,86.,85.,87.)),[1])[0]
            self.assertAlmostEqual(row['sam_drop_pp'],-1)
            self.assertAlmostEqual(row['fsam_drop_pp'],-2)
            self.assertAlmostEqual(row['robustness_advantage_pp'],1)

    def test_all_four_initializations_must_match(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);records=fixture_quartet(root)
            self.assertTrue(h3.seed_results(records,[1])[0]['initialization_match'])
            path=h3.run_directory(root,'FriendlySAM',1,.4)/'checkpoints/0.pt'
            torch.save({'different':torch.ones(2)},path)
            row=h3.seed_results(records,[1])[0]
            self.assertEqual(row['status'],'invalid_initialization')
            self.assertEqual(h3.summarize([row])['decision'],'pending')

    def test_copied_weights_data_or_training_source_mismatch_blocks_conclusion(self):
        for kind,expected in [('weights','invalid_checkpoint_reuse'),('data','invalid_data_match'),
                              ('source','invalid_source_match')]:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as folder:
                records=fixture_quartet(Path(folder))
                if kind=='weights':records[-1]['checkpoint_sha256']=records[0]['checkpoint_sha256']
                elif kind=='data':records[-1]['data_root']='different data'
                else:records[-1]['source_sha256']['train.py']='1'*64
                rows=h3.seed_results(records,[1])
                self.assertEqual(rows[0]['status'],expected)
                self.assertEqual(h3.summarize(rows)['decision'],'pending')

    def test_reference_only_results_cannot_support_radius_hypothesis(self):
        with tempfile.TemporaryDirectory() as folder:
            records=fixture_quartet(Path(folder))
            records=[r for r in records if r['rho']==.2]
            self.assertEqual(h3.summarize(h3.seed_results(records,[1]))['decision'],'pending')

    def test_interval_uses_independent_seed_effects_and_degenerate_results_stay_descriptive(self):
        rows=[dict(seed=i,status='complete',robustness_advantage_pp=float(i)) for i in range(1,6)]
        summary=h3.summarize(rows)
        self.assertAlmostEqual(summary['ci95_low_pp'],1.03675684,places=6)
        self.assertAlmostEqual(summary['ci95_high_pp'],4.96324316,places=6)
        self.assertEqual(summary['decision'],'supports_H3')
        for row in rows:row['robustness_advantage_pp']=-row['robustness_advantage_pp']
        self.assertEqual(h3.summarize(rows)['decision'],'opposes_H3')
        for row in rows:row['robustness_advantage_pp']=1.
        self.assertIsNone(h3.summarize(rows)['ci95_low_pp'])
        self.assertEqual(h3.summarize(rows)['decision'],'preliminary_support')
        self.assertEqual(h3.summarize(rows[:1])['decision'],'preliminary_support')
        rows[-1]['status']='pending'
        self.assertEqual(h3.summarize(rows)['decision'],'pending')

    def test_empty_study_reports_pending_without_download_or_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                h3.main(['--root',str(root/'runs'),'--output-dir',str(root/'analysis'),
                         '--report',str(root/'report.md')])
            self.assertFalse((root/'runs').exists())
            summary=json.loads((root/'analysis/summary.json').read_text())
            self.assertEqual(summary['decision'],'pending')
            with (root/'analysis/run_results.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))),4)
            self.assertFalse(list((root/'analysis').glob('*.png')))

    def test_manual_dry_run_prints_four_fixed_fresh_training_configurations(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            env=dict(os.environ,PYTHON=sys.executable,ROOT=str(root/'runs'),OUTPUT_DIR=str(root/'analysis'),
                     REPORT=str(root/'report.md'),SEEDS='1',DRY_RUN='1')
            result=subprocess.run(['bash','run_h3.sh','all'],cwd=h3.PROJECT,env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(result.stdout.count('RUN H3:'),4)
            self.assertEqual(result.stdout.count('--arch WideResNet28x10Standard'),4)
            self.assertEqual(result.stdout.count('--epochs 200'),4)
            self.assertEqual(result.stdout.count('--rho 0.2'),2)
            self.assertEqual(result.stdout.count('--rho 0.4'),2)
            self.assertEqual(result.stdout.count('--cutout'),4)
            self.assertNotIn('--pretrained',result.stdout)
            self.assertFalse((root/'runs').exists());self.assertFalse((root/'analysis').exists())

    def test_analyzer_writes_real_schema_and_figures_from_completed_fixture_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fixture_quartet(root/'runs')
            with patch.object(utils,'get_model',side_effect=lambda args:TinyClassifier()),contextlib.redirect_stdout(io.StringIO()):
                h3.main(['--root',str(root/'runs'),'--output-dir',str(root/'analysis'),
                         '--report',str(root/'report.md')])
            summary=json.loads((root/'analysis/summary.json').read_text())
            self.assertEqual(summary['decision'],'preliminary_support')
            self.assertAlmostEqual(summary['mean_robustness_advantage_pp'],2.2)
            self.assertIsNone(summary['ci95_low_pp'])
            self.assertEqual(len(list((root/'analysis').glob('*.png'))),3)
            self.assertIn('Preliminary descriptive support',(root/'report.md').read_text())


if __name__=='__main__':unittest.main()
