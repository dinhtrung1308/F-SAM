"""H1 checks with tiny .mat fixtures; no downloads or full training."""

import contextlib
import csv
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat
import torch
from torch import nn
from torch.utils.data import RandomSampler, SequentialSampler
from torchvision import transforms

import evaluate_h1 as h1
import utils


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc=nn.Linear(3,10)

    def forward(self,images):
        return self.fc(images.mean(dim=(2,3)))


def fixture_data(root):
    folder=root/'SVHN'
    folder.mkdir()
    images=np.zeros((32,32,3,3),dtype=np.uint8)
    images[:,:,:,1]=255
    images[:,:,:,2]=127
    for split in ('train','test'):
        savemat(folder/f'{split}_32x32.mat',{'X':images,'y':np.array([[1],[10],[9]])})


def fixture_run(root,optimizer,correct=25000,model="resnet18"):
    directory=h1.run_directory(root,optimizer,1,model)
    (directory/'checkpoints').mkdir(parents=True)
    config=h1.expected_config(optimizer,1,model)
    config['data_root']=str((root/'data').resolve())
    (directory/'run_config.json').write_text(json.dumps(config))
    error=1-correct/26032
    text=(f'save dir: fixture\nModel: {model}\nsvhn dataset!\ncutout: False\n'
          f'lambda: 0.6\n73257\noptimizer: {optimizer}\nFriendlySAM sigma: 1.0 lambda: 0.6\n'
          '    rho: 0.1\n    lr: 0.05\n    momentum: 0.9\n    weight_decay: 0.001\n'
          'Start training:  0 -> 200\n')
    for epoch in range(200):
        text+=f'Total time for epoch [{epoch}] : 1.0\n * Prec@1 {100*(1-error):.3f}\n'
    for metric in h1.METRICS:
        text+=f'{metric}: {[error if "err" in metric else .2]*200}\n'
    (directory/'log').write_text(text)
    (directory/'checkpoints/model.th').write_bytes(b'not a valid checkpoint')
    torch.save({'initial':torch.tensor([1.,2.])},directory/'checkpoints/0.pt')
    return directory


class SVHNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_real_mat_loader_maps_zero_label_and_keeps_digit_orientation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            fixture_data(root)
            args=SimpleNamespace(datasets='SVHN',data_root=str(root),download=False,
                                 batch_size=2,workers=0,cutout=False)
            # Only the fixture checksum is bypassed; the actual torchvision/scipy loader is used.
            with patch('torchvision.datasets.svhn.check_integrity',return_value=True), contextlib.redirect_stdout(io.StringIO()):
                train,test=utils.get_datasets_cutout(args)
            self.assertEqual(train.dataset.split,'train')
            self.assertEqual(test.dataset.split,'test')
            self.assertEqual(test.dataset.labels.tolist(),[1,0,9])
            self.assertIsInstance(train.sampler,RandomSampler)
            self.assertIsInstance(test.sampler,SequentialSampler)
            self.assertEqual([type(x) for x in train.dataset.transform.transforms],
                             [transforms.ToTensor,transforms.Normalize])
            images,labels=next(iter(test))
            self.assertEqual(images.shape,(3,3,32,32))
            self.assertEqual(labels.tolist(),[1,0,9])
            self.assertTrue(torch.all(images[0]==-1))
            self.assertTrue(torch.all(images[1]==1))

    def test_svhn_gets_ten_outputs_and_cifar_class_counts_are_preserved(self):
        for dataset,classes in (('SVHN',10),('CIFAR10',10),('CIFAR100',100)):
            with contextlib.redirect_stdout(io.StringIO()):
                model=utils.get_model(SimpleNamespace(arch='resnet18',datasets=dataset)).eval()
            self.assertEqual(model.fc.out_features,classes)
            with torch.inference_mode():
                self.assertEqual(model(torch.zeros(2,3,32,32)).shape,(2,classes))

    def test_original_trainer_uses_one_sgd_pass_and_two_sam_passes(self):
        for optimizer,schedule,expected in [('SGD','cosine',1),('SGD','step',1),
                                            ('SAM','cosine',2),('FriendlySAM','cosine',2)]:
            with self.subTest(optimizer=optimizer,schedule=schedule), tempfile.TemporaryDirectory() as folder:
                root=Path(folder)
                fixture_data(root)
                model=TinyNet()
                calls=[]
                model.register_forward_hook(lambda network,inputs,outputs: calls.append(network.training))
                arguments=['train.py','--datasets','SVHN','--arch','resnet18','--optimizer',optimizer,
                           '--data-root',str(root),'--epochs','1','--workers','0','--schedule',schedule,
                           '--save-dir',str(root/'checkpoints'),'--log-dir',str(root/'logs')]
                with (patch.object(sys,'argv',arguments),
                      patch('torchvision.datasets.svhn.check_integrity',return_value=True),
                      patch.object(utils,'get_model',return_value=model),
                      patch.object(torch.nn.Module,'cuda',lambda self,*a,**kw:self),
                      patch.object(torch.Tensor,'cuda',lambda self,*a,**kw:self),
                      contextlib.redirect_stdout(io.StringIO())):
                    previous=sys.stdout
                    try:
                        runpy.run_path(str(h1.PROJECT/'train.py'),run_name='__main__')
                    finally:
                        logger=sys.stdout
                        sys.stdout=previous
                        if isinstance(logger,utils.Logger): logger.log.close()
                text=(root/'logs/log').read_text()
                self.assertIn('svhn dataset!',text)
                self.assertIn('cutout: False',text)
                self.assertIn('test err:',text)
                self.assertEqual(sum(calls),expected)
                self.assertEqual(calls.count(False),1)
                self.assertEqual('ori train loss:' in text,optimizer!='SGD')
                initial=torch.load(root/'checkpoints/0.pt',map_location='cpu',weights_only=True)
                state=torch.load(root/'checkpoints/model.th',map_location='cpu',weights_only=True)['state_dict']
                self.assertEqual(state['fc.weight'].shape,(10,3))
                self.assertFalse(torch.equal(state['fc.weight'],initial['fc.weight']))

    def test_vgg16bn_supports_svhn_and_has_separate_configuration_paths(self):
        with contextlib.redirect_stdout(io.StringIO()):
            model=utils.get_model(SimpleNamespace(arch='VGG16BN',datasets='SVHN')).eval()
        with torch.inference_mode():
            self.assertEqual(model(torch.zeros(2,3,32,32)).shape,(2,10))
        paths={h1.run_directory(Path('runs'),opt,1,arch) for arch in h1.MODELS for opt in h1.OPTIMIZERS}
        self.assertEqual(len(paths),6)
        self.assertEqual(h1.run_directory(Path('runs'),'SAM',1).name,
                         'SAM_plain_0.1_1_0.6_200_resnet18_bz128_wd0.001_SVHN_cosine_seed1')
        self.assertIsNone(h1.expected_config('SGD',1,'VGG16BN')['rho'])

    def test_h1_rejects_wrong_dataset_protocol_instead_of_reusing_cifar_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            directory=fixture_run(root,'SAM')
            self.assertEqual(h1.inspect_run(root,'SAM',1,verify=False)['status'],'complete')
            config=json.loads((directory/'run_config.json').read_text())
            config['dataset']='CIFAR10'
            (directory/'run_config.json').write_text(json.dumps(config))
            self.assertEqual(h1.inspect_run(root,'SAM',1,verify=False)['status'],'invalid')

    def test_h1_rejects_short_arrays_and_latest_interrupted_log_session(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            directory=fixture_run(root,'SAM')
            log=directory/'log'
            original=log.read_text()
            log.write_text(original+'test err: [0.1]\n')
            self.assertEqual(h1.inspect_run(root,'SAM',1,verify=False)['status'],'invalid')
            log.write_text(original+'save dir: latest attempt\nStart training:  0 -> 200\n')
            self.assertEqual(h1.inspect_run(root,'SAM',1,verify=False)['status'],'incomplete')

    def test_checkpoints_must_load_strictly_with_ten_classes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            directory=fixture_run(root,'SAM')
            self.assertEqual(h1.inspect_run(root,'SAM',1)['status'],'invalid')
            torch.save({'state_dict':TinyNet().state_dict()},directory/'checkpoints/model.th')
            with patch.object(utils,'get_model',side_effect=lambda args:TinyNet()):
                self.assertEqual(h1.inspect_run(root,'SAM',1)['status'],'complete')
            torch.save({'state_dict':nn.Linear(3,100).state_dict()},directory/'checkpoints/model.th')
            with patch.object(utils,'get_model',side_effect=lambda args:TinyNet()):
                self.assertEqual(h1.inspect_run(root,'SAM',1)['status'],'invalid')

    def test_matching_initialization_is_required_for_a_positive_pair_conclusion(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            fixture_run(root,'SAM',25000)
            friendly=fixture_run(root,'FriendlySAM',25020)
            rows=[h1.inspect_run(root,opt,1,verify=False) for opt in ('SAM','FriendlySAM')]
            pairs=h1.paired_results(rows,[1])
            self.assertTrue(pairs[0]['initialization_match'])
            self.assertAlmostEqual(pairs[0]['difference_pp'],100*20/26032)
            summary=h1.summarize(pairs)
            self.assertEqual(summary['by_model']['resnet18']['decision'],'preliminary_support')
            self.assertEqual(summary['decision'],'pending')
            self.assertFalse(summary['architecture_scope_complete'])
            self.assertIsNone(h1.summarize(pairs)['by_model']['resnet18']['sample_sd_pp'])
            torch.save({'initial':torch.tensor([3.,4.])},friendly/'checkpoints/0.pt')
            invalid=h1.paired_results(rows,[1])
            self.assertEqual(invalid[0]['status'],'invalid_initialization')
            self.assertEqual(h1.summarize(invalid)['decision'],'pending')
            (friendly/'checkpoints/0.pt').write_bytes(b'corrupt initial checkpoint')
            corrupt=h1.paired_results(rows,[1])
            self.assertEqual(corrupt[0]['status'],'invalid_initialization')
            self.assertEqual(h1.summarize(corrupt)['decision'],'pending')

    def test_negative_equal_and_missing_results_are_not_relabelled_as_support(self):
        for difference,expected in ((-.1,'not_supported'),(0,'no_observed_difference')):
            summary=h1.summarize([dict(model='resnet18',primary=True,status='complete',difference_pp=difference)])
            self.assertEqual(summary['by_model']['resnet18']['decision'],expected)
            self.assertEqual(summary['decision'],'pending')
            self.assertFalse(summary['statistical_significance_assessed'])
        self.assertEqual(h1.summarize([dict(model='resnet18',primary=True,status='pending',difference_pp=None)])['decision'],'pending')

    def test_empty_study_generates_pending_report_without_training_or_download(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                h1.main(['--root',str(root/'runs'),'--output-dir',str(root/'analysis'),
                         '--report',str(root/'report.md'),'--no-plots'])
            summary=json.loads((root/'analysis/summary.json').read_text())
            self.assertEqual(summary['decision'],'pending')
            self.assertFalse((root/'runs').exists())
            self.assertEqual(summary['n_requested_pairs'],2)
            self.assertEqual(summary['n_requested_comparisons'],6)
            self.assertIn('not all complete',(root/'report.md').read_text())

    def test_manual_dry_run_has_six_fresh_from_scratch_configurations(self):
        import os,subprocess
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            environment=dict(os.environ,PYTHON=sys.executable,ROOT=str(root/'runs'),DRY_RUN='1',SEEDS='1',MODELS='resnet18 VGG16BN')
            result=subprocess.run(['bash','run_h1.sh','all'],env=environment,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(result.stdout.count('RUN H1:'),6)
            self.assertEqual(result.stdout.count('--datasets SVHN'),6)
            self.assertEqual(result.stdout.count('--epochs 200'),6)
            self.assertNotIn('--pretrained',result.stdout)
            self.assertNotIn('--cutout',result.stdout)
            self.assertFalse((root/'runs').exists())

    def test_architectures_are_not_pooled_and_sgd_cannot_replace_primary_comparison(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for model in h1.MODELS:
                for opt,count in [('SGD',24900),('SAM',25010),('FriendlySAM',25000 if model=='resnet18' else 25020)]:
                    fixture_run(root,opt,count,model=model)
            rows=[h1.inspect_run(root,opt,1,verify=False,model=model)
                  for model in h1.MODELS for opt in h1.OPTIMIZERS]
            self.assertTrue(all(r['status']=='complete' for r in rows))
            pairs=h1.paired_results(rows,[1],list(h1.MODELS))
            summary=h1.summarize(pairs)
            self.assertEqual(summary['decision'],'mixed_not_supported_overall')
            self.assertEqual(summary['by_model']['resnet18']['decision'],'not_supported')
            self.assertEqual(summary['by_model']['VGG16BN']['decision'],'preliminary_support')
            self.assertEqual(summary['n_complete_comparisons'],6)
            for effect in summary['by_model'].values(): self.assertIsNone(effect['sample_sd_pp'])
            self.assertTrue(all(r['difference_pp']>0 for r in pairs if r['baseline']=='SGD'))

    def test_missing_sgd_does_not_hide_completed_primary_result(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for opt,count in [('SAM',25010),('FriendlySAM',25000)]:fixture_run(root,opt,count)
            rows=[h1.inspect_run(root,opt,1,verify=False,model=model)
                  for model in h1.MODELS for opt in h1.OPTIMIZERS]
            pairs=h1.paired_results(rows,[1],list(h1.MODELS))
            summary=h1.summarize(pairs)
            self.assertEqual(summary['decision'],'pending')
            self.assertEqual(summary['by_model']['resnet18']['decision'],'not_supported')
            self.assertEqual(summary['n_complete_comparisons'],1)



if __name__=='__main__':
    unittest.main()
