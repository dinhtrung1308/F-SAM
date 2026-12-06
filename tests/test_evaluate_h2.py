"""H2 scientific invariants; tiny models only, no training or external data."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
import evaluate_h2 as h2


class H2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def loader(self):
        return DataLoader(TensorDataset(torch.arange(15,dtype=torch.float32).reshape(5,3)/10,
                                        torch.tensor([0,1,0,1,0])),batch_size=2)

    def test_global_normalization_and_seeded_directions_are_shared(self):
        params=[torch.zeros(2,3),torch.zeros(4)]
        left=h2.make_direction(params,42);right=h2.make_direction(params,42)
        self.assertAlmostEqual(h2.tensor_norm(left),1.,places=6)
        self.assertEqual(h2.tensor_digest(left),h2.tensor_digest(right))
        self.assertNotEqual(h2.tensor_digest(left),h2.tensor_digest(h2.make_direction(params,43)))
        self.assertLess(h2.tensor_norm([left[0]]),1.)

    def test_radii_start_from_original_weights_not_previous_perturbation(self):
        model=nn.Linear(3,2);original=[p.detach().clone() for p in model.parameters()]
        seen=[]
        def evaluation(network,loader,device):
            seen.append([p.detach().clone() for p in network.parameters()]);return 1.,50.
        with patch.object(h2,'evaluate',side_effect=evaluation):
            h2.measure(model,None,'cpu',[.1,.5],1,42)
        direction=h2.make_direction(list(model.parameters()),42)
        for index,radius in [(1,.1),(2,.5)]:
            for actual,start,u in zip(seen[index],original,direction):
                torch.testing.assert_close(actual,start+radius*u)
        for p,start in zip(model.parameters(),original):self.assertTrue(torch.equal(p,start))

    def test_parameters_and_batchnorm_buffers_are_restored_without_gradients(self):
        model=nn.Sequential(nn.BatchNorm1d(3),nn.Linear(3,2)).eval()
        original=copy.deepcopy(model.state_dict());audit={}
        with patch.object(torch.Tensor,'backward',side_effect=AssertionError('Backward is forbidden')):
            rows=h2.measure(model,self.loader(),'cpu',[.1,.5],2,42,audit)
        self.assertEqual(len(rows),5)
        self.assertTrue(all(torch.equal(value,original[key]) for key,value in model.state_dict().items()))
        self.assertTrue(audit['parameters_restored'] and audit['buffers_restored'] and audit['parameter_gradients_absent'])
        self.assertTrue(all(not p.grad for p in model.parameters()))
        for row in rows:self.assertAlmostEqual(row['effective_norm'],row['radius'],places=5)

    def test_failure_restores_weights_and_buffers(self):
        model=nn.Sequential(nn.BatchNorm1d(3),nn.Linear(3,2)).eval()
        original=copy.deepcopy(model.state_dict());calls=[];audit={}
        def fail(network,loader,device):
            calls.append(1)
            if len(calls)==1:return 1.,50.
            network[0].running_mean.add_(1)
            raise RuntimeError('simulated inference failure')
        with patch.object(h2,'evaluate',side_effect=fail),self.assertRaisesRegex(RuntimeError,'simulated'):
            h2.measure(model,None,'cpu',[.1],1,42,audit)
        self.assertTrue(all(torch.equal(value,original[key]) for key,value in model.state_dict().items()))
        self.assertTrue(audit['parameters_restored'] and audit['buffers_restored'])

    def rows(self,sam=(.2,.4),fsam=(.1,.2)):
        rows=[]
        for opt,base,changes in [('SAM',10.,sam),('F-SAM',1.,fsam)]:
            rows.append(dict(optimizer=opt,radius=0.,direction=-1,loss=base,accuracy=90.,loss_increase=0.,accuracy_drop_pp=0.))
            for k,change in enumerate(changes):
                for radius in [.1,.5]:
                    rows.append(dict(optimizer=opt,radius=radius,direction=k,loss=base+change,
                                     accuracy=90.,loss_increase=change,accuracy_drop_pp=0.))
        return rows

    def test_effect_uses_paired_loss_changes_not_absolute_baseline_losses(self):
        summary,paired,result=h2.summarize(self.rows(),[.1,.5],2)
        self.assertAlmostEqual(result['primary_effect'],.15)
        self.assertEqual(result['decision'],'descriptive_support')
        self.assertAlmostEqual(result['primary_effect'],sum(r['sam_minus_fsam_mean_loss_increase'] for r in paired)/2)
        self.assertFalse(result['statistical_significance_assessed'])
        self.assertEqual(result['training_seed_count'],1)

    def test_negative_changes_are_kept_and_cannot_be_relabelled_as_support(self):
        summary,paired,result=h2.summarize(self.rows(sam=(-.02,-.04),fsam=(-.01,-.01)),[.1,.5],2)
        self.assertAlmostEqual(result['primary_effect'],-.02)
        self.assertEqual(result['decision'],'not_supported')
        self.assertTrue(any(r['loss_increase_mean']<0 for r in summary))

    def test_missing_or_duplicate_directions_are_rejected(self):
        for rows in [self.rows()[:-1],self.rows()+[self.rows()[-1]]]:
            with self.assertRaisesRegex(ValueError,'Missing or duplicate'):h2.summarize(rows,[.1,.5],2)

    def test_sgd_does_not_change_the_primary_sam_fsam_decision(self):
        rows=self.rows()
        sgd=[dict(r,optimizer='SGD',loss_increase=100. if r['radius'] else 0.) for r in rows if r['optimizer']=='SAM']
        result=h2.summarize(sgd+rows,[.1,.5],2)[2]
        self.assertAlmostEqual(result['primary_effect'],.15)
        self.assertEqual(result['decision'],'descriptive_support')

    def test_evaluation_counts_last_batch_and_is_inference_only(self):
        model=nn.Linear(3,2).eval()
        loss,accuracy=h2.evaluate(model,self.loader(),'cpu')
        self.assertGreaterEqual(loss,0);self.assertTrue(0<=accuracy<=100)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


    def test_combined_report_keeps_architectures_separate_and_reports_mixed_signs(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);directories=[]
            for arch,fsam in [('resnet18',(.1,.2)),('VGG16BN',(.3,.5))]:
                directory=root/arch;directory.mkdir();directories.append(directory)
                rows=self.rows(fsam=fsam)
                rows+=[dict(r,optimizer='SGD') for r in rows if r['optimizer']=='SAM']
                summary,_,result=h2.summarize(rows,[.1,.5],2)
                h2.write_csv(directory/'summary.csv',summary)
                config=dict(status='complete',fixed_main_protocol=True,arch=arch,subset_indices=[1,2],
                            total_seconds=1.,radii=[.1,.5],
                            full_test_verification={opt:dict(accuracy_pct=96.) for opt in ['SGD','SAM','F-SAM']})
                (directory/'config.json').write_text(json.dumps(config))
                (directory/'result.json').write_text(json.dumps(result))
                for name in ['H2_REPORT.md','H2_loss_increase.png','H2_accuracy_drop.png']:
                    (directory/name).write_bytes(b'old duplicate')
            raw_before=[(directory/'summary.csv').read_bytes() for directory in directories]
            with contextlib.redirect_stdout(io.StringIO()):h2.write_combined_report(directories,root/'report.md')
            report=(root/'report.md').read_text()
            self.assertIn('Mixed evidence',report)
            self.assertTrue((root/'H2_loss_increase.png').is_file())
            self.assertTrue((root/'H2_accuracy_drop.png').is_file())
            self.assertTrue((root/'manifest.json').is_file())
            self.assertEqual(raw_before,[(directory/'summary.csv').read_bytes() for directory in directories])
            self.assertTrue(all(not (directory/'H2_REPORT.md').exists() for directory in directories))
            self.assertIn('ResNet-18',report);self.assertIn('VGG16-BN',report)
            config['fixed_main_protocol']=False
            (directories[-1]/'config.json').write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError,'main-protocol'):h2.write_combined_report(directories,root/'invalid.md')



    def test_historical_precision_validation_restores_main_precision(self):
        trained=dict(final_test_accuracy_pct=80.,final_test_loss=1.)
        original=torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32=False
        try:
            with patch.object(h2,'evaluate',side_effect=[(1.,79.9),(1.,80.)]):
                result=h2.verify_full_test(None,None,'cuda',trained)
            self.assertTrue(result['checkpoint_validated'])
            self.assertFalse(result['matches_log'])
            self.assertTrue(result['historical_precision_verification']['matches_log'])
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            with patch.object(h2,'evaluate',side_effect=[(1.,79.),(1.,78.)]),self.assertRaisesRegex(ValueError,'either precision'):
                h2.verify_full_test(None,None,'cuda',trained)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
        finally:torch.backends.cudnn.allow_tf32=original



if __name__=='__main__':unittest.main()
