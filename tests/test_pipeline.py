"""Synthetic tests only; output is isolated in a temporary directory."""
import sys, tempfile, unittest, copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import experiments as e
import numpy as np, torch
from unittest.mock import patch

class TestPipeline(unittest.TestCase):
    def test_math(self):
        p=np.array([[1.,0,0,0,0,0,0],[0,1.,0,0,0,0,0]])
        self.assertAlmostEqual(e.calibration(p,np.array([0,1]),10)[0],0.)
        self.assertTrue(np.allclose(e.entropy(p),0.))
        _,r=e.risk_curve(np.array([0,1]),np.array([0,0]),np.array([0.1,0.9]))
        self.assertTrue(np.allclose(r,[0,.5]))
    def test_dropout(self):
        e.seed_all(42); model=e.SimpleCNN(.5); x=torch.ones(4,3,28,28)
        model.eval(); self.assertTrue(torch.equal(model(x),model(x)))
        model.classifier[3].train(); self.assertFalse(torch.equal(model(x),model(x)))
    def test_smoke(self):
        rng=np.random.default_rng(5)
        splits={s:(rng.integers(0,256,(n*7,28,28,3),dtype=np.uint8),np.tile(np.arange(7),n)) for s,n in [('train',4),('val',2),('test',2)]}
        cfg=copy.deepcopy(e.read_config()); cfg['training'].update(seeds=[42,123],learning_rates=[.001],dropout_rates=[.3],epochs=1,patience=1,batch_size=8,cpu_threads=2,device='cpu'); cfg['inference']['mc_passes']=3
        meta={'variant':'corrected','filename':'SYNTHETIC_TEST_ONLY','sha256':'TEST','source':'TEST','sizes':{k:len(v[1]) for k,v in splits.items()}}
        with tempfile.TemporaryDirectory() as d,patch.object(e,'load_data',return_value=(splits,meta)):
            p=Path(d); result=e.run(cfg,p)
            self.assertEqual(result['status'],'complete'); self.assertEqual(set(result['metrics']),set(e.MODES))
            self.assertEqual(len(list((p/'models').glob('*.pth'))),4)
            self.assertTrue((p/'figures'/'risk_coverage.png').exists())
            self.assertTrue((p/'results'/'aggregate.csv').exists())
            ck=torch.load(next((p/'models').glob('*.pth')),map_location='cpu',weights_only=True)
            e.SimpleCNN(ck['dropout']).load_state_dict(ck['state_dict'])

if __name__=='__main__': unittest.main()
