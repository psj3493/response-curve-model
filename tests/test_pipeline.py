"""Test the model and the pipeline on synthetic data."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'response_curve'
sys.path.insert(0, str(PKG / 'core'))
import train_dynamics as td  # noqa: E402


def synthetic_npz(path, n=15):
    """Synthetic participants that follow the response curve, saved in the dataset_1h.npz format."""
    td.make_synthetic(str(path), N=n)
    z = dict(np.load(path))
    z['participants'] = np.array([f'p{i:03d}_synthetic' for i in range(1, n + 1)])
    np.savez_compressed(path, **z)


class TestCurve(unittest.TestCase):
    def test_curve_values(self):
        import torch

        b, s, k = torch.tensor([300.0]), torch.tensor([0.4]), torch.tensor([0.2])
        self.assertAlmostEqual(td.ReboundNet.curve(b, s, k, torch.tensor([0.0])).item(), 180.0, places=4)
        far = td.ReboundNet.curve(b, s, k, torch.tensor([1000.0])).item()
        self.assertAlmostEqual(far, 300.0, places=3)  # The response fades back to the usual level b.

    def test_samples_stay_within_person(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'syn.npz'
            synthetic_npz(p)
            data = td.load_npz(p)
            rows = td.build_samples(data, data['H'])
            self.assertTrue(rows)
            for r in rows:
                self.assertGreaterEqual(r['t_tgt'], 0)  # Target day is in the intervention period.
                self.assertEqual(r['t_tgt'] - r['t_cut'], data['H'])


class TestPipeline(unittest.TestCase):
    def test_reproduce_one_fold(self):
        """Train every head of one backbone for one fold (1 epoch, 1 seed) and evaluate."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'syn.npz'
            synthetic_npz(p)
            out = Path(tmp) / 'run'
            subprocess.run(
                [
                    sys.executable,
                    '-m',
                    'response_curve',
                    'reproduce',
                    '--data',
                    str(p),
                    '--out',
                    str(out),
                    '--backbones',
                    'gru',
                    '--folds',
                    '0',
                    '--seeds',
                    '1',
                    '--epochs',
                    '1',
                    '--skip',
                    'sensitivity,holdout',
                    '--workers',
                    '2',
                ],
                check=True,
                cwd=ROOT,
            )
            pred = pd.read_csv(out / 'cv' / 'main' / 'gru_dyncons_fold0' / 'predictions.csv')
            for c in ('gru_dyncons', 'gru_dyncons_s_frac', 'gru_dyncons_k'):
                self.assertIn(c, pred)
            self.assertTrue(((pred.gru_dyncons_s_frac > 0) & (pred.gru_dyncons_s_frac < 1)).all())
            m = pd.read_csv(out / 'cv' / 'eval' / 'metrics_summary.csv')
            self.assertEqual(set(m[m.backbone == 'gru']['head']), {'plain', 'direct', 'dynamics', 'dyncons'})
            self.assertTrue((out / 'cv' / 'types' / 'person_sk_79.csv').exists())


if __name__ == '__main__':
    unittest.main()
