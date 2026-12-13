import unittest

import torch

from data import day, labels, rows, seeds, split
from metrics import ood, score, uncertainty
from model import Modulator, exact


class Tests(unittest.TestCase):
    def test_data(self):
        self.assertEqual(len(rows), len({r["seq"] for r in rows}))
        for seed in seeds:
            ids = split(seed)
            self.assertEqual([len(f) for f in ids], [168, 36, 36])
            self.assertEqual(
                torch.cat(ids).unique().tolist(), torch.where(labels >= 0)[0].tolist()
            )
            for f in ids:
                self.assertEqual(
                    labels[f][day[f]].bincount().tolist(),
                    labels[f][~day[f]].bincount().tolist(),
                )

    def test_identity(self):
        x = torch.rand(3, 8, 7, 7)
        for kind in ["quantum", "mps", "classical"]:
            m = Modulator(kind, 3, 8).eval()
            torch.testing.assert_close(m(x), m.head(x.mean((2, 3))))
            m.alpha.data.fill_(0.1)
            m(x).sum().backward()
            self.assertTrue(m.project[1].weight.grad.abs().sum() > 0)
            if kind == "quantum":
                self.assertTrue(m.theta.grad.abs().sum() > 0)

    def test_circuit(self):
        p = exact(torch.zeros(2, 4), torch.zeros(2, 4, 2))
        self.assertTrue(torch.allclose(p[:, 0], torch.ones_like(p[:, 0])))

    def test_metrics(self):
        p = torch.eye(3)
        self.assertEqual(score(torch.arange(3), p, torch.arange(3))["aurc"], 0)
        self.assertEqual(float(uncertainty(p[None])[2].sum()), 0)
        self.assertEqual(ood(torch.zeros(4), torch.ones(3))["auroc"], 1)


if __name__ == "__main__":
    unittest.main()
