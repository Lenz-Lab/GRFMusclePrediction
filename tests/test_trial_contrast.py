import numpy as np
import torch
from torch.utils.data import TensorDataset

from grf_pipeline_utils.trial_contrast import (
    TrialBatchLoader,
    TrialBatchSampler,
    contrast_scale,
    natural_weights,
    trial_contrast_loss,
)


def _labels(n_subj=3, n_trials=4, sizes=(5, 9, 6, 20)):
    subj, trial = [], []
    for s in range(n_subj):
        for t in range(n_trials):
            subj += [s] * sizes[t]
            trial += [t] * sizes[t]
    return np.array(subj), np.array(trial)


def test_loss_matches_direct_computation():
    rng = np.random.default_rng(0)
    subj, trial = _labels()
    pred, true = rng.normal(size=(len(subj), 7, 3)), rng.normal(size=(len(subj), 7, 3))
    scale = np.array([1.0, 2.0, 0.5])
    w = rng.uniform(0.5, 2, len(subj))
    err = (pred - true) / scale
    devs = []
    for s in np.unique(subj):
        means = [err[(subj == s) & (trial == t)].mean(axis=0) for t in np.unique(trial[subj == s])]
        sm = np.mean(means, axis=0)
        devs += [m - sm for m in means]
    expect = (((pred - true) ** 2).mean(axis=(1, 2)) * w).mean() + 3.0 * (np.array(devs) ** 2).mean()
    T = lambda a, dt=torch.float64: torch.tensor(a, dtype=dt)  # noqa: E731
    got = trial_contrast_loss(T(pred), T(true), T(subj, torch.long), T(trial, torch.long), T(w), 3.0, T(scale))
    assert np.isclose(got.item(), expect)


def test_loss_is_plain_mse_without_labels_or_weight():
    pred, true = torch.randn(10, 5, 2), torch.randn(10, 5, 2)
    mse = torch.nn.functional.mse_loss(pred, true)
    assert torch.isclose(trial_contrast_loss(pred, true), mse)
    s, t = torch.zeros(10, dtype=torch.long), torch.arange(10) % 2
    assert torch.isclose(trial_contrast_loss(pred, true, s, t, None, 0.0, torch.ones(2)), mse)


def test_constant_per_subject_offset_has_no_contrast():
    subj, trial = _labels()
    true = torch.randn(len(subj), 6, 2)
    pred = true + torch.tensor(subj, dtype=torch.float32)[:, None, None]   # per-subject bias only
    s, t = torch.tensor(subj), torch.tensor(trial)
    plain = trial_contrast_loss(pred, true, s, t, None, 0.0, torch.ones(2))
    assert torch.isclose(trial_contrast_loss(pred, true, s, t, None, 100.0, torch.ones(2)), plain)


def test_natural_weights_restore_cycle_shares():
    subj, trial = _labels()
    w = natural_weights(subj, trial)
    # a balanced draw (equal count per subject x trial) weighted by w reproduces natural shares
    groups = sorted(set(zip(subj, trial)))
    drawn = {g: w[(subj == g[0]) & (trial == g[1])][0] / len(groups) for g in groups}
    assert np.isclose(sum(drawn.values()), 1.0)
    for g, share in drawn.items():
        assert np.isclose(share, ((subj == g[0]) & (trial == g[1])).mean())


def test_sampler_layout_and_epoch_length():
    subj, trial = _labels()
    smp = TrialBatchSampler(subj, trial, batch_size=33, cycles_per_trial=4, seed=1)
    assert smp.n_subj == 2 and smp.batch_size == 32 and len(smp) == int(np.ceil(len(subj) / 32))
    for idx in smp:
        assert len(idx) == 32
        assert len(set(subj[idx])) == 2
        for s in set(subj[idx]):
            assert np.bincount(trial[idx][subj[idx] == s], minlength=4).tolist() == [4, 4, 4, 4]
    small = TrialBatchSampler(subj, trial, batch_size=8, cycles_per_trial=4, seed=1)
    assert small.n_subj == 1 and small.batch_size == 16


def test_loader_and_scale():
    subj, trial = _labels()
    n = len(subj)
    ds = TensorDataset(torch.randn(n, 5, 2), torch.randn(n, 5, 3), torch.tensor(subj), torch.tensor(trial),
                       torch.tensor(natural_weights(subj, trial)))
    batches = list(TrialBatchLoader(ds, 16))
    assert all(len(b) == 5 and b[0].shape == (16, 5, 2) for b in batches)
    y = torch.cat([torch.randn(100, 4, 2), 1e-3 * torch.randn(100, 4, 1)], dim=2)
    sc = contrast_scale(y)
    assert sc[2] >= y.reshape(-1, 3).std(dim=0).median()
