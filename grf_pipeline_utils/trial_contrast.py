"""Within-person trial-contrast loss (Uhlrich v4.1) and the batches it needs.

Trained with plain MSE, the treadmill networks rank people's change between trials but shrink
it: about 45% of each person's baseline -> final no-feedback change in the late-stance knee peak
(results/training_runs/v4/uhlrich_change.py). The term added here is the within-person version
of the cohort-contrast term (Silder v4.1): it penalizes each trial's mean signed error differing
from the same subject's mean signed error, per time point and output channel. It is zero when a
subject's predictions are off by the same amount in every trial, so the change between trials is
reproduced; a constant per-subject bias is left to the MSE term.

Random batches hold about 2 cycles per subject and trial, which would make the term mostly noise,
so training batches are whole subjects x every trial x `cycles_per_trial` cycles
(TrialBatchLoader). Those batches draw each subject and trial equally often; `natural_weights`
reweights the MSE term so it still weights cycles as plain random batches would (retention alone
is 45% of the cycles), which keeps the loss term the only change from MSE training.

Labels are used in training only; inference is unchanged.
"""
import math

import numpy as np
import torch

CYCLES_PER_TRIAL = 4
_KEY = 10_000   # group key = subject * _KEY + trial; trial codes must stay below it


def contrast_scale(y):
    """Per-channel scale for the term: the training SD, floored at the median channel SD.

    The raw SD (Silder v4.1) gave near-zero-force muscles up to ~30,000x more contrast than
    squared-error weight; the floor is Silder v4.2's fix. y: (N, T, C) tensor."""
    sd = y.reshape(-1, y.shape[-1]).std(dim=0)
    return torch.maximum(sd, sd.median()) + 1e-6


def natural_weights(subj, trial):
    """Per-cycle MSE weight undoing the balanced draw: a cycle's (subject, trial) share of the data
    over that group's share of the draws (1 / (n_subjects * trials of its subject)). Mean 1 over a
    balanced draw. subj, trial: integer arrays, one per row."""
    subj, trial = np.asarray(subj, np.int64), np.asarray(trial, np.int64)
    key = subj * _KEY + trial
    _, inv, n_g = np.unique(key, return_inverse=True, return_counts=True)
    subjects, s_inv = np.unique(subj, return_inverse=True)
    k_s = np.array([len(np.unique(trial[subj == s])) for s in subjects])
    return (n_g[inv] * len(subjects) * k_s[s_inv] / len(subj)).astype(np.float32)


def trial_contrast_loss(pred, true, subj=None, trial=None, mse_w=None, weight=0.0, ch_scale=None):
    """Weighted MSE + weight * mean squared (trial mean error - subject mean error).

    pred, true: (B, T, C). subj, trial: (B,) integer tensors. mse_w: (B,) or None (plain MSE).
    The subject mean averages that subject's trial means, so each trial counts equally. Only
    subjects with >= 2 trials in the batch contribute; without labels this is plain MSE."""
    sq = (pred - true) ** 2
    base = sq.mean() if mse_w is None else (sq.mean(dim=(1, 2)) * mse_w).mean()
    if subj is None or weight <= 0:
        return base
    err = (pred - true) / ch_scale
    # Group sums as one-hot matrix products, not index_add: index_add's CUDA atomics sum in a
    # different order each run, so seeded runs did not repeat (fold-0 test share 1.10 vs 0.24).
    gk, g_inv = torch.unique(subj.long() * _KEY + trial.long(), return_inverse=True)
    g_oh = torch.nn.functional.one_hot(g_inv, len(gk)).to(err.dtype)            # (B, G)
    g_mean = torch.einsum('bg,btc->gtc', g_oh, err) / g_oh.sum(0)[:, None, None]
    sk, s_inv = torch.unique(gk // _KEY, return_inverse=True)
    s_oh = torch.nn.functional.one_hot(s_inv, len(sk)).to(err.dtype)            # (G, S)
    s_n = s_oh.sum(0)
    s_mean = torch.einsum('gs,gtc->stc', s_oh, g_mean) / s_n[:, None, None]
    keep = s_n[s_inv] > 1
    if not bool(keep.any()):
        return base
    return base + weight * ((g_mean - s_mean[s_inv])[keep] ** 2).mean()


class TrialBatchSampler:
    """Index batches of `n_subj` subjects x every trial of each x `cycles_per_trial` cycles.

    n_subj = max(1, batch_size // (trials x cycles_per_trial)), so a batch size below one
    subject's block is rounded up to one subject (16 -> 32 for 8 trials x 4 cycles). Subjects are
    drawn without replacement within a batch, cycles without replacement within a (subject, trial)
    of a batch (with replacement if a trial has fewer cycles). An epoch is ceil(N / batch) batches,
    as many cycles as one pass of plain batches. The RNG is seeded from torch's, so
    torch.manual_seed fixes it."""

    def __init__(self, subj, trial, batch_size, cycles_per_trial=CYCLES_PER_TRIAL, seed=None):
        subj, trial = np.asarray(subj), np.asarray(trial)
        self.groups = []
        for s in np.unique(subj):
            rows = np.flatnonzero(subj == s)
            self.groups.append([rows[trial[rows] == t] for t in np.unique(trial[rows])])
        n_trials = max(len(g) for g in self.groups)
        self.k = cycles_per_trial
        self.n_subj = min(len(self.groups), max(1, batch_size // (n_trials * cycles_per_trial)))
        self.batch_size = self.n_subj * n_trials * cycles_per_trial
        self.n_batches = math.ceil(len(subj) / self.batch_size)
        if seed is None:
            seed = int(torch.randint(0, 2 ** 31 - 1, ()).item())
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            subs = self.rng.choice(len(self.groups), self.n_subj, replace=False)
            yield np.concatenate([self.rng.choice(rows, self.k, replace=len(rows) < self.k)
                                  for s in subs for rows in self.groups[s]])


class TrialBatchLoader:
    """Iterates a TensorDataset (X, y, subj, trial, mse_w) in TrialBatchSampler batches, indexing
    the tensors directly (one gather per tensor per batch)."""

    def __init__(self, dataset, batch_size, cycles_per_trial=CYCLES_PER_TRIAL):
        self.dataset = dataset
        self.tensors = dataset.tensors
        self.sampler = TrialBatchSampler(self.tensors[2].cpu().numpy(), self.tensors[3].cpu().numpy(),
                                         batch_size, cycles_per_trial)

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        dev = self.tensors[0].device
        for idx in self.sampler:
            idx = torch.as_tensor(idx, device=dev)
            yield tuple(t[idx] for t in self.tensors)


def label_codes(subject_ids, trial_names):
    """Integer subject and trial codes, one per row (sorted unique names)."""
    s = np.unique(np.asarray(subject_ids).astype(str), return_inverse=True)[1]
    t = np.unique(np.asarray(trial_names).astype(str), return_inverse=True)[1]
    return s.astype(np.int64), t.astype(np.int64)
