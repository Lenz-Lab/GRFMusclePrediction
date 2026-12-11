"""
Does the Silder segment filter shape the OA-vs-Y age effects in the labels?

The filter in Silder_Batch_Processing.ipynb (filter_segments) builds its
mean +/- SD bands from ALL subjects pooled -- OA and Y, all three speeds -- and
drops a cycle if any channel leaves its band. A band centred on the pooled
distribution can trim real between-subject structure (age, speed) along with
bad static-optimization solutions and missteps, which would bias the age
analysis. This compares, on ground truth only (no model training):

  none      -- every extracted cycle
  pooled    -- the current filter, exactly as the notebook runs it
  subj_spd  -- per-subject x per-speed robust bands (median +/- k * 1.4826*MAD),
               judged against the same person at the same speed. k is
               calibrated so it drops the same NUMBER of cycles as `pooled`:
               same budget, different allocation.

Stages:
  1. Regenerate the unfiltered, mass-normalized segments exactly as the batch
     notebook does (its cells 3-10), cached to
     data/processed/Silder/Silder_segs_v3_normalized_unfiltered.pkl.
  2. Verify: `pooled` applied to them must reproduce the saved v3
     Silder_{OA,YA}_segs_v3_normalized_filtered pickles exactly.
  3. Report drops by cohort/speed/subject and the per-output OA-vs-Y Hedges g
     under each filter.

Run from the repo root:  python scripts/silder_filter_check.py [--rebuild]
"""
import argparse
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np
import yaml
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from grf_pipeline_utils.data_utils import (  # noqa: E402
    data_to_segs,
    filter_segments,
    filter_segments_by_condition,
    interp_segments,
    normalize_by_mass_in_order,
)

ap = argparse.ArgumentParser()
ap.add_argument('--rebuild', action='store_true', help='re-extract from the .sto files even if cached')
args = ap.parse_args()

cfg = yaml.safe_load(open(os.path.join(REPO, 'config.yaml'), encoding='utf-8'))
processed_dir = os.path.join(REPO, cfg['silder']['results']['processed'])
so_dir = os.path.join(REPO, cfg['silder']['results']['so'])
CACHE = os.path.join(processed_dir, 'Silder_segs_v3_normalized_unfiltered.pkl')

# ── Same constants as Silder_Batch_Processing.ipynb ──────────────────────────
MUSCLES = [m + side for side in ('_r', '_l') for m in [
    'addbrev', 'addlong', 'addmagDist', 'addmagIsch', 'addmagMid', 'addmagProx',
    'bflh', 'bfsh', 'edl', 'ehl', 'fdl', 'fhl', 'gaslat', 'gasmed',
    'glmax1', 'glmax2', 'glmax3', 'glmed1', 'glmed2', 'glmed3',
    'glmin1', 'glmin2', 'glmin3', 'grac', 'iliacus', 'perbrev', 'perlong',
    'psoas', 'recfem', 'semimem', 'semiten', 'soleus',
    'tibant', 'tibpost', 'vasint', 'vaslat', 'vasmed']]
JRF_COL_MAP = {
    'hip_fx':   {'r': 'hip_r_on_femur_r_in_femur_r_fx',         'l': 'hip_l_on_femur_l_in_femur_l_fx'},
    'hip_fy':   {'r': 'hip_r_on_femur_r_in_femur_r_fy',         'l': 'hip_l_on_femur_l_in_femur_l_fy'},
    'hip_fz':   {'r': 'hip_r_on_femur_r_in_femur_r_fz',         'l': 'hip_l_on_femur_l_in_femur_l_fz'},
    'knee_fx':  {'r': 'walker_knee_r_on_tibia_r_in_tibia_r_fx', 'l': 'walker_knee_l_on_tibia_l_in_tibia_l_fx'},
    'knee_fy':  {'r': 'walker_knee_r_on_tibia_r_in_tibia_r_fy', 'l': 'walker_knee_l_on_tibia_l_in_tibia_l_fy'},
    'knee_fz':  {'r': 'walker_knee_r_on_tibia_r_in_tibia_r_fz', 'l': 'walker_knee_l_on_tibia_l_in_tibia_l_fz'},
    'ankle_fx': {'r': 'ankle_r_on_talus_r_in_talus_r_fx',       'l': 'ankle_l_on_talus_l_in_talus_l_fx'},
    'ankle_fy': {'r': 'ankle_r_on_talus_r_in_talus_r_fy',       'l': 'ankle_l_on_talus_l_in_talus_l_fy'},
    'ankle_fz': {'r': 'ankle_r_on_talus_r_in_talus_r_fz',       'l': 'ankle_l_on_talus_l_in_talus_l_fz'},
}
BASE_MUSCLES = sorted({m[:-2] for m in MUSCLES}) + ['achilles']
BASE_JRFS = list(JRF_COL_MAP)
FILTER_KEYS = BASE_MUSCLES + BASE_JRFS + ['grf_x', 'grf_y', 'grf_z', 'cop_x']
RMS_THRESHOLD, MEAN_THRESHOLD = 0.75, 0.33   # notebook values
METADATA_KEYS = {'trial_name'}


# ── Stage 1: regenerate unfiltered segments (notebook cells 3-10) ────────────
def build_unfiltered():
    # The notebook loads all_stance_segs_v{major}.pkl, but only the v1 file
    # exists -- the stance windows are unchanged since v1 (v2 added JRF
    # columns, v3 metadata). Stage 2's exact-reproduction check confirms it.
    all_segs = pickle.load(open(os.path.join(processed_dir, 'all_stance_segs_v1.pkl'), 'rb'))
    segs, _ = data_to_segs(
        muscles=MUSCLES, seg_times=all_segs, problem_trials=[],
        grf_pickle_dir=os.path.join(processed_dir, 'grf_pickles'), muscle_force_dir=so_dir,
        problematic_seg_keys=[], jrf_dir=so_dir,
        jrf_filename='results_JointReaction_JointRxn_ReactionLoads.sto', jrf_col_map=JRF_COL_MAP,
        require_coverage=False)   # v1-v3 SO stops at 2.9 s; reproduce v3 as built
    resampled = {}
    for subj, subj_data in segs.items():
        resampled[subj] = {}
        for key, seg_list in subj_data.items():
            if len(seg_list) == 0:
                resampled[subj][key] = []
            elif key in METADATA_KEYS:
                resampled[subj][key] = list(seg_list)
            else:
                resampled[subj][key], time_resampled = interp_segments(seg_list, 100)
    resampled['time_resampled'] = time_resampled
    masses = {**cfg['silder']['OA_masses'], **cfg['silder']['Y_masses']}
    return normalize_by_mass_in_order(resampled, masses, BASE_MUSCLES + BASE_JRFS + ['grf_x', 'grf_y', 'grf_z'])


if os.path.exists(CACHE) and not args.rebuild:
    unfiltered = pickle.load(open(CACHE, 'rb'))
    print('loaded cached unfiltered segments:', os.path.relpath(CACHE, REPO))
else:
    print('extracting from %s (reads every SO/JRF .sto file; takes a while)...' % os.path.relpath(so_dir, REPO))
    unfiltered = build_unfiltered()
    with open(CACHE, 'wb') as f:
        pickle.dump(unfiltered, f)
    print('cached ->', os.path.relpath(CACHE, REPO))

SUBJ = sorted((s for s, v in unfiltered.items() if isinstance(v, dict)), key=lambda s: (s[:2] != 'OA', int(s.lstrip('OAY'))))
GROUP = {s: 'OA' if s.startswith('OA') else 'Y' for s in SUBJ}
n_seg = {s: len(unfiltered[s]['grf_y']) for s in SUBJ}
speed = {s: np.array([t.split('_')[1] for t in unfiltered[s]['trial_name']]) for s in SUBJ}
print('%d subjects, %d cycles before any filtering' % (len(SUBJ), sum(n_seg.values())))


# ── Stage 2: the current filter must reproduce the saved v3 pickles ──────────
def keep_masks_from(filtered):
    """Per-subject boolean keep-mask, recovered by matching the filtered dict
    back to `unfiltered` (filter_segments preserves order)."""
    masks = {}
    for s in SUBJ:
        src, kept = np.asarray(unfiltered[s]['grf_y']), np.asarray(filtered[s]['grf_y'])
        m, j = np.zeros(len(src), bool), 0
        for i in range(len(src)):
            if j < len(kept) and np.array_equal(src[i], kept[j]):
                m[i], j = True, j + 1
        assert j == len(kept), 'could not align filtered cycles for %s' % s
        masks[s] = m
    return masks


pooled_filtered, pooled_dropped, _ = filter_segments(
    unfiltered, FILTER_KEYS, consistency_mode='any', rms_threshold=RMS_THRESHOLD, mean_threshold=MEAN_THRESHOLD)
saved = {}
for fn in ('Silder_OA_segs_v3_normalized_filtered', 'Silder_YA_segs_v3_normalized_filtered'):
    saved.update({k: v for k, v in pickle.load(open(os.path.join(processed_dir, fn), 'rb')).items() if isinstance(v, dict)})
assert set(saved) == set(SUBJ), 'subject sets differ: %s' % (set(saved) ^ set(SUBJ))
mismatch = []
for s in SUBJ:
    if list(pooled_filtered[s]['trial_name']) != list(saved[s]['trial_name']):
        mismatch.append((s, 'trial_name'))
    for k in FILTER_KEYS + ['cop_z']:
        a, b = pooled_filtered[s][k], saved[s][k]
        # rtol: re-extraction differs from the saved run at float-rounding level
        # (~1e-7 relative) -- same cycles, same values.
        if len(a) != len(b) or not all(np.allclose(x, y, rtol=1e-6, atol=1e-9) for x, y in zip(a, b)):
            mismatch.append((s, k))
if mismatch:
    sys.exit('ABORT: regenerated + current filter does NOT reproduce the saved v3 data: %s ...' % mismatch[:5])
print('verified: regenerated segments + current filter reproduce the saved v3 pickles '
      '(same %d cycles, values equal to float rounding)' % sum(len(saved[s]['grf_y']) for s in SUBJ))
MASKS = {'none': {s: np.ones(n_seg[s], bool) for s in SUBJ}, 'pooled': keep_masks_from(pooled_filtered)}


# ── per-subject x per-speed robust filter, calibrated to the same drop count ─
def subj_speed_flags(k):
    """Keep-masks from filter_segments_by_condition with band multiplier k."""
    _, dropped, _ = filter_segments_by_condition(
        unfiltered, FILTER_KEYS, condition_fn=lambda tn: tn.split('_')[1], band_k=k,
        rms_threshold=RMS_THRESHOLD, mean_threshold=MEAN_THRESHOLD)
    keep = {s: np.ones(n_seg[s], bool) for s in SUBJ}
    for s, i, _ in dropped:
        keep[s][i] = False
    return keep


target = sum((~MASKS['pooled'][s]).sum() for s in SUBJ)
lo, hi = 0.5, 20.0
for _ in range(40):   # bisection on k: wider bands -> fewer drops
    mid = 0.5 * (lo + hi)
    n = sum((~m).sum() for m in subj_speed_flags(mid).values())
    lo, hi = (mid, hi) if n > target else (lo, mid)
K = hi
MASKS['subj_spd'] = subj_speed_flags(K)
print('subj_spd band multiplier k=%.2f (pooled uses 2.5 on pooled SD)' % K)


# ── Stage 3: report ─────────────────────────────────────────────────────────
OUT = [k for k in BASE_MUSCLES + BASE_JRFS]


def drops_table():
    print('\n=== cycles dropped (of %d) ===' % sum(n_seg.values()))
    print('%-10s%8s%8s%8s%9s%9s%9s   %s' % ('filter', 'total', 'OA', 'Y', '80%', '100%', '120%', 'subject x speed cells wiped out'))
    for name, M in MASKS.items():
        d = {s: ~M[s] for s in SUBJ}
        by_g = Counter()
        by_s = Counter()
        wiped = []
        for s in SUBJ:
            by_g[GROUP[s]] += d[s].sum()
            for spd in np.unique(speed[s]):
                sel = speed[s] == spd
                by_s[spd] += d[s][sel].sum()
                if d[s][sel].all():
                    wiped.append('%s@%s' % (s, spd))
        tot = sum(by_g.values())
        print('%-10s%8d%8d%8d%9d%9d%9d   %s' % (name, tot, by_g['OA'], by_g['Y'], by_s['80'], by_s['100'], by_s['120'],
                                           ', '.join(wiped) or '-'))
    n_oa = sum(n_seg[s] for s in SUBJ if GROUP[s] == 'OA')
    print('(before filtering: OA %d cycles, Y %d)' % (n_oa, sum(n_seg.values()) - n_oa))


def subject_peaks(M):
    """Per subject, per output: mean over kept cycles of each cycle's |peak|
    (same definition as CrossVal's cohort-gap section)."""
    return {s: {c: np.abs(np.asarray(unfiltered[s][c])[M[s]]).max(axis=1).mean() for c in OUT}
            for s in SUBJ if M[s].any()}


def hedges(a, b):
    a, b = np.asarray(a), np.asarray(b)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp * (1 - 3 / (4 * (len(a) + len(b)) - 9))


def age_effects():
    G = {}
    for name, M in MASKS.items():
        P = subject_peaks(M)
        oa = [s for s in P if GROUP[s] == 'OA']
        yy = [s for s in P if GROUP[s] == 'Y']
        G[name] = {c: (hedges([P[s][c] for s in oa], [P[s][c] for s in yy]),
                       stats.mannwhitneyu([P[s][c] for s in oa], [P[s][c] for s in yy]).pvalue) for c in OUT}
        gl = {s: np.asarray(unfiltered[s]['glmax1'])[M[s]] + np.asarray(unfiltered[s]['glmax2'])[M[s]]
              + np.asarray(unfiltered[s]['glmax3'])[M[s]] for s in P}
        gs = {s: gl[s].max(axis=1).mean() for s in P}
        G[name]['glmax_sum'] = (hedges([gs[s] for s in oa], [gs[s] for s in yy]),
                                stats.mannwhitneyu([gs[s] for s in oa], [gs[s] for s in yy]).pvalue)
    names = list(MASKS)
    print('\n=== OA-vs-Y Hedges g on subject-mean |peak| (rows: |g| >= 0.5 under any filter, or |change| >= 0.2) ===')
    print('%-12s' % 'output' + ''.join('%16s' % n for n in names) + '%14s' % 'pooled->subj')
    for c in ['glmax_sum'] + OUT:
        gs = [G[n][c][0] for n in names]
        if max(abs(g) for g in gs) < 0.5 and max(gs) - min(gs) < 0.2:
            continue
        cells = ''.join('%11s%s%s' % ('%+.2f' % G[n][c][0], '*' if G[n][c][1] < 0.05 else ' ',
                                      ' ' * 4) for n in names)
        print('%-12s' % c + cells + '%+14.2f' % (G['subj_spd'][c][0] - G['pooled'][c][0]))
    print('(* = MWU p < 0.05)')
    for n in names:
        sig = [c for c in OUT if G[n][c][1] < 0.05]
        print('%-9s %2d outputs differ OA vs Y at p<0.05' % (n, len(sig)))
    a, b = np.array([G['pooled'][c][0] for c in OUT]), np.array([G['subj_spd'][c][0] for c in OUT])
    c0 = np.array([G['none'][c][0] for c in OUT])
    print('mean |g|: none %.3f | pooled %.3f | subj_spd %.3f ; mean |g_subj_spd - g_pooled| = %.3f'
          % (np.abs(c0).mean(), np.abs(a).mean(), np.abs(b).mean(), np.abs(b - a).mean()))


def trigger_channels():
    """Which channels trip each filter (drops can be multi-channel)."""
    pooled_c = Counter()
    for _, _, bad in pooled_dropped:
        pooled_c.update(bad)
    print('\n=== channels most often tripping the pooled filter ===')
    print('  ' + ', '.join('%s %d' % kv for kv in pooled_c.most_common(12)))


drops_table()
trigger_channels()
age_effects()

overlap = sum(((~MASKS['pooled'][s]) & (~MASKS['subj_spd'][s])).sum() for s in SUBJ)
print('\npooled and subj_spd agree on %d of %d dropped cycles' % (overlap, target))
by_subj = defaultdict(lambda: [0, 0, 0])
for s in SUBJ:
    by_subj[s] = [n_seg[s], (~MASKS['pooled'][s]).sum(), (~MASKS['subj_spd'][s]).sum()]
print('\nper-subject drops (cycles: total / pooled / subj_spd), sorted by pooled drop fraction:')
for s in sorted(SUBJ, key=lambda s: -by_subj[s][1] / by_subj[s][0])[:14]:
    t, p, q = by_subj[s]
    print('  %-5s %3d / %3d (%3.0f%%) / %3d (%3.0f%%)' % (s, t, p, 100 * p / t, q, 100 * q / t))
