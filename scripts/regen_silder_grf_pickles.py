"""Regenerate the Silder v4 GRF pickles with the relative COP z ('*ground_force_new_pz').

Runs the same process_hjc_trc -> process_grf -> detect_foot_and_stance chain as
Silder_Preprocessing.ipynb, but writes the transformed .trc to a scratch folder
and the pickles to a staging folder, so the .trc/.mot files IK, ID and SO read
are not touched. Every pickle's existing columns must match the current ones
exactly and the stance windows must match all_stance_segs_v4.pkl; only then are
the old pickles moved to grf_pickles_pre_copz/ and the new ones put in place.
Run with the conda env (the pickles are read by the conda kernel).

usage (repo root): python scripts/regen_silder_grf_pickles.py [--commit]
"""
import argparse
import os
import pickle
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)
from grf_pipeline_utils.signal_processing import (  # noqa: E402
    detect_foot_and_stance,
    process_grf,
    process_hjc_trc,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--commit', action='store_true', help='swap the new pickles in if everything matches')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(REPO, 'config.yaml')))
    sc = cfg['silder']
    root = os.path.join(REPO, sc['data_root'])
    pickle_dir = os.path.join(REPO, sc['results']['v4']['grf_pickles'])
    stage = pickle_dir.rstrip('/\\') + '_staged'
    os.makedirs(stage, exist_ok=True)
    with open(os.path.join(REPO, sc['results']['processed'], 'all_stance_segs_v4.pkl'), 'rb') as f:
        windows = pickle.load(f)
    subjects = [f'OA{i}' for i in sc['OA_subjects']] + [f'Y{i}' for i in sc['Y_subjects']]
    bad = []
    with tempfile.TemporaryDirectory() as scratch:
        for subj in subjects:
            d = os.path.join(root, subj, 'Walking', 'Files_W_HJCs')
            for spd in sc['speeds']:
                for k in range(1, sc['n_trials'] + 1):
                    trial = f'{subj}_{spd}_{k}'
                    heel = process_hjc_trc(os.path.join(d, f'{trial}.trc'),
                                           os.path.join(scratch, f'{trial}_transformed.trc'), [])
                    grf = process_grf(os.path.join(d, f'{trial}.forces'))
                    _, segs = detect_foot_and_stance(heel, grf, 1, trial, stage)
                    new = pd.read_pickle(os.path.join(stage, trial))
                    old = pd.read_pickle(os.path.join(pickle_dir, trial))
                    same = (list(old.columns) == [c for c in new.columns if not c.endswith('new_pz')]
                            and all(np.array_equal(old[c].to_numpy(), new[c].to_numpy()) for c in old.columns))
                    if segs[trial] != windows[subj][trial]:
                        same = False
                    if not same:
                        bad.append(trial)
            print(subj, 'done', flush=True)
    print('%d trials, %d mismatched: %s' % (len(os.listdir(stage)), len(bad), bad[:10]))
    if args.commit and not bad:
        backup = pickle_dir.rstrip('/\\') + '_pre_copz'
        shutil.move(pickle_dir, backup)
        shutil.move(stage, pickle_dir)
        print('swapped in; old pickles kept in', backup)


if __name__ == '__main__':
    main()
