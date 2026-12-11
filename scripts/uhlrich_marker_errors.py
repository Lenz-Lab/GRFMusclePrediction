"""Per-marker IK error tables for the Uhlrich et al. (2022) dataset.

Its IK came with the dataset, so there is no OpenSim run of ours to report
marker errors. This recomputes them from each trial's model marker locations
(IK/{trial}/output/{trial}_ik_model_marker_locations.sto) and its .trc, for the
markers the trial's IK setup tracked, and writes
{ik_errors}/{Subject}_{trial}_marker_errors.sto -- the table
read_ik_marker_errors reads for the IK-marker rule in Uhlrich_Batch_Processing.

usage (repo root): python scripts/uhlrich_marker_errors.py [--version 4.0]
"""
import argparse
import os
import sys

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)
from grf_pipeline_utils.data_utils import (  # noqa: E402
    ik_marker_errors_from_locations,
    ik_tracked_markers,
    write_opensim_table,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--version', default='4.0')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(REPO, 'config.yaml')))
    u = cfg['uhlrich']
    res = u['results']['v%s' % args.version.split('.')[0]]
    data_dir = os.path.join(REPO, u['data_root'])
    out_dir = os.path.join(REPO, res['ik_errors'])
    os.makedirs(out_dir, exist_ok=True)
    print('%-28s %6s %8s %8s  %s' % ('trial', 'frames', 'rms_cm', 'max_cm', 'worst marker'))
    for sid in u['subject_ids']:
        subj = f'Subject{sid}'
        for trial in u['trial_names']:
            ik = os.path.join(data_dir, subj, 'IK', trial)
            trc = os.path.join(data_dir, subj, 'ExpmtlData', 'MarkerData', f'{trial}.trc')
            loc = os.path.join(ik, 'output', f'{trial}_ik_model_marker_locations.sto')
            if not (os.path.exists(trc) and os.path.exists(loc)):
                print(f'{subj}_{trial}: missing .trc or marker locations, skipped')
                continue
            markers = ik_tracked_markers(os.path.join(ik, f'Setup_IK_{trial}.xml'))
            err = ik_marker_errors_from_locations(trc, loc, markers)
            write_opensim_table(os.path.join(out_dir, f'{subj}_{trial}_marker_errors.sto'), err,
                                name=f'{subj}_{trial}_marker_errors',
                                comment='IK marker errors (m), from the model marker locations')
            e = err.drop(columns='time').to_numpy()
            worst = err.columns[1:][np.nanargmax(np.nanmax(e, axis=0))]
            print('%-28s %6d %8.2f %8.2f  %s' % (f'{subj}_{trial}', len(err),
                  100 * np.sqrt(np.nanmean(e ** 2)), 100 * np.nanmax(e), worst))


if __name__ == '__main__':
    main()
