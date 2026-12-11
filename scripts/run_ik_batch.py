"""
Batch inverse kinematics for the Silder dataset.

v4+ (default): every trial over its whole marker file, with silder.results.v4's
scaled models, writing raw + filtered IK, per-trial per-marker error tables and
ik_summary.csv to silder.results.v4. Two passes: every trial with all markers,
then the trials where a marker cluster moved as a block (find_offset_clusters:
every marker of the cluster further than --cluster-offset m from its model
marker) re-run with that cluster switched off.

v1-v3 (--version 3.0): the shared results.ik_* folders, no error tables or
second pass. (IK now always covers the whole marker file; the v1-v3 IK on disk
stops at the setup's 2.9 s.)

    python scripts/run_ik_batch.py [--version 4.0] [--workers 8]
                                   [--subjects OA1 Y2] [--cluster-offset 0.08]
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo_root)

from grf_pipeline_utils.data_utils import find_offset_clusters, read_ik_marker_errors  # noqa: E402

with open(os.path.join(repo_root, 'config.yaml')) as f:
    cfg = yaml.safe_load(f)


def paths(version):
    res = cfg['silder']['results']
    v = res['v4'] if int(version.split('.')[0]) >= 4 else res
    p = {k: os.path.join(repo_root, v[k])
         for k in ('scaling', 'transformed', 'ik_raw', 'ik_filtered')}
    p['ik'] = os.path.join(repo_root, v['ik'])
    p['ik_errors'] = os.path.join(repo_root, v['ik_errors']) if 'ik_errors' in v else None
    p['root'] = os.path.join(repo_root, cfg['silder']['data_root'])
    p['setup'] = os.path.join(repo_root, cfg['silder']['opensim_setup_dir'])
    return p


def run_subject(subj, trials, disabled, p):
    """IK for one subject's trials (one model load); disabled: {trial: [markers]}."""
    import opensim as osim

    from grf_pipeline_utils.opensim_utils import inverse_kinmatics
    osim.Logger.setLevelString('error')
    model = osim.Model(os.path.join(p['scaling'], f'{subj}_scaled.osim'))
    for trial in trials:
        trc = os.path.join(p['transformed'], f'{trial}_transformed.trc')
        inverse_kinmatics(root_dir=p['root'], tracking_data_filepath=trc,
                          model=model, ik_raw_dir=p['ik_raw'], ik_filtered_dir=p['ik_filtered'],
                          setup_dir=p['setup'], marker_errors_dir=p['ik_errors'],
                          disabled_markers=disabled.get(trial, ()))
        print(f'  {trial}' + (f'  (off: {",".join(disabled[trial])})' if trial in disabled else ''),
              flush=True)
    return subj


def run(jobs, disabled, p, workers):
    """jobs: {subject: [trials]}, spread over worker processes."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in [pool.submit(run_subject, s, t, disabled, p) for s, t in jobs.items()]:
            fut.result()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--version', default='4.0')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument('--subjects', nargs='*')
    ap.add_argument('--cluster-offset', type=float, default=0.08,
                    help='m; a cluster with every marker this far off is switched off')
    ap.add_argument('--summary-only', action='store_true',
                    help='rebuild ik_summary.csv from the error tables without running IK')
    args = ap.parse_args()
    p = paths(args.version)
    s = cfg['silder']
    subjects = args.subjects or ([f'OA{i}' for i in s['OA_subjects']]
                                 + [f'Y{i}' for i in s['Y_subjects']])
    jobs = {subj: [f'{subj}_{spd}_{i}' for spd in s['speeds'] for i in range(1, s['n_trials'] + 1)]
            for subj in subjects}
    if args.summary_only:
        write_summary(p, [t for ts in jobs.values() for t in ts], partial=bool(args.subjects))
        return

    print(f'IK pass 1: {sum(map(len, jobs.values()))} trials, {args.workers} workers', flush=True)
    run(jobs, {}, p, args.workers)
    if p['ik_errors'] is None:
        return

    errors = read_ik_marker_errors(p['ik_errors'], [t for ts in jobs.values() for t in ts])
    disabled = {}
    for trial, err in errors.items():
        clusters = find_offset_clusters(err.drop(columns=['rms', 'max', 'max_marker']),
                                        args.cluster_offset)
        if clusters:
            disabled[trial] = sorted(m for ms in clusters.values() for m in ms)
    if disabled:
        print(f'IK pass 2: {len(disabled)} trials with an offset marker cluster', flush=True)
        again = {}
        for trial in disabled:
            again.setdefault(trial.split('_')[0], []).append(trial)
        run(again, disabled, p, args.workers)
    write_summary(p, [t for ts in jobs.values() for t in ts], partial=bool(args.subjects))


def _disabled_markers(path):
    """Markers switched off for a trial, from its error table's header comment."""
    with open(path) as f:
        for line in f:
            if line.strip() == 'endheader':
                break
            if 'disabled:' in line:
                return line.split('disabled:')[1].strip()
    return ''


def write_summary(p, trials, partial=False):
    """ik_summary.csv: one row per trial from its per-marker error table (cm)."""
    errors = read_ik_marker_errors(p['ik_errors'], trials)
    rows = []
    for trial, err in errors.items():
        markers = err.drop(columns=['time', 'rms', 'max', 'max_marker'])
        rows.append(dict(trial=trial, start=err['time'].iloc[0], end=err['time'].iloc[-1],
                         frames=len(err),
                         rms_cm=100 * err['rms'].mean(),        # mean per-frame RMS
                         mean_max_cm=100 * err['max'].mean(),   # mean per-frame worst marker
                         max_cm=100 * err['max'].max(),         # worst frame
                         worst_marker=err['max_marker'].mode().iloc[0],
                         missing_samples=int(markers.isna().sum().sum()),
                         disabled=_disabled_markers(os.path.join(p['ik_errors'],
                                                                 f'{trial}_marker_errors.sto'))))
    summary = pd.DataFrame(rows)
    out = os.path.join(p['ik'], 'ik_summary.csv')
    if partial and os.path.exists(out):           # subset run: update those rows only
        old = pd.read_csv(out, keep_default_na=False)
        summary = pd.concat([old[~old.trial.isin(summary.trial)], summary])
    summary.sort_values('trial').to_csv(out, index=False, float_format='%.4f')
    print(f'wrote {out}: median RMS {np.median(summary.rms_cm):.2f} cm, '
          f'{(summary.disabled != "").sum()} trials with a cluster switched off', flush=True)


if __name__ == '__main__':
    main()
