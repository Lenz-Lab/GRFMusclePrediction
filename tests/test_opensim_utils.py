import pytest

pytest.importorskip('opensim')

from grf_pipeline_utils.opensim_utils import parse_full_ik_log  # noqa: E402


def _run(model, maxes):
    frames = '\n'.join(f'[info] Frame {k} (t = {k / 100}):\t total squared error = 0.001, '
                       f'marker error: RMS = 0.01, max = {m} (R.Heel)' for k, m in enumerate(maxes))
    return (f'               MODEL: {model}\n[info] Running tool .\n{frames}\n'
            f'[info] InverseKinematicsTool completed {len(maxes)} frames in 0.5 second(s).')


def test_parse_full_ik_log_labels_runs_per_subject(tmp_path):
    """A subject missing from the log (Silder Y16) must not shift the trials after it."""
    log = tmp_path / 'Combined_ik_log.txt'
    log.write_text('\n'.join([_run('Y15_scaled', [0.02]), _run('Y17_scaled', [0.05, 0.07])]))
    df = parse_full_ik_log(str(log), ['Y15_80_1', 'Y16_80_1', 'Y17_80_1'])
    assert df['trial_name'].tolist() == ['Y15_80_1', 'Y17_80_1']
    assert df['subject'].tolist() == ['Y15', 'Y17']
    assert df['max_marker_error'].tolist() == [0.02, 0.07]


def test_data_to_segs_refuses_windows_past_the_muscle_data(tmp_path):
    """SO that stops inside a stance (v1-v3: IK/SO end at 2.9 s) must not be stretched."""
    import numpy as np
    import pandas as pd

    from grf_pipeline_utils.data_utils import data_to_segs, write_opensim_table

    tg = np.round(np.arange(0, 1.0001, 0.001), 4)
    cols = [pre + 'ground_force_' + c for pre in ('', '1_')
            for c in ('vx', 'vy', 'vz', 'new_px', 'pz')]
    grf = pd.DataFrame({'time': tg, **{c: np.ones_like(tg) for c in cols}})
    grf.to_pickle(tmp_path / 'S1_80_1')
    ts = np.round(np.arange(0, 0.5001, 0.01), 4)                      # SO stops at 0.5 s
    so_dir = tmp_path / 'SO' / 'S1_80_1'
    so_dir.mkdir(parents=True)
    write_opensim_table(str(so_dir / 'results_forces.sto'),
                        pd.DataFrame({'time': ts, **{f'{m}_{s}': np.ones_like(ts)
                                                     for m in ('soleus', 'gaslat', 'gasmed')
                                                     for s in 'rl'}}))
    kw = dict(muscles=['soleus_r', 'soleus_l', 'gaslat_r', 'gaslat_l', 'gasmed_r', 'gasmed_l'],
              problem_trials=[], grf_pickle_dir=str(tmp_path),
              muscle_force_dir=str(tmp_path / 'SO'),
              problematic_seg_keys=[])
    covered = {'S1': {'S1_80_1': {'left': [(0.1, 0.4)], 'right': []}}}
    segs, _ = data_to_segs(seg_times=covered, **kw)
    assert len(segs['S1']['soleus'][0]) == 31

    past = {'S1': {'S1_80_1': {'left': [(0.1, 0.4)], 'right': [(0.3, 0.7)]}}}
    with pytest.raises(ValueError, match='1 stance windows extend past'):
        data_to_segs(seg_times=past, **kw)
    segs, _ = data_to_segs(seg_times=past, require_coverage=False, **kw)
    # the old behaviour: muscle segment shorter than the GRF one (stretched when resampled)
    assert len(segs['S1']['grf_y'][1]) == 401 and len(segs['S1']['soleus'][1]) == 21
