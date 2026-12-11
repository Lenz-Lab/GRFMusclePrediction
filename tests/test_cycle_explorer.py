import numpy as np
import pytest

from grf_pipeline_utils.cycle_explorer import _flatten, cycle_labels, describe_cycle

T = 100


def make_segs():
    """Two subjects; S1 has a right/left cycle in trial 1 and a right one in trial 2."""
    rng = np.random.default_rng(0)
    return {
        'S1': {'grf_y': [rng.random(T) for _ in range(3)],
               'grf_x': [rng.random(T) for _ in range(3)],
               'trial_name': ['S1_100_1', 'S1_100_1', 'S1_100_2']},
        'S2': {'grf_y': [rng.random(T)], 'grf_x': [rng.random(T)], 'trial_name': ['S2_80_1']},
        'time_resampled': [np.linspace(0, 1, T)],
    }


SEG_TIMES = {
    'S1': {'S1_100_1': {'right': [(0.5, 1.2)], 'left': [(1.0, 1.7)]},
           'S1_100_2': {'right': [(0.4, 1.1)]}},
    'S2': {'S2_80_1': {'left': [(0.3, 1.0)], 'right': []}},
}


def test_cycle_labels_follow_data_to_segs_order():
    labels = cycle_labels(make_segs(), SEG_TIMES)
    assert labels['S1'] == [('S1_100_1', 'right', 0.5, 1.2), ('S1_100_1', 'left', 1.0, 1.7),
                            ('S1_100_2', 'right', 0.4, 1.1)]
    assert labels['S2'] == [('S2_80_1', 'left', 0.3, 1.0)]
    assert 'time_resampled' not in labels


def test_cycle_labels_fall_back_to_trial_names_when_misaligned():
    times = {**SEG_TIMES, 'S1': {'S1_100_1': {'right': [(0.5, 1.2)]}}}   # a window missing
    labels = cycle_labels(make_segs(), times)
    assert labels['S1'] == [('S1_100_1', None, None, None), ('S1_100_1', None, None, None),
                            ('S1_100_2', None, None, None)]


def test_flatten_separates_cycles_with_nan():
    rows = np.arange(6.0).reshape(2, 3)
    xs, ys = _flatten(rows, np.array([0.0, 50.0, 100.0]))
    assert len(xs) == len(ys) == 8
    assert np.isnan(ys[3]) and np.isnan(ys[7]) and np.isnan(xs[3])
    assert np.array_equal(ys[[0, 1, 2, 4, 5, 6]], np.arange(6.0))


def test_describe_cycle_reports_trial_status_and_metrics():
    labels = cycle_labels(make_segs(), SEG_TIMES)
    metrics = {'S1': {'contact_pk1_rel': np.array([1.0, 0.71, 0.95])}}
    kept = describe_cycle('S1', 1, labels, None, metrics)
    assert 'S1_100_1' in kept and 'left' in kept and '1.000-1.700 s' in kept and 'kept' in kept
    assert 'pk1 0.71' in kept
    gone = describe_cycle('S1', 1, labels, ['contact_pk1'], metrics)
    assert 'dropped: contact_pk1' in gone


def test_explorer_click_target_highlights_cycle_in_every_panel():
    pytest.importorskip('plotly')
    pytest.importorskip('anywidget')
    from grf_pipeline_utils.cycle_explorer import cycle_explorer

    segs = make_segs()
    box = cycle_explorer(segs, ['grf_y', 'grf_x'], seg_times=SEG_TIMES,
                         dropped=[('S1', 2, ['cap_knee_jrf'])])
    fw, info = box.children
    assert len(fw.data) == 2 * 4                          # kept, dropped, mean, selected per panel
    kept_ids = set(np.asarray(fw.data[0].customdata).tolist())
    dropped_ids = set(np.asarray(fw.data[1].customdata).tolist())
    assert box.cycles[2] == ('S1', 2) and dropped_ids == {2} and kept_ids == {0, 1, 3}
    assert np.allclose(fw.data[2].y, np.mean([segs['S1']['grf_y'][0], segs['S1']['grf_y'][1],
                                              segs['S2']['grf_y'][0]], axis=0))

    box.select(1)                                          # S1 cycle 1 = S1_100_1 left
    assert np.allclose(fw.data[3].y, segs['S1']['grf_y'][1])
    assert np.allclose(fw.data[7].y, segs['S1']['grf_x'][1])
    assert 'S1_100_1' in info.value and 'left' in info.value
    assert fw.layout.title.text == 'Selected: S1_100_1 (left)'
    box.select(2)
    assert 'dropped: cap_knee_jrf' in info.value

    # a click on the kept layer of the second panel, on a point of the last
    # kept cycle (S2) -- the same path a browser click takes
    from plotly.callbacks import InputDeviceState, Points
    trace = fw.data[4]
    point = int(np.flatnonzero(np.asarray(trace.customdata) == 3)[10])
    trace._dispatch_on_click(Points(point_inds=[point], trace_index=4), InputDeviceState())
    assert np.allclose(fw.data[3].y, segs['S2']['grf_y'][0])
    assert 'S2_80_1' in info.value
