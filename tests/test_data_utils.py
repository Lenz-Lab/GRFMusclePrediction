import numpy as np
import pytest

from grf_pipeline_utils.data_utils import (
    _read_trc,
    clip_stances_to_capture,
    exclude_segments,
    filter_segments,
    filter_segments_by_condition,
    filter_segments_by_rules,
    filter_segs_by_metadata,
    find_offset_clusters,
    flatten_to_muscle_dict,
    get_all_segments,
    interp_segments,
    match_runs_to_trials,
    normalize_by_mass_in_order,
    pack_metadata,
    parse_ik_log_frames,
    read_ik_marker_errors,
    stance_kinematic_checks,
    stance_reserve_fractions,
    trc_zero_gaps_to_nan,
    write_opensim_table,
)

# ── interp_segments ────────────────────────────────────────────────────────────

def test_interp_output_length():
    """All resampled segments should have exactly n_interp_points timepoints."""
    segments = [np.random.rand(47), np.random.rand(83), np.random.rand(61)]
    resampled, _ = interp_segments(segments, n_interp_points=100)
    for seg in resampled:
        assert len(seg) == 100


def test_interp_preserves_endpoints():
    """Endpoint values should be preserved after interpolation."""
    seg = np.array([0.0, 0.5, 1.0])
    resampled, _ = interp_segments([seg], n_interp_points=10)
    assert np.isclose(resampled[0][0],  0.0, atol=1e-6)
    assert np.isclose(resampled[0][-1], 1.0, atol=1e-6)


def test_interp_returns_time_vector():
    """Time vectors should be in [0, 1] and have correct length."""
    segments = [np.random.rand(50)]
    _, time = interp_segments(segments, n_interp_points=100)
    assert len(time[0]) == 100
    assert np.isclose(time[0][0],  0.0, atol=1e-6)
    assert np.isclose(time[0][-1], 1.0, atol=1e-6)


def test_interp_constant_segment():
    """A constant segment should remain constant after interpolation."""
    seg = np.ones(30) * 5.0
    resampled, _ = interp_segments([seg], n_interp_points=100)
    assert np.allclose(resampled[0], 5.0, atol=1e-6)


def test_interp_multiple_segments_different_lengths():
    """Segments of varying lengths should all resample to the same target length."""
    lengths = [30, 50, 75, 110]
    segments = [np.random.rand(n) for n in lengths]
    resampled, _ = interp_segments(segments, n_interp_points=100)
    assert len(resampled) == 4
    assert all(len(s) == 100 for s in resampled)


# ── exclude_segments ───────────────────────────────────────────────────────────

def test_exclude_removes_short_segments():
    """Segments shorter than min_len should be removed."""
    segments = [np.ones(10), np.ones(50), np.ones(100)]
    result = exclude_segments(segments, min_len=20, max_len=200)
    assert len(result) == 2
    assert all(len(s) >= 20 for s in result)


def test_exclude_removes_long_segments():
    """Segments longer than max_len should be removed."""
    segments = [np.ones(50), np.ones(100), np.ones(200)]
    result = exclude_segments(segments, min_len=10, max_len=150)
    assert len(result) == 2
    assert all(len(s) <= 150 for s in result)


def test_exclude_keeps_segments_within_range():
    """Segments within range should all be kept."""
    segments = [np.ones(n) for n in [40, 60, 80, 100]]
    result = exclude_segments(segments, min_len=40, max_len=100)
    assert len(result) == 4


def test_exclude_empty_result():
    """If all segments are out of range, result should be empty."""
    segments = [np.ones(5), np.ones(10)]
    result = exclude_segments(segments, min_len=50, max_len=200)
    assert result == []


def test_exclude_boundary_values():
    """Segments exactly at min_len and max_len should be kept."""
    segments = [np.ones(50), np.ones(100)]
    result = exclude_segments(segments, min_len=50, max_len=100)
    assert len(result) == 2


# ── normalize_by_mass_in_order ─────────────────────────────────────────────────

def _make_seg_dict(n_subjects=3, n_segs=5, seg_len=100):
    """Helper to build a minimal seg_dict for testing."""
    keys_to_norm = ['grf_y', 'achilles']
    seg_dict = {}
    for i in range(n_subjects):
        subj = f'S{i+1}'
        seg_dict[subj] = {
            'grf_y':    [np.ones(seg_len) * 100.0 for _ in range(n_segs)],
            'achilles': [np.ones(seg_len) * 200.0 for _ in range(n_segs)],
            'grf_x':    [np.ones(seg_len) * 50.0  for _ in range(n_segs)],
        }
    return seg_dict, keys_to_norm


def test_normalize_divides_by_mass():
    """Normalized values should equal original divided by mass."""
    seg_dict, keys_to_norm = _make_seg_dict(n_subjects=2)
    masses = {'S1': 70.0, 'S2': 80.0}
    result = normalize_by_mass_in_order(seg_dict, masses, keys_to_norm)

    assert np.allclose(result['S1']['grf_y'][0],    100.0 / 70.0, atol=1e-6)
    assert np.allclose(result['S2']['grf_y'][0],    100.0 / 80.0, atol=1e-6)
    assert np.allclose(result['S1']['achilles'][0], 200.0 / 70.0, atol=1e-6)


def test_normalize_leaves_other_keys_unchanged():
    """Keys not in keys_to_normalize should be untouched."""
    seg_dict, keys_to_norm = _make_seg_dict(n_subjects=2)
    masses = {'S1': 70.0, 'S2': 80.0}
    result = normalize_by_mass_in_order(seg_dict, masses, keys_to_norm)

    assert np.allclose(result['S1']['grf_x'][0], 50.0, atol=1e-6)
    assert np.allclose(result['S2']['grf_x'][0], 50.0, atol=1e-6)


def test_normalize_raises_on_mass_mismatch():
    """Should raise ValueError if a subject has no mass entry."""
    seg_dict, keys_to_norm = _make_seg_dict(n_subjects=3)
    masses = {'S1': 70.0, 'S2': 80.0}  # S3 missing
    with pytest.raises(ValueError):
        normalize_by_mass_in_order(seg_dict, masses, keys_to_norm)


def test_normalize_preserves_subject_count():
    """Output should have the same number of subjects as input."""
    seg_dict, keys_to_norm = _make_seg_dict(n_subjects=4)
    masses = {'S1': 60.0, 'S2': 70.0, 'S3': 80.0, 'S4': 90.0}
    result = normalize_by_mass_in_order(seg_dict, masses, keys_to_norm)
    subject_keys = [k for k, v in result.items() if isinstance(v, dict)]
    assert len(subject_keys) == 4


# ── get_all_segments ───────────────────────────────────────────────────────────

def test_get_all_segments_correct_count():
    """Should return all segments for a key across all subjects."""
    seg_dict = {
        'S1': {'grf_y': [np.ones(100), np.ones(100)]},
        'S2': {'grf_y': [np.ones(100), np.ones(100), np.ones(100)]},
    }
    result = get_all_segments(seg_dict, 'grf_y')
    assert result.shape[0] == 5


def test_get_all_segments_skips_time_resampled():
    """The 'time_resampled' key should be ignored."""
    seg_dict = {
        'S1':            {'grf_y': [np.ones(100)]},
        'time_resampled': np.linspace(0, 1, 100),
    }
    result = get_all_segments(seg_dict, 'grf_y')
    assert result.shape[0] == 1


# ── flatten_to_muscle_dict ─────────────────────────────────────────────────────

def test_flatten_correct_shape():
    """Should stack all segments for each muscle across subjects."""
    seg_dict = {
        'S1': {'achilles': [np.ones(100), np.ones(100)]},
        'S2': {'achilles': [np.ones(100)]},
    }
    result = flatten_to_muscle_dict(seg_dict, muscle_keys=['achilles'])
    assert result['achilles'].shape == (3, 100)


def test_flatten_missing_muscle_skipped():
    """Subjects missing a muscle key should be handled without error."""
    seg_dict = {
        'S1': {'achilles': [np.ones(100)]},
        'S2': {'tibant':   [np.ones(100)]},
    }
    result = flatten_to_muscle_dict(seg_dict, muscle_keys=['achilles', 'tibant'])
    assert result['achilles'].shape[0] == 1
    assert result['tibant'].shape[0] == 1


# ── pack_metadata ───────────────────────────────────────────────────────────────

def _dict_to_array_rowcount(split_dict, all_keys):
    """
    Minimal stand-in for the split notebooks' dict_to_array (which packs
    ALL_KEYS into the X/y array) -- lives only in Split_Single_Dataset.ipynb /
    Split_Multiple_Datasets.ipynb, not importable here. Only the row count is
    needed to test the alignment guarantee pack_metadata depends on.
    """
    total = 0
    for subj, data in split_dict.items():
        total += len(data[all_keys[0]])
    return total


def _make_split_dict(n_subjects=2, n_segs=3, extra_keys=('trial_name',)):
    """Build a synthetic split_dict with one numeric signal plus arbitrary
    per-segment metadata keys, so tests don't hardcode 'trial_name' as the
    only possible groupable key."""
    split_dict = {}
    for i in range(n_subjects):
        subj = f'S{i + 1}'
        split_dict[subj] = {'grf_x': [np.ones(10) for _ in range(n_segs)]}
        for key in extra_keys:
            split_dict[subj][key] = [f'{key}_{subj}_{j}' for j in range(n_segs)]
    return split_dict


def test_pack_metadata_subject_id_matches_dict_keys():
    """subject_id should repeat each subject's key once per its segments."""
    split_dict = _make_split_dict(n_subjects=2, n_segs=3)
    result = pack_metadata(split_dict, metadata_keys=['trial_name'])
    assert list(result['subject_id']) == ['S1', 'S1', 'S1', 'S2', 'S2', 'S2']


def test_pack_metadata_values_match_source_order():
    """Packed values for a metadata key should match the source lists in order."""
    split_dict = _make_split_dict(n_subjects=2, n_segs=2, extra_keys=('trial_name',))
    result = pack_metadata(split_dict, metadata_keys=['trial_name'])
    assert list(result['trial_name']) == [
        'trial_name_S1_0', 'trial_name_S1_1',
        'trial_name_S2_0', 'trial_name_S2_1',
    ]


@pytest.mark.parametrize('metadata_keys', [
    ['trial_name'],
    ['trial_name', 'side'],
    ['trial_name', 'side', 'speed'],
])
def test_pack_metadata_arbitrary_key_lists(metadata_keys):
    """
    pack_metadata must work for any list of metadata key names, not just
    today's 'trial_name' -- proves adding a new groupable key later (e.g.
    'side' or a separately-parsed 'speed') requires no changes to this
    function, only adding the key's name to the caller's metadata_keys list.
    """
    split_dict = _make_split_dict(n_subjects=2, n_segs=3, extra_keys=tuple(metadata_keys))
    result = pack_metadata(split_dict, metadata_keys=metadata_keys)

    assert set(result.keys()) == {'subject_id', *metadata_keys}
    for key in metadata_keys:
        assert len(result[key]) == 6  # 2 subjects * 3 segs
    assert len(result['subject_id']) == 6


def test_pack_metadata_row_count_matches_dict_to_array():
    """
    The row count pack_metadata produces must equal what the split notebooks'
    dict_to_array would produce for the same split_dict -- this is the actual
    alignment guarantee the whole subject_id/trial_name design depends on, so
    it's asserted directly rather than just implied by matching loop structure.
    """
    split_dict = _make_split_dict(n_subjects=3, n_segs=4, extra_keys=('trial_name',))
    expected_rows = _dict_to_array_rowcount(split_dict, all_keys=['grf_x'])

    result = pack_metadata(split_dict, metadata_keys=['trial_name'])
    assert len(result['subject_id']) == expected_rows
    assert len(result['trial_name']) == expected_rows


# ── filter_segments: generic list-key passthrough ───────────────────────────────

def _make_segs_with_trial_name():
    """
    2 subjects, each with 4 segments tagged 'baseline'/'baseline'/'retention'/'retention',
    plus 'time_resampled' as a non-dict entry that should pass through untouched.
    """
    segs = {
        'S1': {
            'grf_y':      [np.ones(10) * 1, np.ones(10) * 2, np.ones(10) * 3, np.ones(10) * 4],
            'trial_name': ['baseline', 'baseline', 'retention', 'retention'],
        },
        'S2': {
            'grf_y':      [np.ones(10) * 5, np.ones(10) * 6, np.ones(10) * 7, np.ones(10) * 8],
            'trial_name': ['baseline', 'retention', 'retention', 'retention'],
        },
        'time_resampled': [np.linspace(0, 1, 10)],
    }
    return segs


# ── filter_segs_by_metadata ─────────────────────────────────────────────────────

def test_filter_segs_by_metadata_basic_filtering():
    """Should keep only segments whose trial_name is in the requested values."""
    segs = _make_segs_with_trial_name()
    result = filter_segs_by_metadata(segs, 'trial_name', ['baseline'])
    assert result['S1']['trial_name'] == ['baseline', 'baseline']
    assert result['S2']['trial_name'] == ['baseline']


def test_filter_segs_by_metadata_keeps_signals_aligned():
    """Filtering must apply identically to every list-valued signal, not just the key."""
    segs = _make_segs_with_trial_name()
    result = filter_segs_by_metadata(segs, 'trial_name', ['retention'])
    # S1's retention segments were grf_y values 3 and 4
    assert np.allclose(result['S1']['grf_y'][0], 3.0)
    assert np.allclose(result['S1']['grf_y'][1], 4.0)
    assert len(result['S1']['grf_y']) == len(result['S1']['trial_name']) == 2


def test_filter_segs_by_metadata_subject_with_zero_matches_kept_empty():
    """A subject with no matching segments should be kept with empty lists, not dropped."""
    segs = _make_segs_with_trial_name()
    result = filter_segs_by_metadata(segs, 'trial_name', ['nonexistent_stratum'])
    assert 'S1' in result and 'S2' in result
    assert result['S1']['grf_y'] == []
    assert result['S1']['trial_name'] == []


def test_filter_segs_by_metadata_missing_key_treated_as_no_matches():
    """A subject lacking the metadata key entirely should come back empty, not error."""
    segs = _make_segs_with_trial_name()
    segs['S3'] = {'grf_y': [np.ones(10)]}   # no 'trial_name' key
    result = filter_segs_by_metadata(segs, 'trial_name', ['baseline'])
    assert result['S3']['grf_y'] == []


def test_filter_segs_by_metadata_preserves_non_dict_entries():
    """Non-subject entries like 'time_resampled' should pass through unchanged."""
    segs = _make_segs_with_trial_name()
    result = filter_segs_by_metadata(segs, 'trial_name', ['baseline'])
    assert result['time_resampled'] is segs['time_resampled']


def test_filter_segs_by_metadata_does_not_mutate_input():
    """The input dict should be left untouched -- a new dict is returned."""
    segs = _make_segs_with_trial_name()
    original_len = len(segs['S1']['grf_y'])
    filter_segs_by_metadata(segs, 'trial_name', ['baseline'])
    assert len(segs['S1']['grf_y']) == original_len


def test_filter_segments_passes_through_arbitrary_metadata_key():
    """
    filter_segments must filter ANY list-valued key of matching length in
    lockstep with the muscle-based keep_mask -- not just known signal names.
    This is the invariant every future groupable metadata key (trial_name
    today, anything added later) relies on to survive filtering un-desynced.
    Uses a key name ('grouping_key') that isn't a real signal, to prove
    nothing here is special-cased to 'trial_name' specifically.
    """
    n_good = 20
    good_segs  = [np.ones(50) * 1.0 for _ in range(n_good)]
    bad_seg    = [np.ones(50) * 100.0]  # far outside the band -> should be dropped
    good_tags  = [f'good_{i}' for i in range(n_good)]
    bad_tag    = ['bad_outlier']

    seg_dict = {
        'S1': {
            'm1':            good_segs + bad_seg,
            'grouping_key':  good_tags + bad_tag,
        }
    }

    filtered, dropped, bands = filter_segments(seg_dict, muscle_keys=['m1'])

    assert len(filtered['S1']['m1']) == n_good
    assert filtered['S1']['grouping_key'] == good_tags
    assert 'bad_outlier' not in filtered['S1']['grouping_key']


# ── filter_segments_by_condition ────────────────────────────────────────────────

def _speed(trial_name):
    return trial_name.split('_')[1]


def _cell(rng, level, n, subj, spd, noise=0.01):
    return ([level + noise * rng.standard_normal(50) for _ in range(n)],
            ['%s_%s_%d' % (subj, spd, i) for i in range(n)])


def test_filter_by_condition_keeps_a_consistently_different_subject():
    """
    The reason this filter exists: a subject whose loads are uniformly higher
    than everyone else's (e.g. an older adult) is real between-subject
    structure. The pooled filter_segments trims it; the per-cell filter judges
    each subject against itself and keeps it.
    """
    rng = np.random.default_rng(0)
    seg_dict = {}
    for s in range(9):
        segs, names = _cell(rng, 1.0, 10, 'S%d' % s, '100')
        seg_dict['S%d' % s] = {'m1': segs, 'trial_name': names}
    segs, names = _cell(rng, 1.5, 10, 'SHIFT', '100')
    seg_dict['SHIFT'] = {'m1': segs, 'trial_name': names}

    pooled, _, _ = filter_segments(seg_dict, muscle_keys=['m1'])
    by_cond, dropped, _ = filter_segments_by_condition(seg_dict, ['m1'], _speed)

    assert len(pooled['SHIFT']['m1']) == 0          # pooled bands trim the whole subject
    assert len(by_cond['SHIFT']['m1']) == 10        # per-cell bands keep it
    assert dropped == []


def test_filter_by_condition_drops_within_cell_outlier_and_keeps_metadata_aligned():
    rng = np.random.default_rng(1)
    segs, names = _cell(rng, 1.0, 20, 'S1', '100')
    seg_dict = {'S1': {'m1': segs + [np.full(50, 3.0)], 'trial_name': names + ['S1_100_bad']},
                'time_resampled': [np.linspace(0, 1, 50)]}

    filtered, dropped, bands = filter_segments_by_condition(seg_dict, ['m1'], _speed)

    assert len(filtered['S1']['m1']) == 20
    assert filtered['S1']['trial_name'] == names
    assert dropped == [('S1', 20, ['m1'])]
    assert filtered['time_resampled'] is seg_dict['time_resampled']
    assert set(bands[('S1', '100')]['m1']) == {'median', 'sigma', 'lo', 'hi'}


def test_filter_by_condition_judges_each_condition_separately():
    """Faster walking is uniformly higher-load; each speed is its own reference."""
    rng = np.random.default_rng(2)
    slow, slow_n = _cell(rng, 1.0, 10, 'S1', '80')
    fast, fast_n = _cell(rng, 2.0, 10, 'S1', '120')
    seg_dict = {'S1': {'m1': slow + fast, 'trial_name': slow_n + fast_n}}

    filtered, dropped, _ = filter_segments_by_condition(seg_dict, ['m1'], _speed)

    assert dropped == []
    assert len(filtered['S1']['m1']) == 20


def test_filter_by_condition_keeps_cells_below_min_size_whole():
    rng = np.random.default_rng(3)
    segs, names = _cell(rng, 1.0, 3, 'S1', '120')
    seg_dict = {'S1': {'m1': segs + [np.full(50, 3.0)], 'trial_name': names + ['S1_120_bad']}}

    filtered, dropped, bands = filter_segments_by_condition(seg_dict, ['m1'], _speed,
                                                            min_cell_size=5)

    assert len(filtered['S1']['m1']) == 4
    assert dropped == [] and ('S1', '120') not in bands


# ── filter_segments_by_rules / stance_reserve_fractions ─────────────────────────

def _m_shape(pk1=1.1, pk2=1.1, n=100):
    """Double-humped vertical GRF (x BW-ish) with peaks at 25% and 75% stance."""
    t = np.linspace(0, 1, n)
    return pk1 * np.exp(-((t - 0.25) / 0.1) ** 2) + pk2 * np.exp(-((t - 0.75) / 0.1) ** 2)


def _rules_segs(n=10):
    grf = [_m_shape() for _ in range(n)]
    knee = [np.full(100, 4.0) for _ in range(n)]
    return {'S1': {'grf_y': grf,
                   'knee_fx': [np.zeros(100) for _ in range(n)],
                   'knee_fy': knee,
                   'knee_fz': [np.zeros(100) for _ in range(n)],
                   'trial_name': ['S1_100_%d' % i for i in range(n)]},
            'time_resampled': [np.linspace(0, 1, 100)]}


def test_rules_drops_partial_contact_and_keeps_normal_cycles():
    segs = _rules_segs()
    segs['S1']['grf_y'][3] = _m_shape(pk1=0.5)              # heel off the plate
    segs['S1']['grf_y'][7] = 0.6 * _m_shape()               # whole foot partly off
    filtered, dropped, metrics = filter_segments_by_rules(segs, _speed)
    reasons = {i: r for _, i, r in dropped}
    assert set(reasons) == {3, 7}
    assert 'contact_pk1' in reasons[3]
    assert 'contact_mean' in reasons[7]
    assert len(filtered['S1']['grf_y']) == 8
    assert filtered['S1']['trial_name'] == ['S1_100_%d' % i for i in range(10) if i not in (3, 7)]
    assert filtered['time_resampled'] is segs['time_resampled']
    assert np.isclose(metrics['S1']['contact_pk1_rel'][3], 0.5 / 1.1, rtol=0.05)


def test_rules_contact_judged_per_condition():
    """A uniformly higher-load condition (fast walking) is not a partial contact."""
    segs = _rules_segs()
    for i in range(5):
        segs['S1']['grf_y'][i] = 0.7 * _m_shape()
        segs['S1']['trial_name'][i] = 'S1_80_%d' % i
    _, dropped, _ = filter_segments_by_rules(segs, _speed)
    assert dropped == []


def test_rules_drops_stance_that_does_not_end_on_the_plate():
    """Toe-off off the plate: the window ends with the foot still loaded."""
    segs = _rules_segs()
    loaded_end = _m_shape()
    loaded_end[-10:] = np.linspace(loaded_end[-10], 0.9, 10)
    segs['S1']['grf_y'][2] = loaded_end
    _, dropped, metrics = filter_segments_by_rules(segs, _speed, gravity=1.0)
    assert ('S1', 2, ['contact_end']) in dropped
    assert np.isclose(metrics['S1']['contact_end_bw'][2], 0.9)
    _, dropped, _ = filter_segments_by_rules(segs, _speed, gravity=1.0, edge_max_bw=None)
    assert dropped == []


def test_rules_force_cap_and_disabling_a_rule():
    segs = _rules_segs()
    segs['S1']['knee_fy'][5] = np.full(100, 12.0)          # 3x the cohort median
    _, dropped, _ = filter_segments_by_rules(segs, _speed)
    assert dropped == [('S1', 5, ['cap_knee_jrf'])]
    _, dropped, _ = filter_segments_by_rules(segs, _speed, force_cap_mult=None)
    assert dropped == []


def test_rules_reserve_threshold_and_alignment_guard():
    segs = _rules_segs()
    frac = np.zeros((10, 2))
    frac[4, 1] = 0.2
    rf = {'S1': {'trial_name': list(segs['S1']['trial_name']),
                 'coords': ('hip_flexion', 'knee_angle'), 'reserve_frac': frac}}
    _, dropped, _ = filter_segments_by_rules(segs, _speed, reserve_fractions=rf)
    assert dropped == [('S1', 4, ['reserve_knee_angle'])]

    rf['S1']['trial_name'] = rf['S1']['trial_name'][::-1]
    with pytest.raises(ValueError, match='not aligned'):
        filter_segments_by_rules(segs, _speed, reserve_fractions=rf)


def _write_table(path, cols):
    names = list(cols)
    with open(path, 'w') as f:
        f.write('header\nversion=1\nendheader\n')
        f.write('\t'.join(names) + '\n')
        for row in zip(*cols.values()):
            f.write('\t'.join('%.6f' % v for v in row) + '\n')


def test_stance_reserve_fractions_reads_stance_leg_in_extraction_order(tmp_path):
    t = np.linspace(0, 2, 201)
    so_dir, id_dir = tmp_path / 'SO', tmp_path / 'ID'
    (so_dir / 'S1_100_1').mkdir(parents=True)
    id_dir.mkdir()
    knee_r_res = np.where((t > 0.2) & (t < 0.8), 0.5, 0.0)    # 0.5 Nm during the right stance
    _write_table(so_dir / 'S1_100_1' / 'results_forces.sto',
                 {'time': t, 'knee_angle_r_reserve': knee_r_res,
                  'knee_angle_l_reserve': np.zeros_like(t)})
    _write_table(id_dir / 'S1_100_1_id_filtered.mot',
                 {'time': t, 'knee_angle_r_moment': np.full_like(t, 50.0),
                  'knee_angle_l_moment': np.full_like(t, 40.0)})
    seg_times = {'S1': {'S1_100_1': {'left': [(1.0, 1.6)], 'right': [(0.2, 0.8)]}}}

    out = stance_reserve_fractions(seg_times, str(so_dir), str(id_dir), coords=('knee_angle',))

    assert out['S1']['trial_name'] == ['S1_100_1', 'S1_100_1']
    assert np.allclose(out['S1']['reserve_frac'][:, 0], [0.0, 0.01])   # left first, as in the dict


def test_rules_kinematic_checks_thresholds_and_alignment_guard():
    segs = _rules_segs()
    cop = np.full(10, -0.05)
    cop[2] = 0.4                                            # COP 40 cm past the toe marker
    ik = np.full(10, 0.02)
    ik[6] = 0.6                                             # marker glitch
    ik[8] = np.nan                                          # trial not in the IK log
    kc = {'S1': {'trial_name': list(segs['S1']['trial_name']),
                 'cop_outside_foot': cop, 'ik_marker_err': ik}}
    _, dropped, metrics = filter_segments_by_rules(segs, _speed, kinematic_checks=kc)
    assert dropped == [('S1', 2, ['cop_outside_foot']), ('S1', 6, ['ik_marker'])]
    assert metrics['S1']['ik_marker_err'][6] == 0.6
    _, dropped, _ = filter_segments_by_rules(segs, _speed, kinematic_checks=kc,
                                             cop_outside_max=None, ik_marker_max=None)
    assert dropped == []

    kc['S1']['trial_name'] = kc['S1']['trial_name'][::-1]
    with pytest.raises(ValueError, match='kinematic_checks for S1 are not aligned'):
        filter_segments_by_rules(segs, _speed, kinematic_checks=kc)


def test_rules_ankle_angle_departure_from_the_subjects_own_cycles():
    segs = _rules_segs()
    ang = np.tile(10 * np.sin(np.linspace(0, np.pi, 100)), (10, 1))
    ang[3, 60:80] -= 50                                     # IK puts the ankle 50 deg off
    ang[5, :5] += 60                                        # outside the 10-90% core: ignored
    kc = {'S1': {'trial_name': list(segs['S1']['trial_name']), 'cop_outside_foot': np.zeros(10),
                 'ik_marker_err': np.zeros(10), 'ankle_angle': ang}}
    _, dropped, metrics = filter_segments_by_rules(segs, _speed, kinematic_checks=kc)
    assert dropped == [('S1', 3, ['ik_ankle_angle'])]
    assert np.isclose(metrics['S1']['ankle_angle_dev'][3], 50)
    _, dropped, _ = filter_segments_by_rules(segs, _speed, kinematic_checks=kc,
                                             ankle_angle_max_dev=None)
    assert dropped == []


def test_match_runs_to_trials_per_subject_survives_a_missing_subject():
    trials = ['S1_80_1', 'S1_80_2', 'S2_80_1', 'S2_80_2', 'S3_80_1', 'S3_80_2']
    # S2's runs are missing from the log; matching in global order would shift S3 onto S2
    assert match_runs_to_trials(['S1', 'S1', 'S3', 'S3', 'S3'], trials) == \
        ['S1_80_1', 'S1_80_2', 'S3_80_1', 'S3_80_2', None]


def _ik_run(model, frames):
    lines = [f'               MODEL: {model}', '[info] Running tool .']
    for k, (t, rms, mx, marker) in enumerate(frames):
        lines.append(f'[info] Frame {k} (t = {t}):\t total squared error = 0.001, marker error: '
                     f'RMS = {rms}, max = {mx} ({marker})')
    lines.append(f'[info] InverseKinematicsTool completed {len(frames)} frames in 0.5 second(s).')
    return '\n'.join(lines)


def test_parse_ik_log_frames_matches_runs_to_trials(tmp_path):
    log = tmp_path / 'Combined_ik_log.txt'
    log.write_text('\n'.join([
        'preamble',
        _ik_run('S1_scaled', [(0.0, 0.01, 0.02, 'R.Heel'), (0.01, 0.01, 0.03, 'L.MT5')]),
        _ik_run('S1_scaled', [(0.0, 0.02, 0.5, 'R.MT5')]),
        _ik_run('S3_scaled', [(0.0, 0.01, 0.04, 'L.TH1')]),
    ]))
    out = parse_ik_log_frames(str(log), ['S1_80_1', 'S1_80_2', 'S2_80_1', 'S3_80_1'])
    assert sorted(out) == ['S1_80_1', 'S1_80_2', 'S3_80_1']
    assert out['S1_80_1']['max'].tolist() == [0.02, 0.03]
    assert out['S1_80_1']['max_marker'].tolist() == ['R.Heel', 'L.MT5']
    assert out['S1_80_2']['max'].tolist() == [0.5]


def _write_trc(path, t, markers, blank_line=True):
    names = list(markers)
    with open(path, 'w') as f:
        f.write('PathFileType\t4\t(X/Y/Z)\tx.trc\n')
        f.write('DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\t'
                'OrigDataStartFrame\tOrigNumFrames\n')
        f.write(f'100.0\t100.0\t{len(t)}\t{len(names)}\tm\t100.0\t1\t{len(t)}\n')
        f.write('Frame#\tTime\t' + '\t\t\t'.join(names) + '\n')
        f.write('\t\t' + '\t'.join(f'X{j}\tY{j}\tZ{j}' for j in range(1, len(names) + 1)) + '\n')
        if blank_line:
            f.write('\n')
        for k, tk in enumerate(t):
            xyz = '\t'.join('%.5f\t%.5f\t%.5f' % tuple(markers[n][k]) for n in names)
            f.write(f'{k + 1}\t{tk:.4f}\t{xyz}\n')


@pytest.mark.parametrize('blank_line', [True, False])
def test_clip_stances_to_capture(tmp_path, blank_line):
    """Stances past the marker capture (Silder Y8: markers stop before the plates) go."""
    t = np.round(np.arange(0, 1.0001, 0.01), 4)
    _write_trc(tmp_path / 'S1_80_1_transformed.trc', t, {'R.Heel': np.ones((len(t), 3))},
               blank_line=blank_line)
    seg_times = {'S1': {'S1_80_1': {'left': [(0.1, 0.6), (0.7, 1.008)],   # 0.8 frames over
                                    'right': [(0.4, 1.015)], 'plate': 'P2'}}}
    clipped, removed = clip_stances_to_capture(seg_times, str(tmp_path))
    assert clipped == {'S1': {'S1_80_1': {'left': [(0.1, 0.6), (0.7, 1.008)], 'right': [],
                                          'plate': 'P2'}}}
    assert removed == [('S1_80_1', 'right', 0.4, 1.015, 0.0, 1.0)]
    assert seg_times['S1']['S1_80_1']['right'] == [(0.4, 1.015)]   # input untouched


def test_stance_kinematic_checks(tmp_path):
    import pandas as pd
    tm = np.round(np.arange(0, 2.0001, 0.01), 4)
    def still(x):         # a marker standing at x (walking direction) on the floor
        return np.column_stack([np.full_like(tm, x), np.full_like(tm, 0.03),
                                np.full_like(tm, -0.2)])
    markers = {'R.Heel': still(0.5), 'R.MT5': still(0.7), 'L.Heel': still(1.0), 'L.MT5': still(1.2)}
    markers['L.MT5'][(tm > 1.25) & (tm < 1.45)] = 0.0       # marker gap written as zeros
    _write_trc(tmp_path / 'S1_100_1_transformed.trc', tm, markers)

    tg = np.round(np.arange(0, 2.0001, 0.001), 4)
    r_on, l_on = (tg >= 0.2) & (tg <= 0.8), (tg >= 1.0) & (tg <= 1.6)
    r_cop = np.where(r_on, 0.6, 0.0)
    r_cop[(tg >= 0.6) & (tg <= 0.65)] = 1.1                 # 50 ms: other foot on the plate
    l_cop = np.where(l_on, 1.1, 0.0)
    l_cop[(tg >= 1.295) & (tg <= 1.305)] = 2.0              # one marker frame only: not held
    pd.DataFrame({'time': tg,
                  'ground_force_vy': np.where(r_on, 700.0, 0.0), 'ground_force_px': r_cop,
                  '1_ground_force_vy': np.where(l_on, 700.0, 0.0), '1_ground_force_px': l_cop}
                 ).to_pickle(tmp_path / 'S1_100_1')
    ik = {'S1_100_1': pd.DataFrame({'time': [0.5, 0.6, 1.2, 1.3], 'rms': [0.01] * 4,
                                    'max': [0.5, 0.02, 0.03, 0.9],
                                    'max_marker': ['R.MT5', 'L.TH1', 'L.Heel', 'R.Heel']})}
    seg_times = {'S1': {'S1_100_1': {'left': [(1.0, 1.6)], 'right': [(0.2, 0.8)]}}}

    out = stance_kinematic_checks(seg_times, str(tmp_path), str(tmp_path), ik_frames=ik)

    assert out['S1']['trial_name'] == ['S1_100_1', 'S1_100_1']   # left first, as in the dict
    left, right = out['S1']['cop_outside_foot']
    assert np.isclose(right, 0.4)
    # inside the foot: neither the zero-filled marker gap nor the 10 ms spike counts
    assert np.isclose(left, -0.1)
    # only frames whose worst marker is on the stance side count
    assert np.allclose(out['S1']['ik_marker_err'], [0.03, 0.5])
    no_ik = stance_kinematic_checks(seg_times, str(tmp_path), str(tmp_path))
    assert np.isnan(no_ik['S1']['ik_marker_err']).all()
    assert 'ankle_angle' not in no_ik['S1']

    # stance-leg IK angle over each window, resampled
    _write_table(tmp_path / 'S1_100_1_ik_filtered.mot',
                 {'time': tm, 'ankle_angle_r': 100 * tm, 'ankle_angle_l': -tm})
    out = stance_kinematic_checks(seg_times, str(tmp_path), str(tmp_path), ik_dir=str(tmp_path),
                                  n_points=7)
    assert out['S1']['ankle_angle'].shape == (2, 7)
    assert np.allclose(out['S1']['ankle_angle'][0], -np.linspace(1.0, 1.6, 7))      # left
    assert np.allclose(out['S1']['ankle_angle'][1], 100 * np.linspace(0.2, 0.8, 7))  # right


def test_read_trc_keeps_the_first_frame_without_a_blank_line(tmp_path):
    t = np.array([0.0, 0.01, 0.02])
    xyz = np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0], [0.4, 0.5, 0.6]])
    for blank in (True, False):
        _write_trc(tmp_path / 'a.trc', t, {'R.Heel': xyz}, blank_line=blank)
        tm, mk = _read_trc(str(tmp_path / 'a.trc'))
        assert np.allclose(tm, t)
        assert np.allclose(mk['R.Heel'][0], [0.1, 0.2, 0.3])
        assert np.isnan(mk['R.Heel'][1]).all()            # (0, 0, 0) gap -> NaN


def test_trc_zero_gaps_to_nan_rewrites_only_zero_samples_of_chosen_markers(tmp_path):
    t = np.array([0.0, 0.01, 0.02])
    heel = np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0], [0.4, 0.5, 0.6]])
    toe = np.array([[0.0, 0.0, 0.0], [0.7, 0.8, 0.9], [0.7, 0.8, 0.9]])
    _write_trc(tmp_path / 'a.trc', t, {'R.Heel': heel, 'R.MT5': toe}, blank_line=False)
    n = trc_zero_gaps_to_nan(str(tmp_path / 'a.trc'), str(tmp_path / 'b.trc'), markers=['R.Heel'])
    assert n == 1
    rows = [line.split('\t') for line in (tmp_path / 'b.trc').read_text().splitlines()[5:]]
    assert rows[1][2:5] == ['NaN'] * 3                    # R.Heel gap
    assert [float(v) for v in rows[0][5:8]] == [0, 0, 0]  # R.MT5 not chosen: untouched
    assert not (tmp_path / 'c.trc').exists()
    assert trc_zero_gaps_to_nan(str(tmp_path / 'b.trc'), str(tmp_path / 'c.trc'),
                                markers=['R.Heel']) == 0
    assert not (tmp_path / 'c.trc').exists()              # nothing to fix: no copy


def test_find_offset_clusters_needs_every_marker_of_the_cluster_off():
    import pandas as pd
    n = 50
    err = pd.DataFrame({'time': np.arange(n) / 100,
                        **{f'L.TH{i}': np.full(n, 0.15) for i in range(1, 5)},   # moved block
                        **{f'R.SH{i}': np.full(n, 0.01) for i in range(1, 5)},
                        'R.SH4': np.full(n, 0.12),                                 # one bad marker
                        'R.Heel': np.full(n, 0.3)})                                # not a cluster
    assert find_offset_clusters(err) == {'L.TH': ['L.TH1', 'L.TH2', 'L.TH3', 'L.TH4']}
    assert find_offset_clusters(err, min_offset=0.2) == {}


def test_write_and_read_ik_marker_errors(tmp_path):
    import pandas as pd
    df = pd.DataFrame({'time': [0.0, 0.01], 'R.Heel': [0.01, 0.02], 'L.MT5': [0.03, 0.0]})
    write_opensim_table(str(tmp_path / 'S1_80_1_marker_errors.sto'), df, comment='test')
    (tmp_path / 'S1_80_1_ik_model_marker_locations.sto').write_text('not an error table')
    out = read_ik_marker_errors(str(tmp_path))
    assert list(out) == ['S1_80_1']
    e = out['S1_80_1']
    assert np.allclose(e['R.Heel'], [0.01, 0.02])
    assert np.allclose(e['max'], [0.03, 0.02]) and e['max_marker'].tolist() == ['L.MT5', 'R.Heel']
    assert np.allclose(e['rms'], np.sqrt([(0.01 ** 2 + 0.03 ** 2) / 2, 0.02 ** 2 / 2]))


def test_stance_kinematic_checks_with_per_marker_errors(tmp_path):
    import pandas as pd
    tm = np.round(np.arange(0, 1.0001, 0.01), 4)
    still = {n: np.column_stack([np.full_like(tm, x), np.full_like(tm, 0.03),
                                 np.full_like(tm, -0.2)])
             for n, x in (('R.Heel', 0.5), ('R.MT5', 0.7), ('L.Heel', 0.1), ('L.MT5', 0.3))}
    _write_trc(tmp_path / 'S1_100_1_transformed.trc', tm, still)
    tg = np.round(np.arange(0, 1.0001, 0.001), 4)
    on = (tg >= 0.2) & (tg <= 0.8)
    pd.DataFrame({'time': tg, 'ground_force_vy': np.where(on, 700.0, 0.0),
                  'ground_force_px': np.where(on, 0.6, 0.0),
                  '1_ground_force_vy': np.zeros_like(tg), '1_ground_force_px': np.zeros_like(tg)}
                 ).to_pickle(tmp_path / 'S1_100_1')
    # the left thigh is the worst marker throughout, but the right-stance check reads R.* only
    frames = {'S1_100_1': pd.DataFrame({'time': tm, 'R.MT5': np.where(tm == 0.5, 0.4, 0.01),
                                        'R.Heel': np.full_like(tm, 0.02),
                                        'L.TH1': np.full_like(tm, 0.9)})}
    seg_times = {'S1': {'S1_100_1': {'right': [(0.2, 0.8)]}}}
    out = stance_kinematic_checks(seg_times, str(tmp_path), str(tmp_path), ik_frames=frames)
    assert np.allclose(out['S1']['ik_marker_err'], [0.4])


# ── Uhlrich layout: repeated trial names, .mot GRFs, the dataset's own IK ──────

def test_marker_side():
    from grf_pipeline_utils.data_utils import _marker_side
    assert [_marker_side(m) for m in ('R.Heel', 'L.TH1', 'r_calc', 'L_5meta', 'r.ASIS', 'R_HJC',
                                      'C7', 'rms', 'max', 'Sacrum')] == \
        ['R', 'L', 'R', 'L', 'R', 'R', None, None, None, None]


def test_stance_reserve_fractions_subject_templates(tmp_path):
    t = np.linspace(0, 2, 201)
    for subj, res in (('Subject1', 0.5), ('Subject2', 2.0)):     # same trial name, two subjects
        so = tmp_path / subj / 'StaticOpt' / 'walk'
        so.mkdir(parents=True)
        (tmp_path / subj / 'ID' / 'walk' / 'output').mkdir(parents=True)
        _write_table(so / 'results_forces.sto',
                     {'time': t, 'knee_angle_r_reserve': np.full_like(t, res)})
        _write_table(tmp_path / subj / 'ID' / 'walk' / 'output' / 'results_id.sto',
                     {'time': t, 'knee_angle_r_moment': np.full_like(t, 50.0)})
    seg_times = {s: {'walk': {'right': [(0.2, 0.8)]}} for s in ('Subject1', 'Subject2')}
    out = stance_reserve_fractions(seg_times, str(tmp_path), str(tmp_path), coords=('knee_angle',),
                                   so_filename='{subject}/StaticOpt/{trial}/results_forces.sto',
                                   id_filename='{subject}/ID/{trial}/output/results_id.sto')
    assert np.allclose(out['Subject1']['reserve_frac'][:, 0], [0.01])
    assert np.allclose(out['Subject2']['reserve_frac'][:, 0], [0.04])


def test_stance_kinematic_checks_uhlrich_layout(tmp_path):
    import pandas as pd
    tm = np.round(np.arange(0, 1.0001, 0.02), 4)
    still = {n: np.column_stack([np.full_like(tm, x), np.full_like(tm, 0.03),
                                 np.full_like(tm, -0.2)])
             for n, x in (('r_calc', 0.5), ('r_5meta', 0.7), ('L_calc', 0.1), ('L_5meta', 0.3))}
    (tmp_path / 'Subject1' / 'MarkerData').mkdir(parents=True)
    (tmp_path / 'Subject1' / 'GRF').mkdir(parents=True)
    _write_trc(tmp_path / 'Subject1' / 'MarkerData' / 'walk.trc', tm, still)
    on = (tm >= 0.2) & (tm <= 0.8)
    write_opensim_table(str(tmp_path / 'Subject1' / 'GRF' / 'walk_forces.mot'), pd.DataFrame(
        {'time': tm, 'ground_force_vy': np.where(on, 700.0, 0.0),
         'ground_force_px': np.where(on, 1.0, 0.0),
         '1_ground_force_vy': np.zeros_like(tm), '1_ground_force_px': np.zeros_like(tm)}))
    frames = {'Subject1_walk': pd.DataFrame({'time': tm, 'r_5meta': np.where(tm == 0.5, 0.4, 0.01),
                                             'R_HJC': np.full_like(tm, 0.02),
                                             'L_calc': np.full_like(tm, 0.9)})}
    out = stance_kinematic_checks({'Subject1': {'walk': {'right': [(0.2, 0.8)]}}}, str(tmp_path),
                                  str(tmp_path), ik_frames=frames,
                                  marker_filename='{subject}/MarkerData/{trial}.trc',
                                  grf_filename='{subject}/GRF/{trial}_forces.mot',
                                  ik_key='{subject}_{trial}',
                                  heel_marker={'right': 'r_calc', 'left': 'L_calc'},
                                  toe_marker={'right': 'r_5meta', 'left': 'L_5meta'})
    assert np.allclose(out['Subject1']['cop_outside_foot'], [0.3])     # COP 30 cm past r_5meta
    assert np.allclose(out['Subject1']['ik_marker_err'], [0.4])        # right-side markers only


def test_ik_tracked_markers_and_errors_from_locations(tmp_path):
    import pandas as pd

    from grf_pipeline_utils.data_utils import ik_marker_errors_from_locations, ik_tracked_markers
    (tmp_path / 'setup.xml').write_text(
        '<OpenSimDocument><InverseKinematicsTool><IKTaskSet><objects>'
        '<IKMarkerTask name="r_calc"><apply>true</apply><weight>7</weight></IKMarkerTask>'
        '<IKMarkerTask name="r_toe"><apply>false</apply><weight>7</weight></IKMarkerTask>'
        '<IKMarkerTask name="C7"><apply>true</apply><weight>0</weight></IKMarkerTask>'
        '<IKCoordinateTask name="knee_angle_r"><apply>true</apply><weight>1</weight>'
        '</IKCoordinateTask>'
        '</objects></IKTaskSet></InverseKinematicsTool></OpenSimDocument>')
    assert ik_tracked_markers(str(tmp_path / 'setup.xml')) == ['r_calc']
    tm = np.round(np.arange(0, 0.1001, 0.02), 4)
    xyz = np.column_stack([np.full_like(tm, 0.5), np.full_like(tm, 0.03), np.full_like(tm, -0.2)])
    xyz[2] = 0                                                        # a marker gap
    _write_trc(tmp_path / 'walk.trc', tm, {'r_calc': xyz, 'r_toe': xyz})
    write_opensim_table(str(tmp_path / 'loc.sto'), pd.DataFrame(
        {'time': tm, 'r_calc_tx': np.full_like(tm, 0.53), 'r_calc_ty': np.full_like(tm, 0.07),
         'r_calc_tz': np.full_like(tm, -0.2), 'r_toe_tx': np.full_like(tm, 0.5),
         'r_toe_ty': np.full_like(tm, 0.03), 'r_toe_tz': np.full_like(tm, -0.2)}))
    err = ik_marker_errors_from_locations(str(tmp_path / 'walk.trc'), str(tmp_path / 'loc.sto'),
                                          ['r_calc'])
    assert list(err.columns) == ['time', 'r_calc']
    assert np.allclose(err['r_calc'].drop(index=2), 0.05) and np.isnan(err['r_calc'][2])


def _uhlrich_trial(root, subj='Subject1', trial='walk', ehl_spike=False):
    """50 Hz, 3 s: right stances 0.5-1.2 and 2.0-2.7 s, a light left stance 1.0-1.7 s."""
    import pandas as pd
    t = np.round(np.arange(0, 3.0001, 0.02), 4)

    def stance(a, b, peak):
        u = np.clip((t - a) / (b - a), 0, 1)
        shape = np.sin(np.pi * u) + 0.3 * np.sin(3 * np.pi * u)    # two humps
        return np.where((t > a) & (t < b), peak * shape, 0.0)

    fy_r = stance(0.5, 1.2, 700) + stance(2.0, 2.7, 700)
    fy_l = stance(1.0, 1.7, 350)                                   # below v1-v3's 475 N at 30%
    grf = {'time': t}
    for pre, fy, x0 in (('', fy_r, 0.1), ('1_', fy_l, 0.4)):
        grf.update({pre + 'ground_force_vx': 0.1 * fy, pre + 'ground_force_vy': fy,
                    pre + 'ground_force_vz': np.full_like(t, 3.0),
                    pre + 'ground_force_px': x0 + 0.1 * t,
                    pre + 'ground_force_pz': 0.02 * t})
    d = root / subj
    (d / 'ExpmtlData' / 'GRF').mkdir(parents=True)
    (d / 'StaticOpt' / trial).mkdir(parents=True)
    write_opensim_table(str(d / 'ExpmtlData' / 'GRF' / f'{trial}_forces.mot'), pd.DataFrame(grf))
    mus = {'time': t}
    for s in 'rl':
        for m, v in (('ehl', 10.0), ('gaslat', 1.0), ('gasmed', 2.0), ('soleus', 3.0)):
            mus[f'{m}_{s}'] = np.full_like(t, v)
    if ehl_spike:
        mus['ehl_r'] = np.where(t > 1.9, 150.0, 10.0)               # the second right stance
    write_opensim_table(str(d / 'StaticOpt' / trial / 'results_forces.sto'), pd.DataFrame(mus))
    jrf_file = d / 'StaticOpt' / trial / 'results_JointReaction_JointRxn_ReactionLoads.sto'
    write_opensim_table(str(jrf_file),
                        pd.DataFrame({'time': t, 'knee_r_fz': np.full_like(t, 5.0),
                                      'knee_l_fz': np.full_like(t, 5.0)}))


def test_extract_uhlrich_segments(tmp_path):
    from grf_pipeline_utils.data_utils import extract_uhlrich_segments
    _uhlrich_trial(tmp_path, ehl_spike=True)
    kw = dict(base_muscles=['ehl', 'gaslat', 'gasmed', 'soleus', 'achilles'],
              jrf_cols={'knee_fz': ('knee_r_fz', 'knee_l_fz')}, length_range=(20, 70))
    segs, seg_times, counts = extract_uhlrich_segments(str(tmp_path), [1], ['walk'], **kw)
    d = segs['Subject1']
    assert counts == {'stances': 3, 'kept': 3}
    assert seg_times == {'Subject1': {'walk': {'right': [(0.5, 1.2), (2.0, 2.7)],
                                               'left': [(1.0, 1.7)]}}}
    assert d['trial_name'] == ['walk'] * 3 and len(d['grf_y'][0]) == 36
    assert np.allclose(d['achilles'][0], 6.0)
    assert np.allclose(d['grf_z'][2], -3.0) and np.allclose(d['knee_fz'][2], -5.0)   # left mirrored
    cop, fy = d['cop_x'][0], d['grf_y'][0]
    pk = int(np.argmax(fy[:18]))                                     # first vertical-force peak
    assert np.all(cop[:pk + 1] == 0) and cop[pk + 1] > 0              # relative to the peak, + belt
    assert np.isclose(cop[pk + 1], 0.1 * 0.02 + 1.25 * 0.02)

    _, legacy_times, legacy_counts = extract_uhlrich_segments(str(tmp_path), [1], ['walk'],
                                                              legacy=True, **kw)
    assert legacy_counts == {'stances': 3, 'legacy_misstep': 1, 'legacy_ehl': 1, 'kept': 1}
    assert legacy_times['Subject1']['walk'] == {'right': [(0.5, 1.2)], 'left': []}
