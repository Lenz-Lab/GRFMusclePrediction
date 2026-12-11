import numpy as np
import pandas as pd
import pytest

from grf_pipeline_utils.signal_processing import detect_foot_and_stance, process_grf

FS = 2000
T = np.arange(0, 2.5, 1 / FS)


def plate_contact(t0, t1, peak=700.0, x0=0.0, x1=0.2, z=0.1, fx=0.0):
    """One plate's vertical force (half sine), COP (linear x, constant z) and AP
    force over [t0, t1), zero elsewhere -- like the raw .forces export."""
    on = (T >= t0) & (T < t1)
    phase = np.where(on, (T - t0) / (t1 - t0), 0.0)
    fy = np.where(on, peak * np.sin(np.pi * phase) + 5.0, 0.0)
    return {'FY': fy, 'X': np.where(on, x0 + (x1 - x0) * phase, 0.0),
            'Z': np.where(on, z, 0.0), 'FX': np.where(on, fx, 0.0)}


def make_force_df(plates):
    """force_df as process_grf returns it: time + FX/FY/FZ, X/Y/Z, MX/MY/MZ for plates 1-3."""
    cols = {'time': T}
    for i in range(1, 4):
        p = plates.get(i, {})
        zero = np.zeros_like(T)
        cols[f'FX{i}'] = p.get('FX', zero)
        cols[f'FY{i}'] = p.get('FY', zero)
        cols[f'FZ{i}'] = zero
        cols[f'X{i}'] = p.get('X', zero)
        cols[f'Y{i}'] = zero
        cols[f'Z{i}'] = p.get('Z', zero)
        for m in ('MX', 'MY', 'MZ'):
            cols[f'{m}{i}'] = zero
    return pd.DataFrame(cols)


def make_tracking(r_heel=0.0, l_heel=2.0):
    t = np.arange(0, 2.5, 0.01)
    return pd.DataFrame({'Time': t, 'R.Heel': np.full_like(t, r_heel),
                         'L.Heel': np.full_like(t, l_heel)})


def run(plates, tmp_path, **tracking):
    return detect_foot_and_stance(make_tracking(**tracking), make_force_df(plates), 1, 'S1_100_1',
                                  str(tmp_path))


def window(t0, t1):
    """Stance window as detect_foot_and_stance reports it (first and first-unloaded sample)."""
    return pytest.approx((t0, t1), abs=1.5 / FS)


# ── single plate ──────────────────────────────────────────────────────────────

def test_single_plate_stance_keeps_force_and_window(tmp_path):
    p = plate_contact(0.5, 1.2)
    df, segs = run({1: p}, tmp_path)
    assert segs['S1_100_1']['right'] == [window(0.5, 1.2)]
    assert segs['S1_100_1']['left'] == []
    assert np.array_equal(df['ground_force_vy'].values, p['FY'])


def test_cop_is_not_pulled_toward_origin_at_contact_edges(tmp_path):
    """Regression: v1-v3 filtered COP over the whole trial, so at heel strike it
    sat ~halfway between the lab origin and the foot."""
    p = plate_contact(0.5, 1.2, x0=-0.5, x1=-0.3)
    df, _ = run({1: p}, tmp_path, r_heel=-0.4)
    loaded = p['FY'] > 1
    first, last = np.argmax(loaded), len(loaded) - 1 - np.argmax(loaded[::-1])
    assert df['ground_force_px'].iloc[first] == pytest.approx(-0.5, abs=0.005)
    assert df['ground_force_px'].iloc[last] == pytest.approx(-0.3, abs=0.005)


def test_short_lone_contact_is_dropped(tmp_path):
    p = plate_contact(0.5, 0.9)   # 0.4 s < min_duration
    df, segs = run({1: p}, tmp_path)
    assert segs['S1_100_1'] == {'left': [], 'right': []}
    assert not df['ground_force_vy'].any()


# ── one foot across two plates ────────────────────────────────────────────────

def test_straddle_with_short_heel_contact_is_merged(tmp_path):
    """Regression: heel on plate 1 for < 0.5 s, forefoot on plate 2. v1-v3
    dropped the plate-1 contact, so the stance started late and lost its force."""
    heel = plate_contact(0.50, 0.95, x0=-0.10, x1=0.00)
    fore = plate_contact(0.62, 1.15, x0=0.05, x1=0.15)
    df, segs = run({1: heel, 2: fore}, tmp_path)
    assert segs['S1_100_1']['right'] == [window(0.50, 1.15)]
    assert np.allclose(df['ground_force_vy'].values, heel['FY'] + fore['FY'])


def test_straddle_with_two_long_contacts_is_one_stance_with_weighted_cop(tmp_path):
    """Regression: both plate contacts >= 0.5 s became two overlapping windows
    for the same foot and the two plate COPs were summed (1.1 m here)."""
    heel = plate_contact(0.50, 1.10, x0=0.50, x1=0.55)
    fore = plate_contact(0.70, 1.30, x0=0.60, x1=0.65)
    df, segs = run({2: heel, 3: fore}, tmp_path, r_heel=0.5)
    assert segs['S1_100_1']['right'] == [window(0.50, 1.30)]
    both = (heel['FY'] > 1) & (fore['FY'] > 1)
    fy = heel['FY'] + fore['FY']
    expected = (heel['FY'] * heel['X'] + fore['FY'] * fore['X']) / np.where(fy > 0, fy, 1)
    got = df['ground_force_px'].values
    assert np.allclose(got[both], expected[both], atol=0.005)
    assert got[both].max() < 0.66


def test_combined_torque_preserves_moment_about_origin(tmp_path):
    """Sum over plates of (r_i x F_i + T_i) equals r_combined x F_total + T_combined.
    Constant plate COPs, so per-contact filtering leaves them exact."""
    heel = plate_contact(0.50, 1.10, x0=0.50, x1=0.50, z=0.10, fx=-80.0)
    fore = plate_contact(0.70, 1.30, x0=0.62, x1=0.62, z=0.14, fx=60.0)
    df, _ = run({2: heel, 3: fore}, tmp_path, r_heel=0.5)
    both = np.where((heel['FY'] > 1) & (fore['FY'] > 1))[0]

    def vec(d, k, keys):
        return np.column_stack([d[c][k] for c in keys])

    zero = np.zeros(len(both))
    m_plates = sum(np.cross(np.column_stack([p['X'][both], zero, p['Z'][both]]),
                            np.column_stack([p['FX'][both], p['FY'][both], zero]))
                   for p in (heel, fore))
    r = vec(df, both, ['ground_force_px', 'ground_force_py', 'ground_force_pz'])
    f = vec(df, both, ['ground_force_vx', 'ground_force_vy', 'ground_force_vz'])
    t = vec(df, both, ['ground_torque_x', 'ground_torque_y', 'ground_torque_z'])
    assert np.allclose(np.cross(r, f) + t, m_plates, atol=1e-6 * np.abs(m_plates).max())


def test_threshold_chatter_on_another_plate_is_not_merged(tmp_path):
    p = plate_contact(0.5, 1.2)
    chatter = {'FY': np.where((T >= 0.80) & (T < 0.805), 30.0, 0.0),   # 5 ms < min_contact
               'X': np.where((T >= 0.80) & (T < 0.805), 0.1, 0.0)}
    df, segs = run({1: p, 2: chatter}, tmp_path)
    assert segs['S1_100_1']['right'] == [window(0.5, 1.2)]
    assert np.array_equal(df['ground_force_vy'].values, p['FY'])


def test_overlapping_contacts_of_different_feet_stay_separate(tmp_path):
    right = plate_contact(0.50, 1.20, x0=0.0, x1=0.2)
    left = plate_contact(1.05, 1.75, x0=0.7, x1=0.9)
    df, segs = run({1: right, 2: left}, tmp_path, r_heel=0.05, l_heel=0.75)
    assert segs['S1_100_1']['right'] == [window(0.50, 1.20)]
    assert segs['S1_100_1']['left'] == [window(1.05, 1.75)]
    assert np.array_equal(df['1_ground_force_vy'].values, left['FY'])


# ── process_grf ───────────────────────────────────────────────────────────────

def test_process_grf_leaves_cop_unfiltered(tmp_path):
    """COP is filtered per contact in detect_foot_and_stance, not over the trial."""
    n = 2000
    raw = pd.DataFrame({'#Sample': np.arange(1, n + 1)})
    for i in range(1, 4):
        for c in ('FX', 'FY', 'FZ', 'X', 'Y', 'Z', 'MZ'):
            raw[f'{c}{i}'] = 0.0
    raw.loc[1000:, 'FZ1'] = 700.0
    raw.loc[1000:, 'X1'] = -500.0          # mm, steps from 0 at contact
    path = tmp_path / 'S1_100_1.forces'
    with open(path, 'w') as f:
        f.write('[Force Data]\nNumberOfForcePlates=3\n'
                'SampleRate=2000.000000\nNumberOfSamples=2000\n')
        raw.to_csv(f, sep='\t', index=False, lineterminator='\n')
    out = process_grf(str(path))
    assert out['FY1'].iloc[1000] == pytest.approx(700.0)     # z-up raw -> y-up OpenSim
    assert out['X1'].iloc[1000] == pytest.approx(-0.5)       # no smoothing across the step
    assert out['X1'].iloc[999] == 0.0
