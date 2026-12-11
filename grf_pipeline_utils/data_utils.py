import os
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# define data labels
GRF_LABELS = ['GRF_x', 'GRF_y', 'GRF_z']
MUSCLE_LABELS = ['tibpost', 'tibant', 'edl', 'ehl', 'fdl', 'fhl', 'perbrev', 'perlong', 'achilles']

# define index for data labels
GRF_DICT = {
            0: 'GRF_x', 
            1: 'GRF_y', 
            2: 'GRF_z'
        }
MUSCLE_DICT = {
                0: 'tibpost', 
                1: 'tibant', 
                2: 'edl', 
                3: 'ehl', 
                4: 'fdl', 
                5: 'fhl', 
                6: 'perbrev', 
                7: 'perlong', 
                8: 'achilles'
            }


def ad2float(array_double_col):
    """
    Convert an OpenSim ArrayDouble into a Numpy array of floats

    Args:
        array_double_col (object): OpenSim object with methods '.getSize()' and '.get(i)' for retrieving values

    Returns:
        np.ndarray: 1D Numpy array of floats containing the values from 'array_double_col'
    """
    # extract each value and cast to float
    float_col = [float(array_double_col.get(i)) for i in range(array_double_col.getSize())]

    return np.array(float_col)


def interp_segments(segments: list, n_interp_points: int):
    """
    Resample segments to a fixed number of interpolation points using linear interpolation

    Args:
        segments (list): list of 1D arrays representing signal segments of varying lengths
        n_interp_points (int): number of interpolation points to resample each segment to

    Returns:
        segments_resampled (list): list of resampled segments, each with length 'n_interp_points'
        time_resampled (list): list of resampled time vectors corresponding to each segment
    """
    segments_resampled = []
    time_resampled = []

    num_segments = len(segments)

    for i in range(num_segments):
        # original segment norimalized to [0, 1] in time
        original_time = np.linspace(0, 1, len(segments[i]))
        resampled_time = np.linspace(0, 1, n_interp_points)

        # linear interpolation of the segment
        interp_func = interp1d(original_time, segments[i], kind='linear')
        interp_seg = interp_func(resampled_time)

        segments_resampled.append(interp_seg)
        time_resampled.append(resampled_time)

    return segments_resampled, time_resampled


def exclude_segments(segments: list, min_len: int, max_len: int):
    """
    Filter out segments whose length falls outside a specified range

    Args:
        segments (list): list of 1D arrays representing signal segments
        min_len (int): minimum allowable length for a segment
        max_len (int): maximum allowable length for a segment

    Returns:
        list: filtered list of segments within the length range
    """
    return [seg for seg in segments if len(seg) >= min_len and len(seg) <= max_len]


def load_data(data_dir: str):
    """
    Load ground reaction force and estimated muscle force data from .npy files and concatenate

    Args:
        data_dir (str): path to the directory containing 'grf.npy' and 'muscle.npy'

    Returns:
        np.ndarray: Combined data array with shape (samples, timesteps, channels), where channels = GRF (3) + muscle forces (n)
    """
    # load the data with memory mapping for efficiency
    grf_data = np.load(data_dir + 'grf.npy', mmap_mode='r')
    muscle_data = np.load(data_dir + 'muscle.npy', mmap_mode='r')

    # concatenate along the last axis (channel dimension)
    data = np.concatenate((grf_data, muscle_data), axis=2)

    return data


def split_data(data: np.ndarray):
    """
    Split data into training, validation, and test sets (80/10/10 split)

    Args:
        data (np.ndarray): full dataset of shape (samples, timesteps, channels)

    Returns:
        tuples: X_train, y_train, X_val, y_val, X_test, y_test arrays, where X contains GRF channels (first 3), y contains muscle force channels (9)
    """
    # ensure reproducibility
    np.random.seed(42)
    np.random.shuffle(data)

    num_samples = data.shape[0]
    train_size = int(0.8 * num_samples)
    val_size = int(0.1 * num_samples)

    print(f"Number of samples: {num_samples}")
    # print(f"Train size: {train_size}")
    # print(f"Validation size: {val_size}")
    print("--------------------")

    # split dataset
    train_data = data[:train_size]
    val_data = data[train_size:train_size+val_size]
    test_data = data[train_size+val_size:]

    print(f"Train data shape: {train_data.shape}")
    print(f"Validation data shape: {val_data.shape}")
    print(f"Test data shape: {test_data.shape}")
    print("--------------------")

    # separate inputs (GRF: first 3 channels) and outputs (muscles: remaining 9)
    X_train, y_train = train_data[:, :, :3], train_data[:, :, 3:]
    X_val, y_val = val_data[:, :, :3], val_data[:, :, 3:]
    X_test, y_test = test_data[:, :, :3], test_data[:, :, 3:]

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"y_val shape: {y_val.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test


def plot_achilles_force(y_train: np.ndarray, muscle_index: int = 8):
    """
    Plot Achilles tendon force across stance for training samples

    Args:
        y_train (np.ndarray): training output data of shape (samples, timesteps, muscles)
        muscle_index (int): Achilles tendon is asumed to be at index 8 (last in order)

    Returns:
        fig, ax (matplotlib Figure and Axes): figure and axes objects for further customization
    """
    num_samples, num_timesteps, _ = y_train.shape
    perc_stance = np.linspace(0, 100, num_timesteps)  # percent stance (0–100%)

    fig, ax = plt.subplots(figsize=(8, 6))

    # plot all samples with transparency
    for i in range(num_samples):
        ax.plot(perc_stance, y_train[i, :, muscle_index], linewidth=2, color="#A2C7E7", alpha=0.4)

    # overlay the mean curve in bold
    mean_curve = y_train[:, :, muscle_index].mean(axis=0)
    ax.plot(perc_stance, mean_curve, linewidth=3, color='#1A5EB6', label="mean")

    ax.set_ylabel("Muscle Force (N)", fontsize=14)
    ax.set_xlabel("Percent Normalized Stance (%)", fontsize=14)
    ax.set_title("Achilles Tendon Force Across Training Samples", fontsize=16)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3)

    return fig, ax

# --- Util methods written by BK for use in data batch processing ---

def data_to_segs(muscles, seg_times, problem_trials, grf_pickle_dir, muscle_force_dir,
                 problematic_seg_keys, add_achilles=True,
                 jrf_dir=None, jrf_filename='results_JointReaction_ReactionLoads.sto',
                 jrf_col_map=None, require_coverage=True, relative_cop_z=False):
    """
    relative_cop_z: cop_z relative to its value at the first vertical-force peak
    (the pickles' '*ground_force_new_pz', as cop_x), instead of the lab-frame z
    position -- where on the walkway the foot landed (v1-v3). v4+.

    require_coverage: raise if a stance window extends past its trial's muscle
    (or JRF) data by more than 1.5 samples -- its segments would otherwise be
    shorter than the GRF segment and get stretched over the stance when
    resampled (the v1-v3 IK and SO stopped at 2.9 s). False keeps the old
    behaviour (truncated segments).

    jrf_col_map: dict mapping output key -> {'r': sto_col_right, 'l': sto_col_left}
    Example:
        jrf_col_map = {
            'subtalar_calc_fx': {'r': 'subtalar_r_on_calcn_r_in_calcn_r_fx',
                                 'l': 'subtalar_l_on_calcn_l_in_calcn_l_fx'},
            ...
        }
    When jrf_dir and jrf_col_map are both provided, JRF segments are loaded from
    {jrf_dir}/{trial_name}/{jrf_filename} and appended to each subject dict alongside
    the muscle and GRF data.
    """
    compiled_segs = {}
    fetch_jrf = (jrf_dir is not None) and (jrf_col_map is not None)

    import opensim as osim  # only needed for OpenSim data loading

    base_muscles = sorted({m[:-2] for m in muscles if m.endswith(("_r", "_l"))})

    # helper to read multiple columns from Storage dynamically
    def load_muscle_columns(storage, base_muscles, side_suffix):
        """
        Returns: (muscle_time, muscle_data) where muscle_data maps base name -> np array
        """
        muscle_time_col = osim.ArrayDouble()
        storage.getTimeColumn(muscle_time_col)
        muscle_time = ad2float(muscle_time_col)

        muscle_data = {}
        for m in base_muscles:
            col = osim.ArrayDouble()
            storage.getDataColumn(f"{m}_{side_suffix}", col)
            muscle_data[m] = ad2float(col)

        return muscle_time, muscle_data

    def load_jrf_columns(storage, jrf_col_map, side):
        """
        Returns: (jrf_time, jrf_data) where jrf_data maps output key -> np array
        for the given side ('r' or 'l').
        """
        jrf_time_col = osim.ArrayDouble()
        storage.getTimeColumn(jrf_time_col)
        jrf_time = ad2float(jrf_time_col)

        jrf_data = {}
        for out_key, col_names in jrf_col_map.items():
            col = osim.ArrayDouble()
            storage.getDataColumn(col_names[side], col)
            jrf_data[out_key] = ad2float(col)

        return jrf_time, jrf_data

    pz_col = 'ground_force_new_pz' if relative_cop_z else 'ground_force_pz'
    problematic_segs = []
    uncovered = []
    # loop thru all subjects and create their dictionary slots for each muscle specified
    for subject, trials in seg_times.items():
        compiled_segs[subject] = {
            'grf_x': [], 'grf_y': [], 'grf_z': [],
            'cop_x': [], 'cop_z': [],
            'trial_name': [],
            **{m: [] for m in base_muscles}
        }
        if add_achilles:
            compiled_segs[subject]['achilles'] = []
        if fetch_jrf:
            for out_key in jrf_col_map:
                compiled_segs[subject][out_key] = []

        # loop thru each trial, extracting gait segments according to masks
        for trial_name, seg_dict in trials.items():
            # load grf
            grf_path = os.path.join(grf_pickle_dir, trial_name)
            grf_df = pd.read_pickle(grf_path)
            time = grf_df['time'].values
            # load muscle data
            muscle_path = os.path.join(muscle_force_dir, trial_name, 'results_forces.sto')
            muscle_storage = osim.Storage(muscle_path)
            muscle_time, muscle_r = load_muscle_columns(
                                                        storage=muscle_storage, 
                                                        base_muscles=base_muscles, 
                                                        side_suffix='r'
                                                    )
            _, muscle_l = load_muscle_columns(
                                              storage=muscle_storage, 
                                              base_muscles=base_muscles, 
                                              side_suffix='l'
                                            )
            # load JRF data if requested
            if fetch_jrf:
                jrf_path = os.path.join(jrf_dir, trial_name, jrf_filename)
                jrf_storage = osim.Storage(jrf_path)
                jrf_time, jrf_r = load_jrf_columns(jrf_storage, jrf_col_map, 'r')
                _, jrf_l = load_jrf_columns(jrf_storage, jrf_col_map, 'l')

            # segment loop
            for side, seg_list in seg_dict.items():
                side = side.lower()
                if side not in ("right", "left"):
                    continue
                for (s, e) in seg_list:
                    # skip segments flagged for bad activation values
                    key = (trial_name, side, round(s, 4), round(e, 4))
                    if key in problematic_seg_keys:
                        continue
                    grf_mask = (time >= s) & (time <= e)
                    m_mask   = (muscle_time >= s) & (muscle_time <= e)

                    if (not grf_mask.any()) or (not m_mask.any()):
                        continue
                    # muscle/JRF data that stop inside the window would be
                    # resampled onto the whole stance, out of step with the GRF
                    tol = 1.5 * np.median(np.diff(muscle_time))
                    spans = [(muscle_time[m_mask][0], muscle_time[m_mask][-1])]
                    if fetch_jrf:
                        jt = jrf_time[(jrf_time >= s) & (jrf_time <= e)]
                        spans.append((jt[0], jt[-1]) if len(jt) else (np.inf, -np.inf))
                    if any(a - s > tol or e - b > tol for a, b in spans):
                        uncovered.append((trial_name, side, s, e, min(a for a, _ in spans),
                                          min(b for _, b in spans)))

                    # pick GRF columns based on side (matching your current naming)
                    if side == "right":
                        force_seg_x = grf_df.loc[grf_mask, "ground_force_vx"].to_numpy()
                        force_seg_y = grf_df.loc[grf_mask, "ground_force_vy"].to_numpy()
                        force_seg_z = grf_df.loc[grf_mask, "ground_force_vz"].to_numpy()
                        pressure_seg_x = grf_df.loc[grf_mask, "ground_force_new_px"].to_numpy()
                        pressure_seg_z = grf_df.loc[grf_mask, pz_col].to_numpy()
                        mdata = muscle_r
                    else:
                        force_seg_x = grf_df.loc[grf_mask, "1_ground_force_vx"].to_numpy()
                        force_seg_y = grf_df.loc[grf_mask, "1_ground_force_vy"].to_numpy()
                        force_seg_z = (-1.0 * grf_df.loc[grf_mask, "1_ground_force_vz"]).to_numpy()
                        pressure_seg_x = grf_df.loc[grf_mask, "1_ground_force_new_px"].to_numpy()
                        pressure_seg_z = (-1.0 * grf_df.loc[grf_mask, "1_" + pz_col]).to_numpy()
                        mdata = muscle_l

                    compiled_segs[subject]["grf_x"].append(force_seg_x)
                    compiled_segs[subject]["grf_y"].append(force_seg_y)
                    compiled_segs[subject]["grf_z"].append(force_seg_z)
                    compiled_segs[subject]["cop_x"].append(pressure_seg_x)
                    compiled_segs[subject]["cop_z"].append(pressure_seg_z)
                    compiled_segs[subject]["trial_name"].append(trial_name)

                    # muscles in a loop (the whole point)
                    seg_muscles = {}
                    for m in base_muscles:
                        seg_m = mdata[m][m_mask]
                        compiled_segs[subject][m].append(seg_m)
                        seg_muscles[m] = seg_m  # keep for achilles calc

                    # optional achilles
                    if add_achilles:
                        seg_achilles = (mdata['gaslat'][m_mask] + mdata['gasmed'][m_mask] + mdata['soleus'][m_mask])
                        compiled_segs[subject]['achilles'].append(seg_achilles)

                    # optional JRF
                    if fetch_jrf:
                        jrf_side = jrf_r if side == 'right' else jrf_l
                        jrf_mask = (jrf_time >= s) & (jrf_time <= e)
                        for out_key in jrf_col_map:
                            if side == 'left' and (out_key == 'hip_fz' or out_key == 'knee_fz' or out_key == 'ankle_fz'):
                                jrf_side[out_key][jrf_mask] = -1 * jrf_side[out_key][jrf_mask] 
                            compiled_segs[subject][out_key].append(jrf_side[out_key][jrf_mask])

    if uncovered and require_coverage:
        raise ValueError(
            '%d stance windows extend past their muscle/JRF data (trial, side, start, end, '
            'data start, data end) -- did IK/SO stop early?\n%s' % (
                len(uncovered), '\n'.join('  %s %s %.3f-%.3f, data %.3f-%.3f' % u
                                          for u in uncovered[:20])))
    return compiled_segs, problematic_segs

def extract_uhlrich_segments(data_dir, subject_ids, trial_names, base_muscles, jrf_cols,
                             grf_dir='ExpmtlData/GRF', so_dir='StaticOpt', legacy=False,
                             length_range=(20, 70), belt_speed=1.25):
    """
    Uhlrich et al. (2022) treadmill stances as per-subject segment lists -- the
    structure Uhlrich_Batch_Processing builds: grf_x/y/z, cop_x/z, trial_name,
    base_muscles (achilles = gaslat + gasmed + soleus) and the jrf_cols keys
    ({key: (right column, left column)}) -- plus each kept stance's window
    {subject: {trial: {'right': [(t0, t1)], 'left': [...]}}} in the same order,
    for stance_reserve_fractions / stance_kinematic_checks /
    filter_segments_by_rules.

    A stance runs from the sample before the foot's vertical force turns
    positive to the sample after it returns to zero; left-foot z quantities are
    mirrored. COP x is relative to its value at the first vertical-force peak
    plus belt_speed x time (the belt carries the foot backward), COP z relative
    to that peak, both zero outside the peaks.

    legacy=True reproduces v1-v3: stances dropped below absolute vertical
    forces of 100 / 475 / 300 N at 10 / 30 / 80% of stance or with ehl above
    100 N, and the COP kept between the first two peaks only (zero with fewer).
    legacy=False (v4+) leaves screening to filter_segments_by_rules and takes
    the COP from the first to the last peak, as Silder's detect_foot_and_stance.
    Both drop stances outside length_range samples.

    Returns (segs, seg_times, counts).
    """
    from scipy.signal import find_peaks

    muscles = [m for m in base_muscles if m != 'achilles']
    segs, seg_times = {}, {}
    counts = Counter()
    for sid in subject_ids:
        subj = f'Subject{sid}'
        segs[subj] = {'grf_x': [], 'grf_y': [], 'grf_z': [], 'cop_x': [], 'cop_z': [],
                      'trial_name': [], **{m: [] for m in base_muscles},
                      **{k: [] for k in jrf_cols}}
        seg_times[subj] = {}
        for trial in trial_names:
            paths = [os.path.join(data_dir, subj, grf_dir, f'{trial}_forces.mot'),
                     os.path.join(data_dir, subj, so_dir, trial, 'results_forces.sto'),
                     os.path.join(data_dir, subj, so_dir, trial,
                                  'results_JointReaction_JointRxn_ReactionLoads.sto')]
            if not all(os.path.exists(p) for p in paths):
                counts['missing_trials'] += 1
                continue
            grf, mus, jrf = (_read_opensim_table(p) for p in paths)
            t = grf['time'].to_numpy()
            fs = round(1 / np.median(np.diff(t)))   # 50 Hz (49.9999... from the time column)
            seg_times[subj][trial] = {'right': [], 'left': []}
            for side, pre, sfx, z_sign in (('right', '', 'r', 1.0), ('left', '1_', 'l', -1.0)):
                fy = grf[pre + 'ground_force_vy'].to_numpy()
                fx = grf[pre + 'ground_force_vx'].to_numpy()
                fz = grf[pre + 'ground_force_vz'].to_numpy()
                px = grf[pre + 'ground_force_px'].to_numpy()
                pz = grf[pre + 'ground_force_pz'].to_numpy()
                crossings = np.where(np.diff(fy > 0) == 1)[0] + 1
                if fy[0] > 0:
                    crossings = crossings[1:]
                for j in range(len(crossings) // 2):
                    s, e = crossings[2 * j] - 1, crossings[2 * j + 1] + 1
                    counts['stances'] += 1
                    y_seg = fy[s:e]
                    n = len(y_seg)
                    if legacy and (y_seg[int(n * 0.10)] < 100 or y_seg[int(n * 0.80)] < 300
                                   or y_seg[int(n * 0.30)] < 475):
                        counts['legacy_misstep'] += 1
                        continue
                    peaks, _ = find_peaks(y_seg, height=0.5 * np.max(y_seg), distance=int(0.2 * fs))
                    cop_x, cop_z = np.zeros(n), np.zeros(n)
                    if legacy:
                        window = (peaks[0], peaks[1]) if peaks.size >= 2 else None
                    elif peaks.size >= 2:
                        window = (peaks[0], peaks[-1])
                    else:
                        window = (peaks[0] if peaks.size else int(np.argmax(y_seg)), n)
                    if window is not None:
                        a, b = window
                        # v1-v3 indexed the trial's time with stance-relative
                        # indices -- the same at a uniform sample rate
                        dt = t[a:b] - t[a] if legacy else t[s + a:s + b] - t[s + a]
                        cop_x[a:b] = px[s:e][a:b] - px[s:e][a] + dt * belt_speed
                        cop_z[a:b] = z_sign * (pz[s:e][a:b] - pz[s:e][a])
                    if legacy and mus[f'ehl_{sfx}'].to_numpy()[s:e].max() > 100:
                        counts['legacy_ehl'] += 1
                        continue
                    if not length_range[0] <= n <= length_range[1]:
                        counts['length'] += 1
                        continue
                    d = segs[subj]
                    d['grf_x'].append(fx[s:e])
                    d['grf_y'].append(y_seg)
                    d['grf_z'].append(z_sign * fz[s:e])
                    d['cop_x'].append(cop_x)
                    d['cop_z'].append(cop_z)
                    d['trial_name'].append(trial)
                    for m in muscles:
                        d[m].append(mus[f'{m}_{sfx}'].to_numpy()[s:e])
                    d['achilles'].append(sum(mus[f'{m}_{sfx}'].to_numpy()[s:e]
                                             for m in ('gaslat', 'gasmed', 'soleus')))
                    for k, cols in jrf_cols.items():
                        v = jrf[cols[0] if side == 'right' else cols[1]].to_numpy()[s:e]
                        d[k].append(z_sign * v if k.endswith('_fz') else v)
                    seg_times[subj][trial][side].append((float(t[s]), float(t[min(e, len(t)) - 1])))
                    counts['kept'] += 1
    return segs, seg_times, dict(counts)


def get_all_segments(resampled_segs, key):
    """
    Collects all resampled segments for a given signal across all subjects.
    """
    all_segs = []
    for subj, data in resampled_segs.items():
        if subj == "time_resampled":
            continue
        if key in data:
            all_segs.extend(data[key])
    return np.array(all_segs)

def flatten_to_muscle_dict(seg_dict, muscle_keys):
    """
    Convert a subject-keyed dict  {subj: {muscle: [segs...]}, ...}
    into a muscle-keyed dict      {muscle: np.array of shape (N, T)}
    suitable for plot_muscle_grid.
    """
    out = {muscle: [] for muscle in muscle_keys}
    for subj, data in seg_dict.items():
        if not isinstance(data, dict):
            continue
        for muscle in muscle_keys:
            out[muscle].extend(data.get(muscle, []))
    return {m: np.array(segs) for m, segs in out.items() if len(segs) > 0}

def normalize_by_mass_in_order(seg_dict, all_masses, keys_to_normalize):
    """
    all_masses: dict mapping subject key → mass in kg (e.g. {'OA1': 63.5, 'Y1': 63}).
    """
    out = {}

    subject_keys = [k for k, v in seg_dict.items() if isinstance(v, dict)]

    missing = [s for s in subject_keys if s not in all_masses]
    if missing:
        raise ValueError(f"No mass entry for subjects: {missing}")

    for subj in subject_keys:
        mass = all_masses[subj]
        subj_dict = seg_dict[subj]
        out[subj] = {}

        for key, seg_list in subj_dict.items():
            if not isinstance(seg_list, list):
                out[subj][key] = seg_list
                continue

            if key in keys_to_normalize:
                out[subj][key] = [np.asarray(seg) / mass for seg in seg_list]
            else:
                out[subj][key] = seg_list

    # preserve non-subject entries like time_resampled
    for k, v in seg_dict.items():
        if not isinstance(v, dict):
            out[k] = v

    return out

def filter_segments(
    seg_dict,
    muscle_keys,
    consistency_mode='any',
    rms_threshold=0.5,  
    mean_threshold=0.5,
):

    # --- compute global bands ---
    all_segs_by_muscle = {}
    for muscle in muscle_keys:
        pooled = []
        for subj, data in seg_dict.items():
            if not isinstance(data, dict):
                continue
            for seg in data.get(muscle, []):
                pooled.append(np.asarray(seg))
        if pooled:
            all_segs_by_muscle[muscle] = np.stack(pooled)

    bands = {}
    for muscle, arr in all_segs_by_muscle.items():
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        bands[muscle] = {
            'mean': mean,
            'std': std,
            'lo': mean - 2.5 * std,
            'hi': mean + 2.5 * std,
        }

    # --- filter ---
    filtered_dict = {}
    dropped = []

    for subj, data in seg_dict.items():
        if not isinstance(data, dict):
            filtered_dict[subj] = data
            continue

        n_segs = len(next(
            (v for v in data.values() if isinstance(v, list) and len(v) > 0), []
        ))

        keep_mask = np.ones(n_segs, dtype=bool)
        bad_muscles_per_seg = [[] for _ in range(n_segs)]

        for muscle in muscle_keys:
            if muscle not in data or muscle not in bands:
                continue
            lo = bands[muscle]['lo']
            hi = bands[muscle]['hi']

            for i, seg in enumerate(data[muscle]):
                seg = np.asarray(seg)
                # excess is how far outside the band each point is (0 if inside)
                excess = np.maximum(seg - hi, 0) + np.maximum(lo - seg, 0)
                rms_excess = np.sqrt(np.mean(excess**4))   # catches peaky outliers
                lo2 = bands[muscle]['mean'] - 2 * bands[muscle]['std']
                hi2 = bands[muscle]['mean'] + 2 * bands[muscle]['std']
                pct_outside = np.mean((seg < lo2) | (seg > hi2))  # fraction of timepoints beyond ±2 std
                if rms_excess > rms_threshold or pct_outside > mean_threshold:
                    bad_muscles_per_seg[i].append(muscle)

        for i in range(n_segs):
            bad = bad_muscles_per_seg[i]
            is_bad = (consistency_mode == 'any' and len(bad) > 0) or \
                     (consistency_mode == 'all' and len(bad) == len(muscle_keys))
            if is_bad:
                keep_mask[i] = False
                dropped.append((subj, i, bad))

        filtered_dict[subj] = {}
        for key, val in data.items():
            if isinstance(val, list) and len(val) == n_segs:
                filtered_dict[subj][key] = [s for s, keep in zip(val, keep_mask) if keep]
            else:
                filtered_dict[subj][key] = val

    return filtered_dict, dropped, bands


def filter_segments_by_condition(
    seg_dict,
    muscle_keys,
    condition_fn,
    condition_key='trial_name',
    consistency_mode='any',
    band_k=5.5,
    rms_threshold=0.75,
    mean_threshold=0.33,
    floor_frac=0.1,
    min_cell_size=5,
):
    """
    Outlier filter judged within each subject x condition cell, instead of
    against bands pooled over every subject like filter_segments. A pooled band
    also trims real between-subject structure (age, sex, walking speed); a
    per-cell band only asks whether a cycle is abnormal for that person in that
    condition.

    Segments are grouped by condition_fn(seg_dict[subj][condition_key][i])
    (Silder: walking speed, lambda tn: tn.split('_')[1]); a subject without
    condition_key is one cell. Per cell and channel the band is
    median +/- band_k * sigma, sigma = 1.4826 * MAD -- robust, because with
    5-40 cycles per cell a single failed static-optimization solution inflates
    a mean/SD band enough to hide itself. sigma is floored at floor_frac x the
    channel's pooled SD (time-averaged) so near-zero MAD at inactive
    timepoints doesn't flag noise. A segment is flagged on a channel by the
    same two criteria as filter_segments: RMS-of-excess beyond the band above
    rms_threshold, or more than mean_threshold of timepoints beyond
    0.8 * band_k * sigma (filter_segments' 2.0/2.5 SD ratio). Cells with fewer
    than min_cell_size segments are kept whole.

    Returns (filtered_dict, dropped, bands) like filter_segments; bands maps
    (subj, condition) -> {channel: {'median', 'sigma', 'lo', 'hi'}}.
    """
    subjects = [s for s, d in seg_dict.items() if isinstance(d, dict)]
    floor = {}
    for key in muscle_keys:
        pooled = [np.asarray(seg) for s in subjects for seg in seg_dict[s].get(key, [])]
        if pooled:
            floor[key] = floor_frac * np.std(np.stack(pooled), axis=0).mean()

    filtered_dict, dropped, bands = {}, [], {}
    for subj, data in seg_dict.items():
        if not isinstance(data, dict):
            filtered_dict[subj] = data
            continue

        n_segs = len(next(
            (v for v in data.values() if isinstance(v, list) and len(v) > 0), []
        ))
        conds = ([condition_fn(c) for c in data[condition_key]] if condition_key in data
                 else [None] * n_segs)
        bad_muscles_per_seg = [[] for _ in range(n_segs)]

        for cond in dict.fromkeys(conds):
            idx = np.array([i for i, c in enumerate(conds) if c == cond])
            if len(idx) < min_cell_size:
                continue
            bands[(subj, cond)] = {}
            for key in muscle_keys:
                if key not in data or key not in floor:
                    continue
                arr = np.stack([np.asarray(data[key][i]) for i in idx])
                med = np.median(arr, axis=0)
                sigma = np.maximum(1.4826 * np.median(np.abs(arr - med), axis=0), floor[key])
                lo, hi = med - band_k * sigma, med + band_k * sigma
                bands[(subj, cond)][key] = {'median': med, 'sigma': sigma, 'lo': lo, 'hi': hi}
                excess = np.maximum(arr - hi, 0) + np.maximum(lo - arr, 0)
                rms_excess = np.sqrt(np.mean(excess ** 4, axis=1))   # catches peaky outliers
                pct_outside = np.mean(np.abs(arr - med) > 0.8 * band_k * sigma, axis=1)
                for j in np.where((rms_excess > rms_threshold) | (pct_outside > mean_threshold))[0]:
                    bad_muscles_per_seg[idx[j]].append(key)

        keep_mask = np.ones(n_segs, dtype=bool)
        for i, bad in enumerate(bad_muscles_per_seg):
            is_bad = (consistency_mode == 'any' and len(bad) > 0) or \
                     (consistency_mode == 'all' and len(bad) == len(muscle_keys))
            if is_bad:
                keep_mask[i] = False
                dropped.append((subj, i, bad))

        filtered_dict[subj] = {}
        for key, val in data.items():
            if isinstance(val, list) and len(val) == n_segs:
                filtered_dict[subj][key] = [s for s, keep in zip(val, keep_mask) if keep]
            else:
                filtered_dict[subj][key] = val

    return filtered_dict, dropped, bands


def _read_opensim_table(path):
    """Read an OpenSim .sto/.mot file (header ends at 'endheader') into a DataFrame."""
    with open(path) as f:
        for n, line in enumerate(f):
            if line.strip().lower() == 'endheader':
                break
    return pd.read_csv(path, sep=r'\s+', skiprows=n + 1)


DEFAULT_RESERVE_COORDS = ('hip_flexion', 'hip_adduction', 'knee_angle', 'ankle_angle')


def stance_reserve_fractions(seg_times, so_dir, id_dir, coords=DEFAULT_RESERVE_COORDS,
                             so_filename='{trial}/results_forces.sto',
                             id_filename='{trial}_id_filtered.mot'):
    """
    Static-optimization quality per stance cycle: peak |reserve actuator| over
    peak |inverse-dynamics moment| on the stance leg, for each coordinate in
    coords. Hicks et al. (2015) suggest reserves stay below ~5% of the peak net
    joint moment; larger values mean the muscles couldn't produce the moment.

    Walks seg_times in data_to_segs' order (subject -> trial -> side -> window),
    so row k is cycle k of that subject's segments; filter_segments_by_rules
    checks that alignment via the trial names. Reads {so_dir}/{so_filename}
    (columns '<coord>_<r|l>_reserve') and {id_dir}/{id_filename} (columns
    '<coord>_<r|l>_moment'); both file names may use {subject} and {trial}
    (Uhlrich: '{subject}/StaticOpt/{trial}/results_forces.sto').

    Returns {subject: {'trial_name': [...], 'coords': tuple(coords),
                       'reserve_frac': (n_cycles, len(coords)) array}}.
    A zero ID moment gives NaN, which never trips the rule.
    """
    out = {}
    for subject, trials in seg_times.items():
        names, rows = [], []
        for trial_name, sides in trials.items():
            so = _read_opensim_table(os.path.join(
                so_dir, so_filename.format(subject=subject, trial=trial_name)))
            idm = _read_opensim_table(os.path.join(
                id_dir, id_filename.format(subject=subject, trial=trial_name)))
            for side, windows in sides.items():
                side = side.lower()
                if side not in ('right', 'left'):
                    continue
                sfx = side[0]
                for s, e in windows:
                    so_win = so[(so['time'] >= s) & (so['time'] <= e)]
                    id_win = idm[(idm['time'] >= s) & (idm['time'] <= e)]
                    row = []
                    for c in coords:
                        res = so_win['%s_%s_reserve' % (c, sfx)].abs().max()
                        mom = id_win['%s_%s_moment' % (c, sfx)].abs().max()
                        row.append(res / mom if mom > 0 else np.nan)
                    names.append(trial_name)
                    rows.append(row)
        out[subject] = {'trial_name': names, 'coords': tuple(coords),
                        'reserve_frac': np.array(rows, dtype=float).reshape(len(rows), len(coords))}
    return out


def match_runs_to_trials(run_subjects, trial_names):
    """
    Name each run of a multi-run OpenSim log, which doesn't record its trial:
    the k-th run of a subject is that subject's k-th entry of trial_names (the
    order the batch ran them). Matching per subject keeps the rest aligned when
    a subject's runs are missing from the log. A run beyond a subject's trials
    gets None.
    """
    by_subj = {}
    for t in trial_names:
        by_subj.setdefault(t.split('_')[0], []).append(t)
    seen, names = {}, []
    for subj in run_subjects:
        k = seen.get(subj, 0)
        seen[subj] = k + 1
        trials = by_subj.get(subj, [])
        names.append(trials[k] if k < len(trials) else None)
    return names


_IK_RUN = re.compile(r"MODEL:\s*(\S+)[\s\S]*?InverseKinematicsTool completed\s+\d+\s+frames")
_IK_FRAME = re.compile(r"Frame \d+ \(t = ([0-9.eE+-]+)\):.*?RMS = ([0-9.eE+-]+), "
                       r"max = ([0-9.eE+-]+) \(([^)]+)\)")


def parse_ik_log_frames(file_path, trial_names):
    """
    Per-frame marker errors from an OpenSim IK log holding many runs (e.g.
    results/Silder/IK/Combined_ik_log.txt), each run matched to its trial by
    match_runs_to_trials (the subject is the model name up to its first '_').

    Returns {trial: DataFrame(time, rms, max, max_marker)}, errors in m. OpenSim
    logs only each frame's worst marker.
    """
    with open(file_path) as f:
        text = f.read()
    runs = list(_IK_RUN.finditer(text))
    names = match_runs_to_trials([r.group(1).split('_')[0] for r in runs], trial_names)
    out = {}
    for run, trial in zip(runs, names):
        if trial is None:
            continue
        frames = _IK_FRAME.findall(run.group(0))
        out[trial] = pd.DataFrame({'time': [float(f[0]) for f in frames],
                                   'rms': [float(f[1]) for f in frames],
                                   'max': [float(f[2]) for f in frames],
                                   'max_marker': [f[3] for f in frames]})
    return out


def _read_trc(path):
    """
    Marker trajectories from a .trc file: (time, {marker: (n_frames, 3) array in
    m}). Samples stored as exactly (0, 0, 0) -- how marker gaps are written --
    become NaN.
    """
    with open(path) as f:
        lines = f.read().splitlines()
    scale = 0.001 if lines[2].split()[4].lower() == 'mm' else 1.0
    names = lines[3].split()[2:]
    # data start right after the X1/Y1/Z1 line, with or without a blank line
    data = np.array([line.split() for line in lines[5:] if line.strip()], dtype=float)
    markers = {}
    for j, name in enumerate(names):
        xyz = data[:, 2 + 3 * j:5 + 3 * j] * scale
        xyz[(xyz == 0).all(axis=1)] = np.nan
        markers[name] = xyz
    return data[:, 1], markers


def clip_stances_to_capture(seg_times, marker_dir, filename='{trial}_transformed.trc'):
    """
    Drop stance windows that start before or end after the trial's motion
    capture (its .trc), keeping the rest of seg_times' structure and order.
    IK, and so SO/JRA, cannot cover them: data_to_segs would raise (or, without
    require_coverage, stretch the shorter muscle segment onto the GRF one).
    Silder Y8's markers stop ~0.5 s before its force plates in every trial.
    A window may overhang by up to one marker frame.
    Returns (clipped seg_times, [(trial, side, start, end, capture start, capture end)]).
    """
    clipped, removed = {}, []
    for subject, trials in seg_times.items():
        clipped[subject] = {}
        for trial_name, sides in trials.items():
            with open(os.path.join(marker_dir, filename.format(trial=trial_name))) as f:
                rows = [line.split() for line in f.read().splitlines()[5:] if line.strip()]
            t = np.array([float(r[1]) for r in rows])
            tol = np.median(np.diff(t))
            clipped[subject][trial_name] = {}
            for side, windows in sides.items():
                if not isinstance(windows, (list, tuple)):
                    clipped[subject][trial_name][side] = windows
                    continue
                keep = []
                for w in windows:
                    s, e = w
                    if s < t[0] - tol or e > t[-1] + tol:
                        removed.append((trial_name, side, s, e, t[0], t[-1]))
                    else:
                        keep.append(w)
                clipped[subject][trial_name][side] = keep
    return clipped, removed


def write_opensim_table(path, df, name='table', comment=None):
    """Write a DataFrame (first column 'time') as an OpenSim .sto that
    _read_opensim_table reads back."""
    with open(path, 'w', newline='\n') as f:
        f.write(f'{name}\nversion=1\nnRows={len(df)}\nnColumns={df.shape[1]}\ninDegrees=no\n')
        if comment:
            f.write(f'# {comment}\n')
        f.write('endheader\n')
        df.to_csv(f, sep='\t', index=False, lineterminator='\n', float_format='%.6g')


def trc_zero_gaps_to_nan(src, dst, markers=None):
    """
    Copy a .trc, rewriting marker samples stored as exactly (0, 0, 0) -- how
    gaps were exported -- as NaN, which OpenSim treats as missing instead of
    as a marker at the lab origin. markers: limit to these names (default
    all). Returns the number of samples rewritten; writes dst only if > 0.
    """
    with open(src) as f:
        lines = f.read().splitlines()
    names = lines[3].split()[2:]
    cols = [j for j, n in enumerate(names) if markers is None or n in markers]
    out, n_fixed = lines[:5], 0
    for line in lines[5:]:                 # blank / short lines pass through unchanged
        tok = line.split('\t')
        if len(tok) < 2 + 3 * len(names):
            out.append(line)
            continue
        for j in cols:
            k = 2 + 3 * j
            xyz = tok[k:k + 3]
            if all(v.strip() for v in xyz) and all(float(v) == 0.0 for v in xyz):
                tok[k:k + 3] = ['NaN'] * 3
                n_fixed += 1
        out.append('\t'.join(tok))
    if n_fixed:
        with open(dst, 'w', newline='\n') as f:
            f.write('\n'.join(out) + '\n')
    return n_fixed


def find_offset_clusters(marker_errors, min_offset=0.08, min_size=3):
    """
    Marker clusters (markers sharing a name up to trailing digits, e.g.
    'R.SH1'-'R.SH4' -> 'R.SH', at least min_size of them) whose every marker's
    median IK error exceeds min_offset m: a cluster that moved as a block after
    the static trial, which IK can't fit and which pulls the segment off.
    (Silder: such clusters sit 11-15 cm off; the next-largest are OA11's left
    thigh at <= 6.8 cm, which switching off doesn't improve.)
    marker_errors: DataFrame of per-marker errors (read_ik_marker_errors).
    Returns {cluster: [marker names]}.
    """
    groups = {}
    for col in marker_errors.columns:
        m = re.match(r'^(.*?)(\d+)$', col)
        if m and col not in ('time', 'rms', 'max', 'max_marker'):
            groups.setdefault(m.group(1), []).append(col)
    med = marker_errors.median(numeric_only=True)
    return {g: cols for g, cols in groups.items()
            if len(cols) >= min_size and all(med[c] > min_offset for c in cols)}


def read_ik_marker_errors(err_dir, trials=None, filename='{trial}_marker_errors.sto'):
    """
    Per-marker IK errors written by inverse_kinmatics(marker_errors_dir=...):
    {trial: DataFrame(time, <marker>..., rms, max, max_marker)}, errors in m.
    trials: names to load (default every file in err_dir); missing ones are
    skipped. stance_kinematic_checks takes this as ik_frames.
    """
    if trials is None:
        suffix = filename.format(trial='')
        trials = [f[:-len(suffix)] for f in sorted(os.listdir(err_dir)) if f.endswith(suffix)]
        trials = [t for t in trials if not t.endswith('_ik')]   # OpenSim's {trial}_ik_marker_errors
    out = {}
    for trial in trials:
        path = os.path.join(err_dir, filename.format(trial=trial))
        if not os.path.exists(path):
            continue
        df = _read_opensim_table(path)
        err = df.drop(columns='time')
        df['rms'] = np.sqrt((err ** 2).mean(axis=1))
        df['max'] = err.max(axis=1)
        df['max_marker'] = err.idxmax(axis=1)
        out[trial] = df
    return out


def ik_tracked_markers(setup_path):
    """Markers an IK setup .xml tracks: IKMarkerTasks applied with weight > 0."""
    import xml.etree.ElementTree as ET
    tracked = []
    for task in ET.parse(setup_path).getroot().iter('IKMarkerTask'):
        applied = (task.findtext('apply') or 'true').strip().lower() == 'true'
        if applied and float(task.findtext('weight') or 0) > 0:
            tracked.append(task.get('name'))
    return tracked


def ik_marker_errors_from_locations(trc_path, locations_path, markers=None):
    """
    Per-frame, per-marker IK errors (m) for an IK run done elsewhere (Uhlrich's
    came with the dataset): distance between each experimental marker (.trc)
    and its model marker ({trial}_ik_model_marker_locations.sto, columns
    '<marker>_tx/_ty/_tz', m), frames matched to the nearest .trc time.
    markers: names to compare (default every marker in both files); marker
    gaps give NaN. Returns DataFrame(time, <marker>...), the table
    inverse_kinmatics writes and read_ik_marker_errors reads.
    """
    t_trc, trc = _read_trc(trc_path)
    loc = _read_opensim_table(locations_path)
    names = [m for m in (trc if markers is None else markers) if m in trc and m + '_tx' in loc]
    t_loc = loc['time'].to_numpy()
    j = np.clip(np.searchsorted(t_trc, t_loc), 1, len(t_trc) - 1)
    j -= (t_loc - t_trc[j - 1]) < (t_trc[j] - t_loc)
    err = {m: np.linalg.norm(loc[[m + '_tx', m + '_ty', m + '_tz']].to_numpy() - trc[m][j], axis=1)
           for m in names}
    return pd.DataFrame({'time': t_loc, **err})


def _held_max(x, n):
    """Largest value x stays at or above for n consecutive samples (NaN if none)."""
    if len(x) < n:
        return np.nan
    held = np.lib.stride_tricks.sliding_window_view(x, n).min(axis=1).max()
    return held if np.isfinite(held) else np.nan


def _marker_side(name):
    """'R' / 'L' for a side-prefixed marker name ('R.Heel', 'L.TH1', 'r_calc',
    'L_5meta', 'r.ASIS', 'R_HJC'), else None."""
    pre = name[:2].upper()
    return pre[0] if pre in ('R.', 'R_', 'L.', 'L_') else None


def stance_kinematic_checks(seg_times, marker_dir, grf_pickle_dir, ik_frames=None,
                            ik_dir=None, marker_filename='{trial}_transformed.trc',
                            ik_filename='{trial}_ik_filtered.mot',
                            heel_marker='{S}.Heel', toe_marker='{S}.MT5',
                            angle_coord='ankle_angle', n_points=100,
                            load_frac=0.1, min_duration=0.02,
                            grf_filename=None, ik_key='{trial}'):
    """
    Per-cycle checks that the force plates, markers and IK describe the same
    foot, for filter_segments_by_rules:

    cop_outside_foot (m): how far the stance foot's COP lies outside the span
      from its heel marker to its toe marker along x (walking direction taken
      from heel -> toe), held for min_duration while the foot carries more than
      load_frac x its peak vertical force (negative: the COP stays that far
      inside). A COP well outside the foot means the plate is measuring another
      load as well -- e.g. the other foot landing on the same plate. NaN if no
      frame qualifies.
    ik_marker_err (m): worst IK error of any stance-side marker ('R.' / 'L.'
      prefix) in any frame of the stance. A marker glitch or dropout throws
      that frame's joint angles, and the ID moments and muscle forces built on
      them, off. ik_frames is either read_ik_marker_errors' per-marker tables or
      parse_ik_log_frames' log summary; the log keeps only each frame's worst
      marker, so there only frames whose worst marker is on the stance side
      count. NaN when the trial isn't in ik_frames (or ik_frames is None).
    ankle_angle (deg, n_cycles x n_points): the stance leg's IK angle_coord over
      the stance window, from {ik_dir}/{ik_filename}; only when ik_dir is given.
      filter_segments_by_rules compares it with the subject's other cycles.

    GRFs come from the pickle {grf_pickle_dir}/{trial}, or with grf_filename
    the .mot/.sto {grf_pickle_dir}/{grf_filename} (right foot 'ground_force_*',
    left '1_ground_force_*'), markers from {marker_dir}/{marker_filename};
    marker gaps stored as zeros are ignored. File names may use {subject} and
    {trial}; ik_frames is looked up by ik_key (e.g. '{subject}_{trial}' when
    trial names repeat across subjects, as in Uhlrich). heel_marker/toe_marker
    are templates over {S} ('R'/'L') or {'right': ..., 'left': ...} dicts; a
    marker is on a side if its name starts with 'R.'/'R_' or 'L.'/'L_' (any
    case). Walks seg_times in data_to_segs' order (subject -> trial -> side ->
    window), like stance_reserve_fractions.

    Returns {subject: {'trial_name': [...], 'cop_outside_foot': array,
                       'ik_marker_err': array[, 'ankle_angle': array]}}.
    """
    out = {}
    for subject, trials in seg_times.items():
        names, cop_out, ik_err, angles = [], [], [], []
        for trial_name, sides in trials.items():
            names_kw = dict(subject=subject, trial=trial_name)
            tm, markers = _read_trc(os.path.join(marker_dir, marker_filename.format(**names_kw)))
            if grf_filename is None:
                grf = pd.read_pickle(os.path.join(grf_pickle_dir, trial_name))
            else:
                grf = _read_opensim_table(os.path.join(grf_pickle_dir,
                                                       grf_filename.format(**names_kw)))
            frames = ik_frames.get(ik_key.format(**names_kw)) if ik_frames is not None else None
            ik = (_read_opensim_table(os.path.join(ik_dir, ik_filename.format(**names_kw)))
                  if ik_dir is not None else None)
            n_held = max(1, int(round(min_duration / np.median(np.diff(tm)))))
            for side, windows in sides.items():
                side = side.lower()
                if side not in ('right', 'left'):
                    continue
                S = side[0].upper()
                pre = '' if side == 'right' else '1_'
                heel_name, toe_name = (m[side] if isinstance(m, dict) else m.format(S=S)
                                       for m in (heel_marker, toe_marker))
                heel = markers[heel_name][:, 0]
                toe = markers[toe_name][:, 0]
                for s, e in windows:
                    sel = (tm >= s) & (tm <= e)
                    fy = np.interp(tm[sel], grf['time'], grf[pre + 'ground_force_vy'])
                    cop = np.interp(tm[sel], grf['time'], grf[pre + 'ground_force_px'])
                    h, t = heel[sel], toe[sel]
                    d = np.sign(np.nanmedian(t - h)) if np.isfinite(t - h).any() else np.nan
                    outside = np.fmax(d * (cop - t), d * (h - cop))
                    outside[~np.isfinite(outside) | (fy <= load_frac * fy.max())] = -np.inf
                    cop_out.append(_held_max(outside, n_held))
                    if frames is None:
                        ik_err.append(np.nan)
                    else:
                        f = frames[(frames['time'] >= s) & (frames['time'] <= e)]
                        side_cols = [c for c in f.columns if _marker_side(c) == S]
                        if side_cols:            # per-marker errors: every stance-side marker
                            ik_err.append(f[side_cols].max().max() if len(f) else np.nan)
                        else:                    # IK log: only each frame's worst marker
                            f = f[f['max_marker'].map(_marker_side) == S]
                            ik_err.append(f['max'].max() if len(f) else np.nan)
                    if ik is not None:
                        angles.append(np.interp(np.linspace(s, e, n_points), ik['time'],
                                                ik['%s_%s' % (angle_coord, side[0])]))
                    names.append(trial_name)
        out[subject] = {'trial_name': names, 'cop_outside_foot': np.array(cop_out, dtype=float),
                        'ik_marker_err': np.array(ik_err, dtype=float)}
        if ik_dir is not None:
            out[subject]['ankle_angle'] = np.array(angles, dtype=float).reshape(-1, n_points)
    return out


DEFAULT_FORCE_CAP_CHANNELS = {
    'hip_jrf':   ('hip_fx', 'hip_fy', 'hip_fz'),
    'knee_jrf':  ('knee_fx', 'knee_fy', 'knee_fz'),
    'ankle_jrf': ('ankle_fx', 'ankle_fy', 'ankle_fz'),
    'achilles':  ('achilles',),
}


def filter_segments_by_rules(
    seg_dict,
    condition_fn,
    condition_key='trial_name',
    reserve_fractions=None,
    contact_min_frac=0.8,
    edge_max_bw=0.2,
    reserve_max_frac=0.05,
    force_cap_mult=2.0,
    force_cap_channels=DEFAULT_FORCE_CAP_CHANNELS,
    kinematic_checks=None,
    cop_outside_max=0.25,
    ik_marker_max=0.30,
    ankle_angle_max_dev=40.0,
    angle_core=(0.1, 0.9),
    grf_key='grf_y',
    gravity=9.81,
):
    """
    Rule-based cycle screen for missteps and implausible static-optimization
    solutions. Each rule is a physical criterion that can be stated in a
    methods section, rather than a statistical band; set a threshold to None to
    disable that rule.

    Partial force-plate contact (a misstep -- part of the foot off the plate):
      the first-half peak, second-half peak, or mean of grf_key is below
      contact_min_frac x the median of that subject's cycles in the same
      condition (condition_fn(seg_dict[subj][condition_key][i]); Silder: speed).
      Reasons: 'contact_pk1', 'contact_pk2', 'contact_mean'.
    Stance not complete on the plate: grf_key at the first or last sample above
      edge_max_bw x body weight (grf_key in N/kg, divided by gravity) -- heel
      strike or toe-off happened off the plate, e.g. a single-peak cycle whose
      push-off never reaches the plate. Reasons: 'contact_start', 'contact_end'.
    Implausible static optimization:
      - any stance-leg reserve fraction from stance_reserve_fractions above
        reserve_max_frac (reason 'reserve_<coord>'); skipped if
        reserve_fractions is None.
      - the peak resultant of any force_cap_channels group (component keys
        missing from the data are skipped) above force_cap_mult x the cohort
        median of that peak (reason 'cap_<name>').
    Force plates and markers disagree (from stance_kinematic_checks; skipped if
    kinematic_checks is None; NaN never trips):
      - the stance foot's COP more than cop_outside_max m outside its heel-toe
        marker span (reason 'cop_outside_foot'): the plate is also loaded by
        something else, e.g. the other foot landing on the same plate.
      - a stance-side marker fit worse than ik_marker_max m in some IK frame
        (reason 'ik_marker'): a marker glitch that throws that frame's
        kinematics off.
      - the stance leg's IK ankle angle more than ankle_angle_max_dev degrees
        from the median of that subject's cycles in the same condition, at any
        point within angle_core (fraction of stance; reason 'ik_ankle_angle'):
        a bad IK solution, which rotates the talus frame the ankle JRF is
        expressed in. Needs 'ankle_angle' in kinematic_checks (ik_dir given).

    Returns (filtered_dict, dropped, metrics) like the other filters: dropped is
    [(subj, i, [reasons])], and metrics maps subj -> {metric: per-cycle array}
    (contact ratios, cap ratios, reserve fractions, kinematic checks) for
    threshold sweeps.
    """
    def _check_aligned(per_cycle, subj, data, what):
        if list(per_cycle['trial_name']) != list(data.get('trial_name', [])):
            raise ValueError('%s for %s are not aligned with its segments (different '
                             'trial-name sequence); were they computed from the same '
                             'stance windows?' % (what, subj))

    subjects = [s for s, d in seg_dict.items() if isinstance(d, dict)]
    caps = {name: keys for name, keys in force_cap_channels.items()
            if subjects and all(k in seg_dict[subjects[0]] for k in keys)}

    metrics = {}
    for subj in subjects:
        data = seg_dict[subj]
        grf = (np.stack([np.asarray(seg) for seg in data[grf_key]]) if data[grf_key]
               else np.empty((0, 2)))
        half = grf.shape[1] // 2
        m = {'pk1': grf[:, :half].max(axis=1) if len(grf) else np.array([]),
             'pk2': grf[:, half:].max(axis=1) if len(grf) else np.array([]),
             'mean': grf.mean(axis=1) if len(grf) else np.array([])}
        conds = np.array([condition_fn(c) for c in data[condition_key]]) if condition_key in data \
            else np.zeros(len(grf))
        for key in ('pk1', 'pk2', 'mean'):
            rel = np.full(len(grf), np.nan)
            for cond in np.unique(conds):
                sel = conds == cond
                rel[sel] = m[key][sel] / np.median(m[key][sel])
            m['contact_%s_rel' % key] = rel
        m['contact_start_bw'] = grf[:, 0] / gravity if len(grf) else np.array([])
        m['contact_end_bw'] = grf[:, -1] / gravity if len(grf) else np.array([])
        for name, keys in caps.items():
            comps = [np.stack([np.asarray(seg) for seg in data[k]]) for k in keys]
            m['peak_' + name] = np.sqrt(sum(c ** 2 for c in comps)).max(axis=1)
        if reserve_fractions is not None:
            rf = reserve_fractions[subj]
            _check_aligned(rf, subj, data, 'reserve_fractions')
            for j, coord in enumerate(rf['coords']):
                m['reserve_' + coord] = rf['reserve_frac'][:, j]
        if kinematic_checks is not None:
            kc = kinematic_checks[subj]
            _check_aligned(kc, subj, data, 'kinematic_checks')
            m['cop_outside_foot'] = kc['cop_outside_foot']
            m['ik_marker_err'] = kc['ik_marker_err']
            if 'ankle_angle' in kc:
                ang = kc['ankle_angle']
                g = np.linspace(0, 1, ang.shape[1])
                core = (g >= angle_core[0]) & (g <= angle_core[1])
                dev = np.full(len(ang), np.nan)
                for cond in np.unique(conds):
                    sel = conds == cond
                    dev[sel] = np.abs(ang[sel] - np.median(ang[sel], axis=0))[:, core].max(axis=1)
                m['ankle_angle_dev'] = dev
        metrics[subj] = m

    for name in caps:
        cohort_median = np.median(np.concatenate([metrics[s]['peak_' + name] for s in subjects]))
        for s in subjects:
            metrics[s]['cap_%s_rel' % name] = metrics[s]['peak_' + name] / cohort_median

    filtered_dict, dropped = {}, []
    for subj, data in seg_dict.items():
        if not isinstance(data, dict):
            filtered_dict[subj] = data
            continue
        m = metrics[subj]
        n_segs = len(data[grf_key])
        reasons = [[] for _ in range(n_segs)]
        for i in range(n_segs):
            if contact_min_frac is not None:
                for key in ('pk1', 'pk2', 'mean'):
                    if m['contact_%s_rel' % key][i] < contact_min_frac:
                        reasons[i].append('contact_' + key)
            if edge_max_bw is not None:
                for edge in ('start', 'end'):
                    if m['contact_%s_bw' % edge][i] > edge_max_bw:
                        reasons[i].append('contact_' + edge)
            if reserve_max_frac is not None and reserve_fractions is not None:
                for coord in reserve_fractions[subj]['coords']:
                    if m['reserve_' + coord][i] > reserve_max_frac:   # NaN never trips
                        reasons[i].append('reserve_' + coord)
            if force_cap_mult is not None:
                for name in caps:
                    if m['cap_%s_rel' % name][i] > force_cap_mult:
                        reasons[i].append('cap_' + name)
            if kinematic_checks is not None:
                if cop_outside_max is not None and m['cop_outside_foot'][i] > cop_outside_max:
                    reasons[i].append('cop_outside_foot')
                if ik_marker_max is not None and m['ik_marker_err'][i] > ik_marker_max:
                    reasons[i].append('ik_marker')
                if (ankle_angle_max_dev is not None and 'ankle_angle_dev' in m
                        and m['ankle_angle_dev'][i] > ankle_angle_max_dev):
                    reasons[i].append('ik_ankle_angle')
        keep_mask = np.array([not r for r in reasons], dtype=bool)
        dropped += [(subj, i, r) for i, r in enumerate(reasons) if r]
        filtered_dict[subj] = {}
        for key, val in data.items():
            if isinstance(val, list) and len(val) == n_segs:
                filtered_dict[subj][key] = [s for s, keep in zip(val, keep_mask) if keep]
            else:
                filtered_dict[subj][key] = val

    return filtered_dict, dropped, metrics


def filter_segs_by_metadata(segs, key, values):
    """
    Filter a subject-keyed segment dict down to only the segments where
    segs[subj][key][i] is in `values`, applying the same filter identically to
    every list-valued signal (including `key` itself) to keep them aligned --
    mirrors filter_segments' generic list-key handling above. Works for any
    per-segment metadata key already threaded through data_to_segs (trial_name
    today; reusable for any future stratification axis without changes here).

    Subjects with zero matching segments are kept with empty lists (not
    dropped), consistent with how filter_segments behaves. Non-dict entries
    (e.g. 'time_resampled') pass through unchanged. Returns a new dict --
    does not mutate `segs`.
    """
    out = {}
    for subj, data in segs.items():
        if not isinstance(data, dict):
            out[subj] = data
            continue

        if key not in data:
            # Nothing to filter on for this subject -- treat as no matches.
            out[subj] = {k: ([] if isinstance(v, list) else v) for k, v in data.items()}
            continue

        n_segs = len(data[key])
        keep_mask = [v in values for v in data[key]]

        out[subj] = {}
        for k, v in data.items():
            if isinstance(v, list) and len(v) == n_segs:
                out[subj][k] = [item for item, keep in zip(v, keep_mask) if keep]
            else:
                out[subj][k] = v

    return out


def pack_metadata(split_dict, metadata_keys):
    """
    Build parallel subject_id/metadata arrays for a split_dict, in the same
    (subj, i) iteration order as the split notebooks' dict_to_array -- so the
    two stay aligned by construction.

    Args:
        split_dict: {subj: {signal_key: [seg, seg, ...], ...}, ...}
        metadata_keys: list of per-segment keys already present in each
            subject's dict (e.g. ['trial_name']) to pack alongside subject_id.
            Adding a new groupable key later is just adding its name here --
            this function doesn't hardcode which keys exist.

    Returns:
        dict mapping 'subject_id' and each entry in metadata_keys to a 1D
        np.ndarray of length equal to the total segment count, in the same
        row order dict_to_array would produce for the same split_dict.
    """
    packed = {'subject_id': [], **{key: [] for key in metadata_keys}}

    for subj, data in split_dict.items():
        if metadata_keys:
            num_segs = len(data[metadata_keys[0]])
        else:
            num_segs = len(next(iter(data.values())))

        for i in range(num_segs):
            packed['subject_id'].append(subj)
            for key in metadata_keys:
                packed[key].append(data[key][i])

    return {key: np.array(vals) for key, vals in packed.items()}


#Plotting funcions
def plot_achilles_segments(achilles_resampled, time_resampled, figsize=(10, 10), linewidth=2):
    """
    achilles_resampled: list/array of segments, each shape (T,)
    time_resampled: typically resampled_segs['time_resampled'] where time_resampled[0] is (T,)
    """

    num_segments = len(achilles_resampled)
    x = time_resampled[0] * 100  # percent stance

    for i in range(num_segments):
        plt.plot(x, achilles_resampled[i], linewidth=linewidth)

    plt.ylabel("Achilles Muscle Force (N)", fontsize=18)
    plt.xlabel("Percent Normalized Stance", fontsize=18)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.tight_layout()
    plt.show()


def plot_muscle_grid(
    resampled_muscles,
    time_resampled,
    muscle_keys,
    nrows=11,
    ncols=3,
    figsize=(15, 25),
    alpha=0.4,
    linewidth=2,
    plot_mean=True,
    mean_linewidth=3,
):
    """
    resampled_muscles[muscle] -> list or array of (N_segments, T)
    time_resampled[0] -> (T,) in [0,1]
    muscle_keys -> list of base muscle names (strings)
    """

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten()

    x = time_resampled[0] * 100  # percent stance

    for i, ax in enumerate(axes):
        if i >= len(muscle_keys):
            ax.axis("off")
            continue

        key = muscle_keys[i]
        segments = resampled_muscles[key]

        # plot all segments
        for seg in segments:
            ax.plot(x, seg, linewidth=linewidth, color="#A2C7E7", alpha=alpha)

        # mean curve
        if plot_mean and len(segments) > 0:
            Y = np.asarray(segments)
            if Y.ndim == 2:
                ax.plot(x, Y.mean(axis=0), linewidth=mean_linewidth)

        # labels
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("Percent Normalized Stance", fontsize=12)
        if i % ncols == 0:
            ax.set_ylabel("Muscle Force (N)", fontsize=12)

        # auto title from key
        title = key.replace("_", " ").title()
        ax.set_title(title, fontsize=18)

        ax.tick_params(axis="x", labelsize=16)
        ax.tick_params(axis="y", labelsize=16)

    plt.tight_layout()
    plt.show()

def summarize_segments(log_text):
    """
    Takes raw multiline text like 'Trial:OA1_80_2, start time:0.6065'
    and returns a summary count of segments per subject.
    """
    # Extract subject codes using regex (e.g. OA1, OA2, OA17, etc.)
    subjects = re.findall(r"Trial:(OA\d+)_", log_text)
    counts = Counter(subjects)

    # Print nicely formatted summary
    print(f"{'Subject':<8} {'# Segments':>10}")
    print("-" * 22)
    for subj, n in sorted(counts.items(), key=lambda x: int(x[0][2:])):  # sort by number
        print(f"{subj:<8} {n:>10}")
    print("-" * 22)
    print(f"{'Total':<8} {sum(counts.values()):>10}")

    return counts
