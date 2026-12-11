import os

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks


def lowpass_filter_df(df: pd.DataFrame, cutoff: float, fs: float, order: int = 2):
    """
    Fourth order low-pass butterworth filter 

    Parameters
    ----------
    df : data frame to be filtered
    cutoff : cutoff frequency for low-pass filtering
    fs : data sampling frequency
    order : filter order, doubled effectively due to use of filtfilt


    Returns
    -------
    filters i/p dataframe in-place
    """
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    
    #create filter
    b, a = butter(order, normal_cutoff, btype='low', analog=False)  # type: ignore
    #apply to dataframe
    cols = df.columns
    for col in cols:
        if col in df.columns:
            df[col] = filtfilt(b, a, df[col].astype(float))
    return df

def filter_ik(input_path: str, output_path: str): 
    """
    Filters inverse kinematic data

    Parameters
    ----------
    input_path : file path to raw inverse kinematics results
    output_path : destination path for filtered IK 

    Returns
    -------
    doesn't return anything, just writes a new file of filtered IK
    """
    with open(input_path, 'r') as f:
        header = [next(f) for _ in range(10)]
        ik_df = pd.read_csv(f, sep = '\t')
    #separate time col
    time_col = ik_df['time']
    ik_df = ik_df.drop('time', axis = 1)
    #filter @ 6hz with a 100 hz sampling rate
    lowpass_filter_df(ik_df, 6, 100)
    #write data to ouptut file
    ik_df.insert(0, 'time', time_col)
    with open(output_path, 'w') as f:
        for line in header:
            f.write(line)
        ik_df.to_csv(f, sep='\t', index=False, lineterminator='\n')

def filter_id(input_path: str, output_path: str): 
    """
    Filters inverse dynamics data

    Parameters
    ----------
    input_path : file path to raw inverse dynamics results
    output_path : destination path for filtered ID 

    Returns
    -------
    doesn't return anything, just writes a new file of filtered ID
    """
    with open(input_path, 'r') as f:
        header = [next(f) for _ in range(6)]
        id_df = pd.read_csv(f, sep = '\t')
    #separate time col
    time_col = id_df['time']
    id_df = id_df.drop('time', axis = 1)
    #filter @ 6hz with a 100 hz sampling rate
    lowpass_filter_df(id_df, 6, 100)
    #write data to ouptut file
    id_df.insert(0, 'time', time_col)
    with open(output_path, 'w') as f:
        for line in header:
            f.write(line)
        id_df.to_csv(f, sep='\t', index=False, lineterminator='\n')

def _mask_to_segs(mask):
    """
    (start, end) index pairs of the True runs in a boolean mask, end exclusive.
    Runs that touch the first or last sample are dropped (incomplete contacts).
    """
    starts = np.where(np.diff(mask.astype(int)) == 1)[0] + 1
    ends = np.where(np.diff(mask.astype(int)) == -1)[0] + 1
    #edge cases
    if ends.size and starts.size and ends[0] < starts[0]:
        ends = ends[1:]
    if starts.size > ends.size:
        starts = starts[:len(ends)]
    return list(zip(starts, ends))


def _filter_contact(x, b, a):
    """
    Zero-lag low-pass of one plate contact's samples only. Filtering a whole
    trial instead lets the zeros recorded while the plate is unloaded bleed
    into the contact, pulling the COP toward the lab origin at heel strike and
    toe-off. Odd padding (point reflection about each end) keeps a linear COP
    progression exact at the edges.
    """
    x = np.asarray(x, dtype=float)
    if len(x) <= 3 * max(len(a), len(b)):
        return x
    return filtfilt(b, a, x, padtype='odd', padlen=len(x) - 1)


def detect_foot_and_stance(tracking_df: pd.DataFrame, force_df: pd.DataFrame, threshold: float,
                           trial_name: str, pickle_path: str, min_duration: float = 0.5,
                           min_contact: float = 0.02, cop_cutoff: float = 6, fs: float = 2000):
    """
    Function for re-naming ground reaction force data. Splits each force plate's data into
    contacts, assigns each contact to the left or right foot by comparing its center of pressure
    to the heel marker x coordinates, and builds left/right force, COP and torque channels plus
    stance windows.

    A contact is a run of plate vertical force above `threshold`. A foot that lands across two
    plates leaves an overlapping contact on each, so overlapping contacts assigned to the same
    foot are merged into one stance: forces add, the COP is the vertical-force-weighted mean of
    the plate COPs, and the torque is taken about that combined COP. A stance is kept if it lasts
    at least `min_duration`; contacts shorter than `min_contact` (threshold chatter at contact
    edges) are ignored. Each contact's COP and torque are low-pass filtered over that contact
    only.

    Up to v3 every plate contact was its own stance and contacts under 0.5 s were dropped, so a
    straddled stance either lost the short contact's force or became two overlapping windows with
    the two plate COPs summed; COP and torque were filtered over the whole trial, zeros included.

    Parameters
    ----------
    tracking_df : dataframe containing rotated and scaled tracking data of x coordinates for heel markers
    force_df : dataframe containing rotated and scaled ground reaction force data, point data, and ground torque data (process_grf output; COP and torque unfiltered)
    threshold : force threshold for extracting gait cycles
    trial_name : string containing the name of the subject, speed, and trial number. Used as a key in the dictionary that stores stance phase times for each trial
    pickle_path : string specifying the file directory in which prcoessed grf pickles are stored for later use
    min_duration : shortest stance kept (s)
    min_contact : shortest plate contact assigned to a foot (s)
    cop_cutoff : low-pass cutoff for COP and torque (Hz)
    fs : force sampling rate (Hz)

    Returns
    -------
    final_df : re-formatted dataframe of ground reaction force data that is either right foot or left foot, rather than one of three force plates
    stance_segs : dictionary with keys as trial name and values as left and right stance segment times, in time order
    """
    #initialize dictionary for current trial
    stance_segs = {trial_name: {'left': [], 'right': []}}
    n = len(force_df)
    time_force = np.asarray(force_df['time'].values)
    tracking_time = np.asarray(tracking_df['Time'].values)
    heels = {'left': np.asarray(tracking_df['L.Heel'].values),
             'right': np.asarray(tracking_df['R.Heel'].values)}
    b, a = butter(2, cop_cutoff / (0.5 * fs), btype='low')  # type: ignore
    #split each plate into contacts and assign each contact to a foot
    contacts = {'left': [], 'right': []}
    prev_foot = 'unknown'
    for i in range(1, 4):
        fy = np.asarray(force_df[f'FY{i}'].values, dtype=float)
        for (s, e) in _mask_to_segs(fy > threshold):
            force_t1, force_t2 = time_force[s], time_force[e]
            if force_t2 - force_t1 < min_contact:
                continue
            # pick the tracking samples over the whole contact
            tracking_mask = (tracking_time >= force_t1) & (tracking_time <= force_t2)
            if tracking_mask.sum() < 2:
                continue
            force = force_df[[f'FX{i}', f'FY{i}', f'FZ{i}']].values[s:e].astype(float)
            cop = np.column_stack([_filter_contact(force_df[f'{c}{i}'].values[s:e], b, a)
                                   for c in ('X', 'Y', 'Z')])
            torque = np.column_stack([_filter_contact(force_df[f'{m}{i}'].values[s:e], b, a)
                                      for m in ('MX', 'MY', 'MZ')])
            # distances between cop and heel markers (interpolated to force timestamps)
            t_tr = tracking_time[tracking_mask]
            lheel_force = np.interp(time_force[s:e], t_tr, heels['left'][tracking_mask])
            rheel_force = np.interp(time_force[s:e], t_tr, heels['right'][tracking_mask])
            dist_L = np.mean(np.abs(cop[:, 0] - lheel_force))
            dist_R = np.mean(np.abs(cop[:, 0] - rheel_force))
            if dist_L + 1e-6 < dist_R:
                side = 'left'
            elif dist_R + 1e-6 < dist_L:
                side = 'right'
            elif prev_foot == 'right':
                side = 'left'
            else:
                side = 'right'
            prev_foot = side
            contacts[side].append({'s': s, 'e': e, 'force': force, 'cop': cop, 'torque': torque})

    channels = {}
    for side, side_contacts in contacts.items():
        force = np.zeros((n, 3))
        cop = np.zeros((n, 5))   # x, y, z, then x and z relative to their values at the first vertical-force peak
        torque = np.zeros((n, 3))
        #merge overlapping contacts of this foot (one foot across two plates) into stances
        stances = []
        for c in sorted(side_contacts, key=lambda c: c['s']):
            if stances and c['s'] < stances[-1]['e']:
                stances[-1]['e'] = max(stances[-1]['e'], c['e'])
                stances[-1]['contacts'].append(c)
            else:
                stances.append({'s': c['s'], 'e': c['e'], 'contacts': [c]})
        for st in stances:
            s, e = st['s'], st['e']
            if time_force[e] - time_force[s] < min_duration:
                continue
            if len(st['contacts']) == 1:
                c = st['contacts'][0]
                force[s:e] = c['force']
                cop[s:e, :3] = c['cop']
                torque[s:e] = c['torque']
            else:
                for c in st['contacts']:
                    force[c['s']:c['e']] += c['force']
                    cop[c['s']:c['e'], :3] += c['cop'] * c['force'][:, [1]]
                cop[s:e, :3] /= force[s:e, [1]]
                # each plate's torque plus its force's moment about the combined COP
                for c in st['contacts']:
                    r = c['cop'] - cop[c['s']:c['e'], :3]
                    torque[c['s']:c['e']] += c['torque'] + np.cross(r, c['force'])

            #COP x and z relative to their values at the first vertical-force peak, until the last peak
            fy_seg = force[s:e, 1]
            copx_seg = cop[s:e, 0]
            copx_norm = np.zeros_like(copx_seg)
            dist = int(0.2 * fs)
            peaks, props = find_peaks(fy_seg, height = 0.5 * np.max(fy_seg), distance=dist)
            N = len(fy_seg)
            if peaks.size >= 2:
                pk1 = peaks[0]
                pk2 = peaks[-1]
            elif peaks.size == 1:
                print(f'one peak found!, trial: {trial_name}, start time: {s}')
                pk1 = peaks[0]
                pk2 = N
            else:
                print(f'no peaks found! trial: {trial_name}, start time: {s}')
                pk1 = int(np.argmax(fy_seg))
                pk2 = N
            copx_norm[pk1:pk2] = copx_seg[pk1:pk2] - copx_seg[pk1]
            cop[s:e, 3] = copx_norm
            # z the same way (v4+: the lab-frame z position says where on the walkway the
            # foot landed, and Uhlrich's treadmill cop_z is relative like this)
            copz_seg = cop[s:e, 2]
            cop[s + pk1:s + pk2, 4] = copz_seg[pk1:pk2] - copz_seg[pk1]
            stance_segs[trial_name][side].append((time_force[s], time_force[e]))
        channels[side] = (force, cop, torque)

    right_force, right_cop, right_torque = channels['right']
    left_force, left_cop, left_torque = channels['left']
    # Combine into a final output DataFrame
    final_df = pd.DataFrame({
        'time': time_force,
        # Right forces
        'ground_force_vx': right_force[:, 0],
        'ground_force_vy': right_force[:, 1],
        'ground_force_vz': right_force[:, 2],
         # Right COP
        'ground_force_px': right_cop[:, 0],
        'ground_force_py': right_cop[:, 1],
        'ground_force_pz': right_cop[:, 2],
        'ground_force_new_px' : right_cop[:, 3],
        'ground_force_new_pz' : right_cop[:, 4],
        # Left forces
        '1_ground_force_vx': left_force[:, 0],
        '1_ground_force_vy': left_force[:, 1],
        '1_ground_force_vz': left_force[:, 2],
        # Left COP
        '1_ground_force_px': left_cop[:, 0],
        '1_ground_force_py': left_cop[:, 1],
        '1_ground_force_pz': left_cop[:, 2],
        '1_ground_force_new_px' : left_cop[:, 3],
        '1_ground_force_new_pz' : left_cop[:, 4],
        # Right torques
        'ground_torque_x': right_torque[:, 0],
        'ground_torque_y': right_torque[:, 1],
        'ground_torque_z': right_torque[:, 2],
        # Left torques
        '1_ground_torque_x': left_torque[:, 0],
        '1_ground_torque_y': left_torque[:, 1],
        '1_ground_torque_z': left_torque[:, 2],

    })
    #write our final df to a .pkl file for faster loading because we will need it later
    os.makedirs(pickle_path, exist_ok=True)
    final_df.to_pickle(os.path.join(pickle_path, trial_name))
    final_df = final_df.drop(columns=['1_ground_force_new_px', 'ground_force_new_px',
                                      '1_ground_force_new_pz', 'ground_force_new_pz'])
    return final_df, stance_segs        

def process_hjc_trc(input_path: str, output_path: str, markers_to_drop: list):
    """
    Transforms raw tracking data with a rotation and unit conversion (mm -> m)

    Parameters
    ----------
    input_path : file path to raw tracking data file
    output_path : file path for writing transformed tracking data 

    Returns
    -------
    dataframe containing x coordinates of left and right heel markers
    """
    #Load file
    with open(input_path, 'r') as f:
        header = [next(f) for _ in range(5)]
        metadata_values = header[2].strip().split()
        if 'mm' in metadata_values:
            units_index = metadata_values.index('mm')
            metadata_values[units_index] = 'm'
            header[2] = '\t'.join(metadata_values) + '\n'
        marker_names = header[3].strip().split()
        col_names = header[4].strip().split()
        tracking_df = pd.read_csv(f, sep='\t', header = None)  
    header[3] = '\t\t' + '\t'.join(marker_names) + '\n'
    #drop unnamed columns
    tracking_df.dropna(axis=1, how='all', inplace=True)
    #Split metadata (Frame # and Time)
    meta_cols = tracking_df.columns[:2]  
    meta_df = tracking_df[meta_cols]
    meta_df = meta_df.rename(columns={meta_df.columns[0]: '', meta_df.columns[1]: ''})
    tracking_df = tracking_df.drop(columns=meta_cols)
    tracking_df.columns = col_names
    #get index corresponding to heel markers
    r_idx = marker_names.index('R.Heel')
    l_idx = marker_names.index('L.Heel')
    #get corresponding x position columns for heel markers
    r_x_col = (r_idx - 2) * 3
    l_x_col = (l_idx - 2) * 3 
    #extract position data for heel markers
    r_heel = tracking_df.iloc[:, r_x_col] / 1000
    l_heel = tracking_df.iloc[:, l_x_col] / 1000
    heel_df = pd.concat([meta_df.iloc[:, 1], r_heel, l_heel], axis=1)
    heel_df.columns = ['Time','R.Heel', 'L.Heel']
    #associate marker data with names
    marker_names = marker_names[2 :]
    marker_dict = {}
    for i, name in enumerate(marker_names):
        start_col = i * 3
        marker_dict[name] = tracking_df.iloc[:, start_col:start_col + 3] 
    #drop specified markers
    cols_to_drop = []
    for name in markers_to_drop:
        if name in marker_dict:
            sub_df = marker_dict[name]
            cols_to_drop += list(sub_df.columns)
    tracking_df = tracking_df.drop(columns=cols_to_drop)
    filtered_marker_names = [m for m in marker_names if m not in markers_to_drop]
    final_marker_names = ['Frame#', 'Time'] + filtered_marker_names
    header[3] = '\t'.join(final_marker_names) + '\n'  
    # Reassign headers after dropping columns
    new_headers = []
    num_markers_remaining = tracking_df.shape[1] // 3
    for i in range(1, num_markers_remaining + 1):
        new_headers.extend([f'X{i}', f'Y{i}', f'Z{i}'])
    tracking_df.columns = new_headers
    #adjust header to reflect new number of markers
    parts = header[2].strip().split()
    parts[3] = str(num_markers_remaining)  # Update NumMarkers
    header[2] = '\t'.join(parts) + '\n'
    #Define Rotation
    angle = np.radians(-90)
    R = np.array([
        [1, 0, 0],
        [0, np.cos(angle), -np.sin(angle)],
        [0, np.sin(angle),  np.cos(angle)]
    ])
    marker_ids = sorted(set(int(col[1:]) for col in tracking_df.columns if col.startswith('X')))
    for idx in marker_ids:
        try:
            coords = tracking_df[[f'X{idx}', f'Y{idx}', f'Z{idx}']].astype(float).values
            rotated = coords @ R.T
            tracking_df[f'X{idx}'] = rotated[:, 0] 
            tracking_df[f'Y{idx}'] = rotated[:, 1]
            tracking_df[f'Z{idx}'] = rotated[:, 2]
        except KeyError:
            continue
    #convert marker positions to meters
    tracking_df[tracking_df.columns] = tracking_df[tracking_df.columns].astype(float) / 1000
    tracking_df = tracking_df.round(5)
    #recombine metadata
    df_final = pd.concat([meta_df, tracking_df], axis=1)
    #write final df to new file
    with open(output_path, 'w') as f:
        for i, line in enumerate(header):
            if i == 4:
                continue
            f.write(line)
        df_final.to_csv(f, sep='\t', index=False, lineterminator='\n')
    #return dataframe of heel marker x coords
    return heel_df

def process_grf(input_path: str):
    """
    Transforms raw ground reaction force by adding X and Y ground torques and applying a rotation to force, torque and center of pressure data. Also converts center of pressure data from mm to m.

    COP and torque are left unfiltered: detect_foot_and_stance filters them
    within each plate contact. Up to v3 they were filtered here over the whole
    trial, including the zeros between contacts.

    Parameters
    ----------
    input_path : file path to raw ground reaction force data file

    Returns
    -------
    dataframe of transformed force data
    """
    #load data from file into a header and a dataframe
    with open(input_path, 'r') as f:
        for _ in range(4):
            next(f)
        forces_df = pd.read_csv(f, sep='\t')
    #compute time column from samples (sampling rate = 2000 hz)
    samples = forces_df.iloc[:, 0].astype(float)
    forces_df.insert(0, 'time', samples / 2000.0)
    #drop samples column
    forces_df.drop(columns=forces_df.columns[1], inplace=True)
    #add 0's for x and y torques
    for i in range(1, 4):
        forces_df[f'MX{i}'] = 0.0
        forces_df[f'MY{i}'] = 0.0
        if f'MZ{i}' not in forces_df.columns:
            forces_df[f'MZ{i}'] = 0.0
    #define rotation
    angle = np.radians(-90)
    R = np.array([
        [1, 0, 0],
        [0, np.cos(angle), -np.sin(angle)],
        [0, np.sin(angle),  np.cos(angle)]
    ])
    #apply rotation and scaling (point data mm to m)
    for i in range(1, 4):
        F = forces_df[[f'FX{i}', f'FY{i}', f'FZ{i}']].astype(float).values
        forces_df[[f'FX{i}', f'FY{i}', f'FZ{i}']] = F @ R.T
        P = forces_df[[f'X{i}', f'Y{i}', f'Z{i}']].astype(float).values
        P = (P @ R.T) / 1000.0
        forces_df[[f'X{i}', f'Y{i}', f'Z{i}']] = P
        T = forces_df[[f'MX{i}', f'MY{i}', f'MZ{i}']].astype(float).values
        forces_df[[f'MX{i}', f'MY{i}', f'MZ{i}']] = (T @ R.T) / 1000
    #ensure time col is furthest to the left
    final_cols = ['time'] + [c for c in forces_df.columns if c != 'time']
    return forces_df[final_cols]

def preprocess_trc_grf(trc_ip: str, 
                       trc_op: str, 
                       markers_to_drop: list,  
                       grf_ip: str, 
                       grf_op: str, 
                       grf_pickle_path: str):
    """
    Function that calls file preprocessing and center of pressure detection functions. Writes transformed and re-formatted ground reation force data to a .mot file

    Parameters
    ----------
    trc_ip : file path to raw tracking data file
    trc_op : file path for transformed tracking data to be written 
    grf_ip : file path to raw ground reaction force data file
    grf_op : file path for transforemd force data to be written

    Returns
    -------
    Dictionary containing start and end times of stance segments \n
    Also writes a new .mot file for the transformed force data after it is reformatted into L/R rather than plates 1-3
    """
    #parse output name for trial name
    trial_name = os.path.basename(trc_op).replace('_transformed.trc', '')
    #load data into dataframes
    heel_df = process_hjc_trc(trc_ip, trc_op, markers_to_drop)
    grf_df = process_grf(grf_ip)
    #call stance detection function
    final_grf_df, stance_segs = detect_foot_and_stance(heel_df, grf_df, 1, trial_name, grf_pickle_path)
    #write finalized grf data to .mot file with proper header
    mot_header_lines = [
        f"{grf_op.split('/')[-1]}",  
        "version=1",
        f"nRows={len(final_grf_df)}",
        f"nColumns={final_grf_df.shape[1]}",
        "inDegrees=yes",
        "endheader\n"
    ]
    #write data to .mot file
    with open(grf_op, 'w') as f:
        for line in mot_header_lines:
            f.write(line + '\n')
        final_grf_df.to_csv(f, sep='\t', index=False, lineterminator='\n')
    return stance_segs
