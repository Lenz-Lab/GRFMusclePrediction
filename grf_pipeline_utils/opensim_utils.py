import gc
import os
import re

import numpy as np
import opensim as osim
import pandas as pd

from .data_utils import (
    _read_opensim_table,
    _read_trc,
    match_runs_to_trials,
    trc_zero_gaps_to_nan,
    write_opensim_table,
)
from .signal_processing import filter_id, filter_ik


def scale_generic(root_dir: str, mass: float, static_pose_filename: str, scaling_dir: str):
    dir = root_dir
    os.chdir(dir)
    subject_id = os.path.basename(static_pose_filename).split('_walk_static')[0]
    #scale generic model
    setup = 'generic_scale_setup.xml'
    scale_tool = osim.ScaleTool(setup)
    scale_tool.setSubjectMass(mass)
    scale_tool.setName(f'{subject_id}_scaled')
    #set the path to the generic model
    model_maker = scale_tool.getGenericModelMaker()
    model_maker.setModelFileName('Models/RajagopalModified_generic.osim')
    #model_maker.setMarkerSetFileName()
    #set marker file for model scaler
    model_scaler = scale_tool.getModelScaler()
    model_scaler.setMarkerFileName(static_pose_filename)
    #access marker placer object and set inputs
    marker_placer = scale_tool.getMarkerPlacer()
    marker_placer.setStaticPoseFileName(static_pose_filename)
    marker_placer.setOutputModelFileName(os.path.join(scaling_dir, f'{subject_id}_scaled.osim'))
    scale_tool.run()
    del scale_tool
    gc.collect()

def inverse_kinmatics(root_dir: str, tracking_data_filepath: str, model: osim.Model,
                      ik_raw_dir: str, ik_filtered_dir: str, setup_dir: str,
                      marker_errors_dir: str = None, disabled_markers=()):
    """
    IK over the whole marker file. (The generic setup's time_range stops at
    2.9 s; up to v4 that cut 118 Silder trials short, and ID/SO with them.)

    disabled_markers: IK marker tasks switched off for this trial, e.g. a
    cluster that moved after the static trial (find_offset_clusters).
    marker_errors_dir: also write {trial}_marker_errors.sto there -- the
    per-frame distance (m) between each tracked marker and its model marker.
    Returns the tracked marker names.
    """
    os.chdir(root_dir)
    for d in (ik_raw_dir, ik_filtered_dir) + ((marker_errors_dir,) if marker_errors_dir else ()):
        os.makedirs(d, exist_ok=True)
    subj_trial_speed = os.path.basename(tracking_data_filepath).replace('_transformed.trc', '')
    time, measured = _read_trc(tracking_data_filepath)

    ik_tool = osim.InverseKinematicsTool(os.path.join(setup_dir, 'generic_ik_setup.xml'))
    ik_tool.setName(subj_trial_speed)
    ik_tool.setModel(model)
    ik_tool.setStartTime(float(time[0]))
    ik_tool.setEndTime(float(time[-1]))
    tasks = ik_tool.getIKTaskSet()
    for name in disabled_markers:
        tasks.get(name).setApply(False)
    tracked = [tasks.get(i).getName() for i in range(tasks.getSize())
               if tasks.get(i).getApply() and tasks.get(i).getWeight() > 0
               and osim.IKMarkerTask.safeDownCast(tasks.get(i)) is not None]
    # gaps exported as (0, 0, 0) would be fitted as markers at the lab origin
    clean_trc = os.path.join(ik_raw_dir, f'{subj_trial_speed}_ik_input.trc')
    if trc_zero_gaps_to_nan(tracking_data_filepath, clean_trc, markers=tracked):
        ik_tool.setMarkerDataFileName(clean_trc)
    else:
        ik_tool.setMarkerDataFileName(tracking_data_filepath)
    ik_tool.set_report_marker_locations(marker_errors_dir is not None)
    if marker_errors_dir is not None:
        ik_tool.setResultsDir(marker_errors_dir)
    ik_tool.setOutputMotionFileName(os.path.join(ik_raw_dir, f'{subj_trial_speed}_ik.mot'))
    ik_tool.run()

    filter_ik(
        os.path.join(ik_raw_dir, f'{subj_trial_speed}_ik.mot'),
        os.path.join(ik_filtered_dir, f'{subj_trial_speed}_ik_filtered.mot')
    )
    if marker_errors_dir is not None:
        loc_path = os.path.join(marker_errors_dir,
                                f'{subj_trial_speed}_ik_model_marker_locations.sto')
        loc = _read_opensim_table(loc_path)
        # a task whose marker isn't in both the model and the file is skipped by IK
        tracked = [n for n in tracked if f'{n}_tx' in loc and n in measured]
        errors = {'time': loc['time'].to_numpy()}
        for name in tracked:
            model_xyz = loc[[f'{name}_tx', f'{name}_ty', f'{name}_tz']].to_numpy()
            meas_xyz = np.column_stack([np.interp(errors['time'], time, measured[name][:, k])
                                        for k in range(3)])
            errors[name] = np.linalg.norm(model_xyz - meas_xyz, axis=1)
        errors_path = os.path.join(marker_errors_dir, f'{subj_trial_speed}_marker_errors.sto')
        write_opensim_table(errors_path, pd.DataFrame(errors), name='marker_errors',
                            comment='distance (m) between each tracked marker and its model marker'
                                    + (f'; disabled: {",".join(disabled_markers)}'
                                       if disabled_markers else ''))
        os.remove(loc_path)
        # OpenSim's own summary (total squared error / RMS / max per frame) is
        # derivable from the table above
        opensim_summary = os.path.join(marker_errors_dir,
                                       f'{subj_trial_speed}_ik_marker_errors.sto')
        if os.path.exists(opensim_summary):
            os.remove(opensim_summary)
    del ik_tool
    gc.collect()
    return tracked

def inverse_dynamics(root_dir: str, force_data_filepath: str, tracking_data_filepath: str,
                     model: osim.Model, loads_dir: str, id_raw_dir: str,
                     id_filtered_dir: str, setup_dir: str, ik_filtered_dir: str = None):
    # ik_filtered_dir: folder of {trial}_ik_filtered.mot. Defaults to id_raw_dir
    # with 'ID/raw' -> 'IK/filtered', which only holds when ID and IK share a
    # results root (v1-v3); v4 writes ID to its own folder but reuses v1 IK.
    os.chdir(root_dir)
    for d in (loads_dir, id_raw_dir, id_filtered_dir):
        os.makedirs(d, exist_ok=True)
    subj_trial_speed = os.path.basename(tracking_data_filepath).replace('_transformed.trc', '')
    
    loads = osim.ExternalLoads(os.path.join(setup_dir, 'generic_externalLoads.xml'), True)
    loads.setDataFileName(force_data_filepath)
    loads_path = os.path.join(loads_dir, f'{subj_trial_speed}_externalLoads.xml')
    loads.printToXML(loads_path)
    
    id_tool = osim.InverseDynamicsTool(os.path.join(setup_dir, 'generic_id_setup.xml'))
    id_tool.setModel(model)
    id_tool.setExternalLoadsFileName(loads_path)
    if ik_filtered_dir is None:
        ik_filtered_dir = id_raw_dir.replace('ID/raw', 'IK/filtered')
    ik_file = os.path.join(ik_filtered_dir, f'{subj_trial_speed}_ik_filtered.mot')
    id_tool.setCoordinatesFileName(ik_file)
    # the coordinates' full range (the generic setup's time_range stops at 3 s)
    ik_time = _read_opensim_table(ik_file)['time']
    id_tool.setStartTime(float(ik_time.iloc[0]))
    id_tool.setEndTime(float(ik_time.iloc[-1]))
    id_tool.set_results_directory(id_raw_dir)
    id_tool.setOutputGenForceFileName(f'{subj_trial_speed}_id.mot')
    id_tool.run()
    
    filter_id(
        os.path.join(id_raw_dir, f'{subj_trial_speed}_id.mot'),
        os.path.join(id_filtered_dir, f'{subj_trial_speed}_id_filtered.mot')
    )
    del id_tool
    gc.collect()

def split_scaling_subject_logs(raw_text):
    """
    Split a combined OpenSim scaling output into per-subject text blocks.
    Returns a dict: {subject_name: [list of lines]}
    """
    subject_blocks = {}
    current_subject = None
    current_lines = []

    for line in raw_text.splitlines():
        match = re.search(r'\[info\]\s*Processing subject\s+(\w+)_scaled', line)
        if match:
            # Save the previous subject’s lines if we were collecting one
            if current_subject and current_lines:
                subject_blocks[current_subject] = current_lines
            # Start a new subject
            current_subject = match.group(1)
            current_lines = []
        elif current_subject:
            current_lines.append(line)

    # Save last one
    if current_subject and current_lines:
        subject_blocks[current_subject] = current_lines

    return subject_blocks


def parse_scaling_block(lines):
    """
    Parse a single subject's scaling output block into structured info.
    """
    info = {
        "marker_file": None,
        "scaling_factors": {},
        "missing_markers": [],
        "unused_measurements": [],
        "marker_error_rms": None,
        "marker_error_max": None,
        "marker_error_max_marker": None
    }

    current_measurement = None
    for line in lines:
        # Marker file
        if "Loaded marker file" in line:
            match = re.search(r'(/Users[^\s]+\.trc)', line)
            if match:
                info["marker_file"] = match.group(1)

        # Measurement name
        if "[info] Measurement" in line:
            current_measurement = re.search(r"'(.+)'", line).group(1)

        # Scale factor
        elif "overall scale factor" in line:
            factor = float(re.search(r'=\s*([0-9.]+)', line).group(1))
            if current_measurement:
                info["scaling_factors"][current_measurement] = factor

        # Missing marker warnings
        elif "Marker" in line and "not found" in line:
            marker = re.search(r"Marker ([^ ]+) ", line)
            if marker:
                info["missing_markers"].append(marker.group(1))

        # Unused measurements
        elif "measurement not used" in line:
            meas = re.search(r"'([^']+)'", line)
            if meas:
                info["unused_measurements"].append(meas.group(1))

        # Marker error summary
        elif "marker error: RMS" in line:
            rms = re.search(r'RMS = ([0-9.]+)', line)
            max_ = re.search(r'max = ([0-9.]+)', line)
            matches = re.findall(r'\(([^)]+)\)', line)
            marker = matches[-1] if matches else None
            if rms and max_:
                info["marker_error_rms"] = float(rms.group(1))
                info["marker_error_max"] = float(max_.group(1))
                info["marker_error_max_marker"] = marker if marker else None

    return info


def parse_combined_scaling_output(file_path):
    """
    Main function to parse a full multi-subject OpenSim scaling output.
    Returns dict of subject_name → parsed info.
    """
    try:
        with open(file_path, 'r') as file:
            text = file.read()
            print('Read scaling log')
    except FileNotFoundError:
        print(f'Error: the file {file_path} does not exist')
    except Exception as e:
        print(f'An error has occured: {e}')

    subjects = split_scaling_subject_logs(text)
    all_results = {}

    for subj, lines in subjects.items():
        all_results[subj] = parse_scaling_block(lines)

    return all_results


def parse_ik_block(block):
    """Extract metrics from one IK tool run."""
    data = {
        "subject": None,
        "model": None,
        "frames": 0,
        "mean_rms": None,
        "std_rms": None,
        "max_rms": None,
        "mean_max": None,
        "std_max": None,
        "max_marker_error": None,
        "max_marker_name": None,
        "completion_time_s": None,
    }

    # Try to find the last model name before Running tool
    model_match = re.search(r"MODEL:\s*(\S+)", block)
    if model_match:
        data["model"] = model_match.group(1)
        # 'OA1_scaled' -> 'OA1', 'Y14_scaled' -> 'Y14'
        data["subject"] = data["model"].split("_")[0]

    # Extract all frame errors
    frame_lines = re.findall(
        r"\[info\]\s*Frame\s+\d+.*?RMS\s*=\s*([0-9.]+).*?max\s*=\s*([0-9.]+)\s*\(([^)]+)\)",
        block
    )
    if frame_lines:
        rms_vals = np.array([float(f[0]) for f in frame_lines])
        max_vals = np.array([float(f[1]) for f in frame_lines])

        data["frames"] = len(frame_lines)
        data["mean_rms"] = np.mean(rms_vals)
        data["std_rms"] = np.std(rms_vals)
        data["max_rms"] = np.max(rms_vals)
        data["mean_max"] = np.mean(max_vals)
        data["std_max"] = np.std(max_vals)
        data["max_marker_error"] = np.max(max_vals)

    # Completion info
    completion = re.search(
        r"\[info\]\s*InverseKinematicsTool completed\s+(\d+)\s+frames\s+in\s+([0-9.]+)\s+second",
        block
    )
    if completion:
        data["frames"] = int(completion.group(1))
        data["completion_time_s"] = float(completion.group(2))

    return data


def parse_full_ik_log(file_path, trial_names):
    try:
        with open(file_path, 'r') as file:
            text = file.read()
            print('Read inverse kinematics log')
    except FileNotFoundError:
        print(f'Error: the file {file_path} does not exist')
    except Exception as e:
        print(f'An error has occured: {e}')
    pattern = (
        r"(MODEL:\s*\S+[\s\S]*?InverseKinematicsTool completed\s+\d+\s+frames\s+in\s+[0-9.]+\s+second\(s\)\.)" # noqa: E501
    )
    matches = re.findall(pattern, text, flags=re.S)
    parsed = [parse_ik_block(m) for m in matches]

    # The log doesn't name each run's trial: match per subject in run order, so
    # a subject missing from the log (Silder Y16) doesn't shift everyone after it.
    df = pd.DataFrame(parsed)
    df.insert(0, "trial_name", match_runs_to_trials([r["subject"] for r in parsed], trial_names))
    return df
