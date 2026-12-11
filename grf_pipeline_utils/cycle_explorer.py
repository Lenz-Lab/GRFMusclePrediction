"""
Interactive per-cycle plot for the batch-processing notebooks: every stance
cycle drawn for each signal, click a curve to highlight that cycle in every
panel and see which trial / side / stance window it came from (and, given the
rules-filter metrics, how close it sits to each threshold).

plotly + anywidget are only needed when cycle_explorer() is called, so the rest
of grf_pipeline_utils doesn't depend on them.
"""
import numpy as np

# Rules-filter metrics shown for a clicked cycle (filter_segments_by_rules'
# metrics dict), with display labels.
METRIC_LABELS = {
    'contact_pk1_rel': 'pk1', 'contact_pk2_rel': 'pk2', 'contact_mean_rel': 'mean',
    'contact_start_bw': 'start BW', 'contact_end_bw': 'end BW',
    'cap_hip_jrf_rel': 'hip cap', 'cap_knee_jrf_rel': 'knee cap',
    'cap_ankle_jrf_rel': 'ankle cap', 'cap_achilles_rel': 'achilles cap',
    'reserve_hip_flexion': 'res hip flex', 'reserve_hip_adduction': 'res hip add',
    'reserve_knee_angle': 'res knee', 'reserve_ankle_angle': 'res ankle',
    'cop_outside_foot': 'COP outside foot (m)', 'ik_marker_err': 'IK marker err (m)',
    'ankle_angle_dev': 'ankle angle dev (deg)',
}


def cycle_labels(seg_dict, seg_times):
    """
    {subject: [(trial, side, start, end), ...]} for every cycle of seg_dict, by
    walking seg_times (subject -> trial -> side -> windows) in data_to_segs'
    order. A subject whose trial-name sequence doesn't line up with seg_dict
    (e.g. data_to_segs skipped a window) gets (trial, None, None, None).
    """
    out = {}
    for subj, data in seg_dict.items():
        if not isinstance(data, dict):
            continue
        names = list(data.get('trial_name', []))
        rows = [(trial, side, float(s), float(e))
                for trial, sides in seg_times.get(subj, {}).items()
                for side, windows in sides.items() if side in ('left', 'right')
                for s, e in windows]
        if [r[0] for r in rows] != names:
            rows = [(t, None, None, None) for t in names]
        out[subj] = rows
    return out


def _cycles(seg_dict):
    """(subject, index) of every cycle, subjects in dict order."""
    return [(s, i) for s, d in seg_dict.items() if isinstance(d, dict)
            for i in range(len(next(v for k, v in d.items() if k != 'trial_name')))]


def _flatten(rows, x):
    """Stack cycles into one NaN-separated polyline (one WebGL trace per panel
    draws thousands of cycles far faster than one trace per cycle)."""
    n, t = rows.shape
    xs = np.tile(np.append(x, np.nan), n)
    ys = np.hstack([rows, np.full((n, 1), np.nan)]).ravel()
    return xs.astype(np.float32), ys.astype(np.float32)


def _rgba(color, alpha):
    color = color.lstrip('#')
    r, g, b = (int(color[i:i + 2], 16) for i in (0, 2, 4))
    return f'rgba({r},{g},{b},{alpha})'


def describe_cycle(subj, i, labels=None, dropped_reasons=None, metrics=None):
    """One-line HTML description of cycle i of subj for the explorer's info box."""
    trial, side, s, e = (labels or {}).get(subj, [(None,) * 4] * (i + 1))[i]
    parts = [f'<b>{subj}</b>', trial or f'cycle {i}']
    if side:
        parts.append(side)
    if s is not None:
        parts.append(f'stance {s:.3f}-{e:.3f} s')
    parts.append(f'cycle {i} of {subj}')
    if dropped_reasons is None:
        parts.append('<b>kept</b>')
    else:
        parts.append(f"<b style='color:#c0392b'>dropped: {', '.join(dropped_reasons)}</b>")
    html = ' &middot; '.join(parts)
    if metrics and subj in metrics:
        vals = [f'{lab} {metrics[subj][k][i]:.2f}' for k, lab in METRIC_LABELS.items()
                if k in metrics[subj] and len(metrics[subj][k]) > i]
        if vals:
            html += '<br><span style="color:#666">' + ' &middot; '.join(vals) + '</span>'
    return html


def cycle_explorer(seg_dict, keys, seg_times=None, dropped=None, metrics=None, titles=None,
                   ncols=3, panel_height=320, y_label='N/kg', color='#C97B82',
                   mean_color='#AC212E', highlight_color='#2a78d6', dropped_color='#7f7f7f'):
    """
    Every cycle of seg_dict for each signal in keys, one panel per signal.
    Click a curve to highlight that cycle in every panel and print its trial,
    side, stance window and filter status underneath.

    seg_dict  : subject-keyed segments resampled to a common length (e.g. the
                batch notebook's segs_to_filter).
    seg_times : the stance windows the segments came from (all_segs), for the
                trial / side / stance-time label.
    dropped   : [(subject, index, reasons)] from a filter. Dropped cycles are
                hidden from the mean and drawn as a separate grey layer that is
                off until you click it in the legend.
    metrics   : filter_segments_by_rules' metrics, shown for the clicked cycle.
    titles    : panel titles (default: the keys).

    Returns an ipywidgets VBox (plotly FigureWidget + info line); display it as
    a cell's last expression.
    """
    import ipywidgets as widgets
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    cycles = _cycles(seg_dict)
    reasons = {(s, i): r for s, i, r in (dropped or [])}
    kept = np.array([c not in reasons for c in cycles])
    labels = cycle_labels(seg_dict, seg_times) if seg_times is not None else None
    ncols = min(ncols, len(keys))
    nrows = int(np.ceil(len(keys) / ncols))

    # ~70 px between rows regardless of how many rows there are
    vspace = min(70 / (panel_height * nrows), 1 / (nrows - 1)) if nrows > 1 else 0
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=list(titles or keys),
                        horizontal_spacing=0.06, vertical_spacing=vspace)
    data = {}
    for p, key in enumerate(keys):
        rows = np.vstack([np.asarray(seg_dict[s][key][i], dtype=float) for s, i in cycles])
        x = np.linspace(0, 100, rows.shape[1])
        data[key] = (x, rows)
        r, c = p // ncols + 1, p % ncols + 1
        first = p == 0
        layers = (('kept cycles', kept, _rgba(color, 0.25), True),
                  ('dropped cycles', ~kept, _rgba(dropped_color, 0.5), 'legendonly'))
        for name, mask, col, vis in layers:
            xs, ys = _flatten(rows[mask], x)
            ids = np.repeat(np.flatnonzero(mask), len(x) + 1).astype(np.int32)
            # hoverinfo 'none' (not 'skip') still fires click events
            fig.add_trace(go.Scattergl(x=xs, y=ys, customdata=ids, mode='lines', name=name,
                                       line=dict(color=col, width=1), hoverinfo='none',
                                       legendgroup=name, showlegend=first, visible=vis),
                          row=r, col=c)
        # WebGL too: plotly draws gl traces above SVG ones, so an SVG mean or
        # highlight would sit underneath the cycle layer
        fig.add_trace(go.Scattergl(x=x, y=rows[kept].mean(axis=0), mode='lines',
                                   name='mean (kept)', line=dict(color=mean_color, width=3),
                                   hoverinfo='skip', legendgroup='mean', showlegend=first),
                      row=r, col=c)
        fig.add_trace(go.Scattergl(x=[], y=[], mode='lines', name='selected cycle',
                                   line=dict(color=highlight_color, width=3),
                                   hovertemplate='%{y:.2f}<extra></extra>',
                                   legendgroup='selected', showlegend=first), row=r, col=c)
        fig.update_xaxes(title_text='% stance' if r == nrows else None, row=r, col=c)
        fig.update_yaxes(title_text=y_label if c == 1 else None, row=r, col=c)
    fig.update_layout(height=panel_height * nrows + 100, template='simple_white',
                      hovermode='closest', clickmode='event', margin=dict(t=110, b=50, l=60, r=20),
                      legend=dict(orientation='h', x=1, xanchor='right', y=0.99, yanchor='top',
                                  yref='container', itemclick='toggle'),
                      title=dict(text='Click a curve to identify its cycle', x=0.01, y=0.985,
                                 yref='container', font=dict(size=14)))

    fw = go.FigureWidget(fig)
    info = widgets.HTML('<i>Click a curve to see which trial it is. '
                        'Toggle dropped cycles in the legend.</i>')
    traces_per_panel = 4
    highlight = [fw.data[p * traces_per_panel + 3] for p in range(len(keys))]

    def select(cid):
        subj, i = cycles[cid]
        html = describe_cycle(subj, i, labels, reasons.get((subj, i)), metrics)
        with fw.batch_update():
            for key, h in zip(keys, highlight):
                x, rows = data[key]
                h.x, h.y = x, rows[cid]
            trial, side = (labels[subj][i][:2] if labels else (f'{subj} cycle {i}', None))
            fw.layout.title.text = f'Selected: {trial}' + (f' ({side})' if side else '')
        info.value = html

    def on_click(trace, points, state):
        if points.point_inds:
            cid = int(trace.customdata[points.point_inds[0]])
            if cid >= 0:
                select(cid)

    for p in range(len(keys)):
        for t in (0, 1):
            fw.data[p * traces_per_panel + t].on_click(on_click)

    box = widgets.VBox([fw, info])
    box.select = select          # programmatic selection / testing
    box.cycles = cycles
    return box
