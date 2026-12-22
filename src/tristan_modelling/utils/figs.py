import os
import itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use the non-interactive backend for generating figures
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pydmr
import pandas as pd
from scipy import stats
import dcmri as dc
from matplotlib.patches import Rectangle


from matplotlib.patches import Rectangle
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform




sym = {
    'control': 'b-',
    'drug': 'r-',
}
mark = {
    1: 'o',
    2: 'v',
    3: '^',
    4: '<',
    5: '>',
    6: 's',
    7: 'p',
    8: '*',
    9: 'x',
    10: 'd',
    11: 'X',
    12: 'o',
    13: 'v',
    14: '^',
    15: '<',
    16: '>',
    17: 's',
    18: 'p',
    19: '*',
    20: 'x',
    21: 'd',
    22: 'X',
}


def color(index: float) -> str:
    cmap = plt.get_cmap("tab20")  
    rgba_color = cmap(index)  # Get RGBA tuple
    hex_color = "#{:02x}{:02x}{:02x}".format(
        int(rgba_color[0] * 255),
        int(rgba_color[1] * 255),
        int(rgba_color[2] * 255)
    )  # Convert to hex

    return hex_color



def effect_plot_combined(file, figpath, study):
    fig, (ax0, ax1, ax2) = plt.subplots(
        1, 3, width_ratios=[2, 4, 4], figsize=(8,3)
    )
    fig.subplots_adjust(wspace=0.5)

    def _effect_box_plots_combined(study):
        pars = pydmr.read(file, study=study)['pars']
        subjects = sorted(list({k[0] for k in pars}))
        all_data = [
            [100 * pars[(s, study, 'ke_e2h')] for s in subjects],
            [100 * pars[(s, study, 'ke_h2b')] for s in subjects],
        ]

        pars = ['ke_e2h', 'ke_h2b']

        linewidth = 1.0
        fontsize=10
        for axis in ['top','bottom','left','right']:
            ax0.spines[axis].set_linewidth(linewidth)

        # box plot
        boxprops = dict(linestyle='-', linewidth=linewidth, color='black')
        medianprops = dict(linestyle='-', linewidth=linewidth, color='black')
        whiskerprops = dict(linestyle='-', linewidth=linewidth, color='black')
        capprops = dict(linestyle='-', linewidth=linewidth, color='black')
        flierprops = dict(marker='o', markerfacecolor='white', markersize=6,
                    markeredgecolor='black', markeredgewidth=linewidth)
        bplot = ax0.boxplot(
            all_data,
            whis = [2.5,97.5],
            capprops=capprops,
            flierprops=flierprops,
            whiskerprops=whiskerprops,
            medianprops=medianprops,
            boxprops=boxprops,
            widths=0.3,
            vert=True,  # vertical box alignment
            patch_artist=True,  # fill with color
            tick_labels=pars # will be used to label x-ticks
        )  
        ax0.set_xticklabels(labels=pars, fontsize=fontsize)
        #ax0.set_yticklabels(labels=ax0.get_yticklabels(), fontsize=fontsize)
        ax0.tick_params(axis='y', labelsize=fontsize)

        # fill with colors
        for patch in bplot['boxes']:
            patch.set_facecolor('lightsteelblue')

        # adding horizontal grid line
        ax0.yaxis.grid(True)
        ax0.set_ylabel('Relative effect size (%)', fontsize=fontsize)

    def _line_plots_combined(study):
        ylim = [60,6]
        data = pydmr.read(file, study=study)
        pars = data['pars']
        sdev = data['sdev']
        subjects = sorted(list({k[0] for k in pars}))
        study = list({k[1] for k in pars})[0]

        fontsize=10
        markersize=6
        ax1.set_title('Hepatocellular uptake rate', fontsize=fontsize, pad=10)
        ax1.set_ylabel('k_e2h (mL/min/100mL)', fontsize=fontsize)
        ax1.set_ylim(0, ylim[0])
        ax1.tick_params(axis='x', labelsize=fontsize)
        ax1.tick_params(axis='y', labelsize=fontsize)
        ax2.set_title('Biliary excretion rate', fontsize=fontsize, pad=10)
        ax2.set_ylabel('k_h2b (mL/min/100mL)', fontsize=fontsize)
        ax2.set_ylim(0, ylim[1])
        ax2.tick_params(axis='x', labelsize=fontsize)
        ax2.tick_params(axis='y', labelsize=fontsize)
        
        for i, s in enumerate(subjects):
            x = ['control', 'treatment']
            if (s, study, 'ki_2_e2h') in pars: 
                # Effect size is based on the initial value as drugs are administered to inhibit maximally at the start
                khe = [6000 * pars[(s, study, 'k_1_e2h')], 6000 * pars[(s, study, 'ki_2_e2h')]]
            else:
                khe = [6000 * pars[(s, study, 'k_1_e2h')], 6000 * pars[(s, study, 'k_2_e2h')]]
            kbh = [6000 * pars[(s, study, 'k_1_h2b')], 6000 * pars[(s, study, 'k_2_h2b')]]
            #khe_err = [6000 * sdev[(s, study, 'k_1_e2h')], 6000 * sdev[(s, study, 'k_2_e2h')]]
            #kbh_err = [6000 * sdev[(s, study, 'k_1_h2b')], 6000 * sdev[(s, study, 'k_2_h2b')]]
            si = i/len(subjects)  

            # ax1.plot(x, khe, '-', label=s, marker=mark[int(i+1)], markersize=markersize, color=color(si))
            # ax2.plot(x, kbh, '-', label=s, marker=mark[int(i+1)], markersize=markersize, color=color(si))

            ax1.plot(
                x, khe,
                linestyle='-',
                marker=mark[int(i+1)],
                markersize=markersize,
                color=color(si),
                label=s,
            )
            ax2.plot(
                x, kbh,
                linestyle='-',
                marker=mark[int(i+1)],
                markersize=markersize,
                color=color(si),
                label=s,
            )


        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)

    _effect_box_plots_combined(study)
    _line_plots_combined(study)

    file = os.path.join(figpath, '_effect_plot.png')
    os.makedirs(figpath, exist_ok=True)
    plt.savefig(fname=file, bbox_inches='tight')
    plt.close()




def diurnal_k_combined(datafile, output_file, figpath, study, ylim=[60,60]):
    fontsize=10
    titlesize=12
    markersize=6
    fig, (ax1, ax2) = plt.subplots(1,2,figsize=(8,4))
    fig.subplots_adjust(
        left=0.1,
        right=0.9,
        bottom=0.15,
        top = 0.88, 
        wspace=0.3,
        )
    ax = {
        '1_e2h': ax1,
        '2_e2h': ax2,
    }
    ax1.set_title('Control', fontsize=titlesize)
    ax1.set_xlabel('Time of day (hrs)', fontsize=fontsize)
    ax1.set_ylabel('k_e2h (mL/min/100mL)', fontsize=fontsize)
    ax1.set_ylim(0, ylim[0])
    ax1.tick_params(axis='x', labelsize=fontsize)
    ax1.tick_params(axis='y', labelsize=fontsize)
    ax2.set_title('Treatment', fontsize=titlesize)
    ax2.set_xlabel('Time of day (hrs)', fontsize=fontsize)
    ax2.set_ylabel('k_e2h (mL/min/100mL)', fontsize=fontsize)
    ax2.set_ylim(0, ylim[1])
    ax2.tick_params(axis='x', labelsize=fontsize)
    ax2.tick_params(axis='y', labelsize=fontsize)

    # Create line plots
    data = pydmr.read(datafile, format='nest', study=study)
    pars = pydmr.read(output_file, study=study)['pars']
    subjects = sorted(list({k[0] for k in pars}))
    for i, s in enumerate(subjects):

        # Simulated duration for the subject
        rois = data['rois'][s]
        time_2_control = rois['control']['time_2'] - rois['control']['time_1'][0]
        time_2_drug = rois['drug']['time_2'] - rois['drug']['time_1'][0]
        tmax = [max(time_2_control), max(time_2_drug)]

        for visit in ['1', '2']:

            # Acquistion times for the visit
            t0 = rois['control']['time_1'][0] if visit=='1' else rois['drug']['time_1'][0]
            tm = tmax[0] if visit=='1' else tmax[1]
            t = np.arange(t0, t0 + tm, 1)

            # Skip if constant (one scan protocol)
            if (s, study, f'ki_{visit}_e2h') not in pars:
                return
            
            # khe
            # Interpolate parameters on acquisition time
            ki_e2h = pars[(s, study, f'ki_{visit}_e2h')]
            kf_e2h = pars[(s, study, f'kf_{visit}_e2h')]
            khe = np.interp(t, [t[0], t[-1]], [ki_e2h, kf_e2h])              

            # Plot parameters
            si = i/len(subjects)
            ax[f"{visit}_e2h"].plot(
                t / 3600, khe * 6000, '-', 
                label=s,
                markersize=markersize, color=color(si),
            )
                
    ax['2_e2h'].legend()

    plot_file = os.path.join(figpath, '_diurnal_function.png')
    os.makedirs(figpath, exist_ok=True)
    plt.savefig(fname=plot_file)
    plt.close()

def diurnal_k_all_drugs(human_csv, dir_output, figpath):
    """Diurnal k_e2h for three drugs, transposed (top: control, bottom: treatment).

    ylim_treatment : dict, drug -> upper y-limit of the treatment panel,
        e.g. {'Rifampicin': 3, 'Cyclosporine': 30, 'Metformin': 60}.
        Drugs not in the dict use ylim_control.
    """
    ylim_control = 60
    ylim_treatment = {'Rifampicin': 3, 'Cyclosporine': 30, 'Metformin': 60}

    groups = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Cyclosporine': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    drug_names = list(groups.keys())
    ncols = len(drug_names)

    fontsize = 10
    titlesize = 12
    markersize = 6

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    fig, axes = plt.subplots(2, ncols, figsize=(4.2 * ncols, 7.2), squeeze=False)
    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.10,
        top=0.92,
        wspace=0.28,
        hspace=0.38,
    )

    visit_meta = [
        (0, '1', 'Control', lambda drug: ylim_control),
        (1, '2', 'Treatment', lambda drug: ylim_treatment.get(drug, ylim_control)),
    ]

    for c, drug in enumerate(drug_names):
        study = groups[drug]
        human = human_all.xs(study, level='study')
        rois_all = pydmr.read(dc.fetch(study), format='nest')['rois']

        diffs = {'1': [], '2': []}   # kf - ki (plotted units)
        rates = {'1': [], '2': []}   # (kf - ki) / duration, per hour

        # Configure top (Control) and bottom (Treatment) axes for this drug
        ax_by_visit = {}
        for r, visit, name, lim_fn in visit_meta:
            a = axes[r, c]
            ax_by_visit[visit] = a
            a.set_title(f'{drug} - {name}', fontsize=titlesize)
            a.set_xlabel('Time of day (hrs)', fontsize=fontsize)
            if c == 0:
                a.set_ylabel('k_e2h (mL/min/100mL)', fontsize=fontsize)
            a.set_ylim(0, lim_fn(drug))
            a.tick_params(axis='x', labelsize=fontsize)
            a.tick_params(axis='y', labelsize=fontsize)

        subjects = sorted(s for s in human.index if s in rois_all)
        for i, s in enumerate(subjects):
            # Skip subjects without time-varying parameters (one scan protocol)
            cols = [f'{p}_{v}_e2h' for p in ('ki', 'kf') for v in ('1', '2')]
            if human.loc[s, cols].isna().any():
                continue

            # Simulated duration for the subject
            rois = rois_all[s]
            time_2_control = rois['control']['time_2'] - rois['control']['time_1'][0]
            time_2_drug = rois['drug']['time_2'] - rois['drug']['time_1'][0]
            tmax = [max(time_2_control), max(time_2_drug)]

            for visit in ('1', '2'):
                t0 = rois['control']['time_1'][0] if visit == '1' else rois['drug']['time_1'][0]
                tm = tmax[0] if visit == '1' else tmax[1]
                t = np.arange(t0, t0 + tm, 1)

                ki_e2h = human.loc[s, f'ki_{visit}_e2h']
                kf_e2h = human.loc[s, f'kf_{visit}_e2h']
                khe = np.interp(t, [t[0], t[-1]], [ki_e2h, kf_e2h])

                dk = 6000 * (kf_e2h - ki_e2h)
                hours = (t[-1] - t[0]) / 3600
                diffs[visit].append(dk)
                rates[visit].append(dk / hours)

                si = i / len(subjects)
                ax_by_visit[visit].plot(
                    t / 3600,
                    khe * 6000,
                    '-',
                    label=s,
                    marker='o',
                    markevery=[0, len(t) - 1],
                    markersize=markersize,
                    color=color(si),
                )

        # Rate of change and p-value for the mean change (kf - ki)
        for visit in ('1', '2'):
            d = np.array(diffs[visit], dtype=float)
            rt = np.array(rates[visit], dtype=float)
            ok = ~np.isnan(d) & ~np.isnan(rt)
            d, rt = d[ok], rt[ok]
            if len(d) < 2:
                continue
            p = stats.ttest_1samp(d, 0).pvalue
            ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
            se = rt.std(ddof=1) / np.sqrt(len(rt))
            rtxt = f'{rt.mean():.2f} ({1.96 * se:.2f}) mL/min/100cm3/hr'
            a = ax_by_visit[visit]
            a.text(
                0.04,
                0.96,
                f'{rtxt}\n{ptxt}',
                transform=a.transAxes,
                ha='left',
                va='top',
                fontsize=8,
            )

    plot_file = os.path.join(dir_output, figpath)
    os.makedirs(dir_output, exist_ok=True)
    plt.savefig(fname=plot_file, bbox_inches='tight')
    plt.close()

def _diurnal_k_all_drugs(human_csv, dir_output, figpath):
    """Diurnal k_e2h for three drugs, one row per drug (control | treatment).

    ylim_treatment : dict, drug -> upper y-limit of the treatment panel,
        e.g. {'Rifampicin': 60, 'Ciclosporin': 40, 'Metformin': 30}.
        Drugs not in the dict use ylim_control.
    """
    ylim_control=60
    ylim_treatment = {'Rifampicin': 3, 'Ciclosporin': 30, 'Metformin': 60}
    
    groups = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Cyclosporine': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    fontsize = 10
    titlesize = 12
    markersize = 6
    nrows = len(groups)

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    fig, axes = plt.subplots(nrows, 2, figsize=(8, 3.8 * nrows), squeeze=False)
    fig.subplots_adjust(
        left=0.1,
        right=0.9,
        bottom=0.15 / nrows * 1.5,
        top=1 - 0.12 / nrows * 1.5,
        wspace=0.3,
        hspace=0.45,
    )

    for r, (drug, study) in enumerate(groups.items()):
        ax = {'1_e2h': axes[r, 0], '2_e2h': axes[r, 1]}

        # Panel formatting
        for visit, name, lim in [
            ('1', 'Control', ylim_control),
            ('2', 'Treatment', ylim_treatment.get(drug, ylim_control)),
        ]:
            a = ax[f'{visit}_e2h']
            a.set_title(f'{drug} - {name}', fontsize=titlesize)
            a.set_xlabel('Time of day (hrs)', fontsize=fontsize)
            a.set_ylabel('k_e2h (mL/min/100mL)', fontsize=fontsize)
            a.set_ylim(0, lim)
            a.tick_params(axis='x', labelsize=fontsize)
            a.tick_params(axis='y', labelsize=fontsize)

        # Parameters from the csv; acquisition times from the dmr file
        human = human_all.xs(study, level='study')
        rois_all = pydmr.read(dc.fetch(study), format='nest')['rois']

        diffs = {'1': [], '2': []}   # kf - ki (plotted units)
        rates = {'1': [], '2': []}   # (kf - ki) / duration, per hour

        subjects = sorted(s for s in human.index if s in rois_all)
        for i, s in enumerate(subjects):

            # Skip subjects without time-varying parameters (one scan protocol)
            cols = [f'{p}_{v}_e2h' for p in ('ki', 'kf') for v in ('1', '2')]
            if human.loc[s, cols].isna().any():
                continue

            # Simulated duration for the subject
            rois = rois_all[s]
            time_2_control = rois['control']['time_2'] - rois['control']['time_1'][0]
            time_2_drug = rois['drug']['time_2'] - rois['drug']['time_1'][0]
            tmax = [max(time_2_control), max(time_2_drug)]

            for visit in ['1', '2']:

                # Acquisition times for the visit
                t0 = rois['control']['time_1'][0] if visit == '1' else rois['drug']['time_1'][0]
                tm = tmax[0] if visit == '1' else tmax[1]
                t = np.arange(t0, t0 + tm, 1)

                # Interpolate parameters on acquisition time
                ki_e2h = human.loc[s, f'ki_{visit}_e2h']
                kf_e2h = human.loc[s, f'kf_{visit}_e2h']
                khe = np.interp(t, [t[0], t[-1]], [ki_e2h, kf_e2h])

                dk = 6000 * (kf_e2h - ki_e2h)
                hours = (t[-1] - t[0]) / 3600
                diffs[visit].append(dk)
                rates[visit].append(dk / hours)

                # Plot parameters
                si = i / len(subjects)
                ax[f"{visit}_e2h"].plot(
                    t / 3600, khe * 6000, '-',
                    label=s,
                    marker='o', markevery=[0, len(t) - 1],
                    markersize=markersize, color=color(si),
                )

        # Rate of change and p-value for the mean change (kf - ki)
        for visit in ['1', '2']:
            d = np.array(diffs[visit], dtype=float)
            rt = np.array(rates[visit], dtype=float)
            ok = ~np.isnan(d) & ~np.isnan(rt)
            d, rt = d[ok], rt[ok]
            if len(d) < 2:
                continue
            p = stats.ttest_1samp(d, 0).pvalue
            ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
            se = rt.std(ddof=1) / np.sqrt(len(rt))
            rtxt = f'{rt.mean():.2f} ({1.96 * se:.2f}) mL/min/100cm3/hr'
            a = ax[f'{visit}_e2h']
            a.text(0.04, 0.96, f'{rtxt}\n{ptxt}', transform=a.transAxes,
                   ha='left', va='top', fontsize=8)


    plot_file = os.path.join(dir_output, figpath)
    os.makedirs(dir_output, exist_ok=True)
    plt.savefig(fname=plot_file)
    plt.close()

def patients_vs_controls_baseline(
    csvfile, figfile,
    ncols=3, panel_size=(3.2, 4), fontsize=10, equal_var=False,
    scale=1):

    """Compare a parameter between patients and all other studies.

    Parameters
    ----------
    csvfile : str
        CSV in wide format with index columns 'subject' and 'study'
        and one column per parameter.
    parameters : str or list of str
        Column name(s) to plot, one panel per parameter.
    figfile : str, optional
        If given, the figure is saved to this path.
    patient_study : str
        Name of the study forming the first box (default 'patients').
    ncols : int
        Maximum number of panels per row.
    """
    patient_study='tristan_humans_patients_rifampicin'
    parameters = ['k_1_e2h', 'k_1_h2b']
    scale = 6000
    ylabel = {
        'k_1_e2h': 'k_e2h (mL/min/100cm3)',
        'k_1_h2b': 'k_h2b (mL/min/100cm3)'
    }
    ylim = {
        'k_1_e2h': [0, 45],
        'k_1_h2b': [0, 6.5],
    }

    if isinstance(parameters, str):
        parameters = [parameters]

    df = pd.read_csv(csvfile)
    is_patient = df['study'] == patient_study

    n = len(parameters)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
        squeeze=False,
    )
    fig.subplots_adjust(wspace=0.4, hspace=0.35)

    for ax, par in zip(axes.flat, parameters):

        patients = df.loc[is_patient, ['subject', par]].dropna()
        others = df.loc[~is_patient, ['subject', par]].dropna()

        # Box plots of all values in each group (outliers hidden because
        # every point is drawn individually below)
        groups = [scale * patients[par], scale * others[par]]
        ax.boxplot(
            groups,
            tick_labels=['patients', 'controls'],
            widths=0.5,
            showfliers=False,
        )

        # Individual data points on top, with horizontal jitter
        rng_jit = np.random.default_rng(0)
        for x, vals in enumerate(groups, start=1):
            jitter = rng_jit.uniform(-0.12, 0.12, size=len(vals))
            ax.plot(
                x + jitter, vals, 'o',
                color='tab:blue', alpha=0.6, markersize=4,
                markeredgecolor='none', zorder=3,
            )

        # Unpaired t-test between the two groups (Welch's, unequal variances)
        if len(patients) >= 2 and len(others) >= 2:
            _, p = stats.ttest_ind(
                patients[par], others[par], equal_var=equal_var,
            )
            label = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
            # label += f' (n={len(patients)}, {len(others)})'
        else:
            label = 'p = n/a (<2 values in a group)'

        # Bracket above the boxes
        ymin, ymax = ax.get_ylim()
        rng = ymax - ymin
        y = scale * max(patients[par].max(), others[par].max()) + 0.05 * rng
        h = 0.03 * rng
        ax.plot([1, 1, 2, 2], [y, y + h, y + h, y], color='k', lw=1)
        ax.text(1.5, y + h * 1.3, label, ha='center', va='bottom',
                fontsize=fontsize)
        ax.set_ylim(ylim[par])
        ax.set_ylabel(ylabel[par], fontsize=fontsize)


    # Hide unused panels
    for ax in axes.flat[n:]:
        ax.set_visible(False)

    folder = os.path.dirname(figfile)
    os.makedirs(folder, exist_ok=True)
    fig.savefig(figfile, bbox_inches='tight')
    plt.show()
    plt.close(fig)


def patients_vs_controls_rifampicin_effect(
    csvfile, figfile,
    ncols=3, panel_size=(3.2, 4), fontsize=10, equal_var=False,
    scale=1):

    """Compare a parameter between patients and all other studies.

    Parameters
    ----------
    csvfile : str
        CSV in wide format with index columns 'subject' and 'study'
        and one column per parameter.
    parameters : str or list of str
        Column name(s) to plot, one panel per parameter.
    figfile : str, optional
        If given, the figure is saved to this path.
    patient_study : str
        Name of the study forming the first box (default 'patients').
    ncols : int
        Maximum number of panels per row.
    """
    patient_study='tristan_humans_patients_rifampicin'
    parameters = ['ke_e2h', 'ke_h2b']
    scale = 100
    ylabel = {
        'ke_e2h': 'k_e2h effect (%)',
        'ke_h2b': 'k_h2b effect (%)'
    }
    ylim = {
        'ke_e2h': [-100, 20],
        'ke_h2b': [-100, 20],
    }

    if isinstance(parameters, str):
        parameters = [parameters]

    df = pd.read_csv(csvfile)
    is_patient = df['study'] == patient_study
    is_volunteer = df['study'] == 'tristan_humans_healthy_rifampicin'

    n = len(parameters)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
        squeeze=False,
    )
    fig.subplots_adjust(wspace=0.4, hspace=0.35)

    for ax, par in zip(axes.flat, parameters):

        patients = df.loc[is_patient, ['subject', par]].dropna()
        others = df.loc[is_volunteer, ['subject', par]].dropna()

        # Box plots of all values in each group (outliers hidden because
        # every point is drawn individually below)
        groups = [scale * patients[par], scale * others[par]]
        ax.boxplot(
            groups,
            tick_labels=['patients', 'controls'],
            widths=0.5,
            showfliers=False,
        )

        # Individual data points on top, with horizontal jitter
        rng_jit = np.random.default_rng(0)
        for x, vals in enumerate(groups, start=1):
            jitter = rng_jit.uniform(-0.12, 0.12, size=len(vals))
            ax.plot(
                x + jitter, vals, 'o',
                color='tab:blue', alpha=0.6, markersize=4,
                markeredgecolor='none', zorder=3,
            )

        # Reference line at zero
        ax.axhline(0, color='gray', linestyle='--', linewidth=1, zorder=1)

        # Unpaired t-test between the two groups (Welch's, unequal variances)
        if len(patients) >= 2 and len(others) >= 2:
            _, p = stats.ttest_ind(
                patients[par], others[par], equal_var=equal_var,
            )
            label = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
            # label += f' (n={len(patients)}, {len(others)})'
        else:
            label = 'p = n/a (<2 values in a group)'

        # # Bracket above the boxes
        # ymin, ymax = ax.get_ylim()
        # rng = ymax - ymin
        # y = scale * max(patients[par].max(), others[par].max()) + 0.05 * rng
        # h = 0.03 * rng
        # ax.plot([1, 1, 2, 2], [y, y + h, y + h, y], color='k', lw=1)
        # ax.text(1.5, y + h * 1.3, label, ha='center', va='bottom',
        #         fontsize=fontsize)
        
        # ax.set_ylim(ylim[par])
        # ax.set_ylabel(ylabel[par], fontsize=fontsize)

        # Set the y-limits first so the bracket is placed inside the axes
        ax.set_ylim(ylim[par])
        ax.set_ylabel(ylabel[par], fontsize=fontsize)

        # Bracket above the boxes (patients vs controls)
        ymin, ymax = ax.get_ylim()
        rng = ymax - ymin
        y = scale * max(patients[par].max(), others[par].max()) + 0.05 * rng
        h = 0.03 * rng
        ax.plot([1, 1, 2, 2], [y, y + h, y + h, y], color='k', lw=1)
        ax.text(1.5, y + h * 1.3, label, ha='center', va='bottom',
                fontsize=fontsize)

        # One-sample t-tests: is each group different from zero?
        for x, vals in enumerate([groups[0]], start=1):
            if len(vals) >= 2:
                _, p0 = stats.ttest_1samp(vals, 0)
                lab0 = 'p < 0.001' if p0 < 0.001 else f'p = {p0:.3f}'
            else:
                lab0 = 'p = n/a'
            ax.text(
                x, 0.02, lab0, ha='center', va='bottom', fontsize=fontsize,
                transform=ax.get_xaxis_transform(),  # x in data, y in axes fraction
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=1),
            )


    # Hide unused panels
    for ax in axes.flat[n:]:
        ax.set_visible(False)

    folder = os.path.dirname(figfile)
    os.makedirs(folder, exist_ok=True)
    fig.savefig(figfile, bbox_inches='tight')
    plt.show()
    plt.close(fig)


def patients_vs_controls_rifampicin_recovery(
    csvfile, figfile,
    ncols=3, panel_size=(3.2, 4), fontsize=10, equal_var=False,
    scale=1):

    """Compare a parameter between patients and all other studies.

    Parameters
    ----------
    csvfile : str
        CSV in wide format with index columns 'subject' and 'study'
        and one column per parameter.
    parameters : str or list of str
        Column name(s) to plot, one panel per parameter.
    figfile : str, optional
        If given, the figure is saved to this path.
    patient_study : str
        Name of the study forming the first box (default 'patients').
    ncols : int
        Maximum number of panels per row.
    """
    patient_study='tristan_humans_patients_rifampicin'
    parameters = ['kc_2_e2h']
    scale = 6000
    ylabel = {
        'kc_2_e2h': 'k_e2h recovery (mL/min/100cm3)',
    }
    ylim = {
        'kc_2_e2h': [-1, 6],
    }

    if isinstance(parameters, str):
        parameters = [parameters]

    df = pd.read_csv(csvfile)
    is_patient = df['study'] == patient_study
    is_volunteer = df['study'] == 'tristan_humans_healthy_rifampicin'

    n = len(parameters)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
        squeeze=False,
    )
    fig.subplots_adjust(wspace=0.4, hspace=0.35)

    for ax, par in zip(axes.flat, parameters):

        patients = df.loc[is_patient, ['subject', par]].dropna()
        others = df.loc[is_volunteer, ['subject', par]].dropna()

        # Box plots of all values in each group (outliers hidden because
        # every point is drawn individually below)
        groups = [scale * patients[par], scale * others[par]]
        ax.boxplot(
            groups,
            tick_labels=['patients', 'controls'],
            widths=0.5,
            showfliers=False,
        )

        # Individual data points on top, with horizontal jitter
        rng_jit = np.random.default_rng(0)
        for x, vals in enumerate(groups, start=1):
            jitter = rng_jit.uniform(-0.12, 0.12, size=len(vals))
            ax.plot(
                x + jitter, vals, 'o',
                color='tab:blue', alpha=0.6, markersize=4,
                markeredgecolor='none', zorder=3,
            )

        # Reference line at zero
        ax.axhline(0, color='gray', linestyle='--', linewidth=1, zorder=1)

        # Unpaired t-test between the two groups (Welch's, unequal variances)
        if len(patients) >= 2 and len(others) >= 2:
            _, p = stats.ttest_ind(
                patients[par], others[par], equal_var=equal_var,
            )
            label = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
            # label += f' (n={len(patients)}, {len(others)})'
        else:
            label = 'p = n/a (<2 values in a group)'

        # # Bracket above the boxes
        # ymin, ymax = ax.get_ylim()
        # rng = ymax - ymin
        # y = scale * max(patients[par].max(), others[par].max()) + 0.05 * rng
        # h = 0.03 * rng
        # ax.plot([1, 1, 2, 2], [y, y + h, y + h, y], color='k', lw=1)
        # ax.text(1.5, y + h * 1.3, label, ha='center', va='bottom',
        #         fontsize=fontsize)
        
        # ax.set_ylim(ylim[par])
        # ax.set_ylabel(ylabel[par], fontsize=fontsize)

        # Set the y-limits first so the bracket is placed inside the axes
        ax.set_ylim(ylim[par])
        ax.set_ylabel(ylabel[par], fontsize=fontsize)

        # Bracket above the boxes (patients vs controls)
        ymin, ymax = ax.get_ylim()
        rng = ymax - ymin
        y = scale * max(patients[par].max(), others[par].max()) + 0.05 * rng
        h = 0.03 * rng
        ax.plot([1, 1, 2, 2], [y, y + h, y + h, y], color='k', lw=1)
        ax.text(1.5, y + h * 1.3, label, ha='center', va='bottom',
                fontsize=fontsize)

        # One-sample t-tests: is each group different from zero?
        for x, vals in enumerate([groups[0]], start=1):
            if len(vals) >= 2:
                _, p0 = stats.ttest_1samp(vals, 0)
                lab0 = 'p < 0.001' if p0 < 0.001 else f'p = {p0:.3f}'
            else:
                lab0 = 'p = n/a'
            ax.text(
                x, 0.02, lab0, ha='center', va='bottom', fontsize=fontsize,
                transform=ax.get_xaxis_transform(),  # x in data, y in axes fraction
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=1),
            )


    # Hide unused panels
    for ax in axes.flat[n:]:
        ax.set_visible(False)

    folder = os.path.dirname(figfile)
    os.makedirs(folder, exist_ok=True)
    fig.savefig(figfile, bbox_inches='tight')
    plt.show()
    plt.close(fig)



def patients_reference_effects(
    figfile, ncols=3, panel_size=(3.2, 4), fontsize=10,
    show_p=True, close=False):
    """Plot control and drug values per subject for each parameter.

    Parameters
    ----------
    figfile : str
        Path to save the figure to.
    ncols : int
        Maximum number of panels per row.
    show_p : bool
        Show the p-value of a paired t-test in each panel.
    close : bool
        Close the figure after saving (useful when generating many).
    """
    parameters = ['Alb', 'AST', 'ALT', 'ALP', 'Bil', 'INR', 'K', 'Na', 'HB']
    ylabels = {
        'Alb': 'Albumin', 
        'AST':'AST', 
        'ALT':'ALT', 
        'ALP':'ALP', 
        'Bil':'Bilirubin', 
        'INR':'INR', 
        'K':'K', 
        'Na':'Na', 
        'HB':'Hemoglobin',
    }
    ylims = {}

    file = dc.fetch('tristan_humans_patients_rifampicin')
    data = pydmr.read(file)
    info = data['data']
    data = data['pars']

    df = pd.DataFrame(
        [(s, st, p, v) for (s, st, p), v in data.items()],
        columns=['subject', 'study', 'parameter', 'value'],
    )

    # One colour and marker per subject, the same in every panel
    subjects = sorted(df['subject'].unique())
    cmap = plt.get_cmap('tab10')
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
    style = {
        s: dict(color=cmap(i % 10), marker=markers[i % len(markers)])
        for i, s in enumerate(subjects)
    }

    n = len(parameters)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
        squeeze=False,
    )
    fig.subplots_adjust(wspace=0.4, hspace=0.35)

    for ax, par in zip(axes.flat, parameters):

        sub = df[df['parameter'] == par]
        # One row per subject, one column per study (NaN where missing)
        wide = sub.pivot_table(
            index='subject', columns='study', values='value', aggfunc='mean',
        ).reindex(columns=['control', 'drug'])

        # One line per subject
        for s, row in wide.iterrows():
            ax.plot(
                [1, 2], [row['control'], row['drug']],
                '-', lw=1.8, markersize=8, markeredgecolor='white',
                markeredgewidth=0.8, label=s, **style[s],
            )

        ax.set_xticks([1, 2])
        ax.set_xticklabels(['control', 'drug'])
        ax.set_xlim(0.6, 2.4)
        ax.set_ylabel(f"{ylabels[par]} ({info[par][1]})", fontsize=fontsize)
        ax.tick_params(labelsize=fontsize)
        if par in ylims:
            ax.set_ylim(ylims[par])
        else:
            ax.margins(y=0.2)

        # Paired t-test on subjects with both control and drug values
        if show_p:
            pairs = wide.dropna()
            if len(pairs) >= 2:
                _, p = stats.ttest_rel(pairs['control'], pairs['drug'])
                label = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
            else:
                label = 'p = n/a'
            ax.text(0.5, 0.97, label, transform=ax.transAxes,
                    ha='center', va='top', fontsize=fontsize)

    # Hide unused panels
    for ax in axes.flat[n:]:
        ax.set_visible(False)

    # One shared legend to the right of the figure
    #handles, labels = axes.flat[0].get_legend_handles_labels()
    # fig.legend(handles, labels, title='Subject', fontsize=fontsize,
    #            loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False)

    folder = os.path.dirname(figfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(figfile, bbox_inches='tight')
    if close:
        plt.close(fig)
        return None
    return fig

def lineplot_variable_pairs_controlref(
    table, figfile, ncols=3, panel_size=(3.6, 4), fontsize=10,
    show_p=True, show_controls=True, close=False, equal_var=False,
):
    """Plot pairs of variables as one line per subject, with a paired t-test.

    Healthy controls (all rows not in the patient study) are shown as a box
    plot to the left of each panel, for the first variable of each pair only.

    Parameters
    ----------
    table : str or pandas.DataFrame
        Results table in wide format (a CSV path or a DataFrame). The first
        column is the subject ID, the second the study ID, and the
        remaining columns are variables.
    figfile : str
        Path to save the figure to.
    ncols : int
        Maximum number of panels per row.
    show_p : bool
        Show the p-value of a paired t-test in each panel.
    show_controls : bool
        Show the distribution of the controls as a box plot.
    close : bool
        Close the figure after saving (useful when generating many).
    """
    pairs = [['k_1_e2h', 'ki_2_e2h'], ['k_1_h2b', 'k_2_h2b']]
    study = 'tristan_humans_patients_rifampicin'
    scale = 6000
    ylabels = {
        'k_1_e2h': 'k_e2h (mL/min/100cm3)',
        'k_1_h2b': 'k_h2b (mL/min/100cm3)',
    }
    ylims = {
        'k_1_e2h': [0, 40],
        'k_1_h2b': [0, 6.5],
    }

    df_all = pd.read_csv(table) if isinstance(table, str) else table.copy()
    subject_col, study_col = df_all.columns[0], df_all.columns[1]

    # Patients (the study) and controls (everything else)
    studies = [study] if isinstance(study, str) else list(study)
    df = df_all[df_all[study_col].isin(studies)]
    df_ctrl = df_all[~df_all[study_col].isin(studies)]

    # One colour and marker per subject, the same in every panel
    subjects = sorted(df[subject_col].unique())
    cmap = plt.get_cmap('tab10')
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
    style = {
        s: dict(color=cmap(i % 10), marker=markers[i % len(markers)])
        for i, s in enumerate(subjects)
    }

    n = len(pairs)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
        squeeze=False,
    )
    fig.subplots_adjust(wspace=0.4, hspace=0.35)

    for i, (ax, (a, b)) in enumerate(zip(axes.flat, pairs)):

        # Box plot of the controls (first variable of the pair only)
        ctrl = None   
        has_ctrl = False
        if show_controls:
            # One value per control subject (averaged if several rows)
            ctrl = df_ctrl.groupby(subject_col)[a].mean().dropna() * scale
            if len(ctrl) > 0:
                has_ctrl = True
                bp = ax.boxplot(
                    ctrl.values, positions=[0], widths=0.5,
                    patch_artist=True,
                    showfliers=False,  # the dots below show every point
                    medianprops=dict(color='black', lw=1.5),
                )
                for patch in bp['boxes']:
                    patch.set_facecolor('lightgray')
                    patch.set_edgecolor('gray')
                    patch.set_alpha(0.6)
                for item in bp['whiskers'] + bp['caps']:
                    item.set_color('gray')

                # Individual control values, jittered horizontally
                rng = np.random.default_rng(0)
                x = rng.uniform(-0.12, 0.12, size=len(ctrl))
                ax.scatter(
                    x, ctrl.values, s=18, color='dimgray',
                    edgecolor='white', linewidth=0.5, alpha=0.9, zorder=3,
                )

        # One row per subject (averaged if a subject has several rows)
        wide = df.groupby(subject_col)[[a, b]].mean()

        # One line per subject
        for s, row in wide.iterrows():
            ax.plot(
                [1, 2], [scale * row[a], scale * row[b]],
                '-', lw=1.8, markersize=8, markeredgecolor='white',
                markeredgewidth=0.8, label=s, **style[s],
            )

        if has_ctrl:
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(['HC', 'PSC-pre', 'PSC-post'])
            ax.set_xlim(-0.6, 2.4)
            ax.axvline(0.5, color='lightgray', lw=0.8, ls=':')
        else:
            ax.set_xticks([1, 2])
            ax.set_xticklabels(['PSC-pre', 'PSC-post'])
            ax.set_xlim(0.6, 2.4)
        ax.tick_params(labelsize=fontsize)

        # Axis labels and limits (looked up by pair index or first variable)
        ylab = ylabels.get(i, ylabels.get(a))
        if ylab is not None:
            ax.set_ylabel(ylab, fontsize=fontsize)
        lim = ylims.get(i, ylims.get(a))
        if lim is not None:
            ax.set_ylim(lim)
        else:
            ax.margins(y=0.2)

        # Paired t-test on subjects with both values, shown just above the
        # lines between the baseline and drug points
        if show_p:
            y0, y1 = ax.get_ylim()
            span = y1 - y0
            pat_a = scale * wide[a].dropna()
            pat_b = scale * wide[b].dropna()

            # Paired t-test (baseline vs drug), just above the lines
            both = wide.dropna()
            if len(both) >= 2:
                p_pair = stats.ttest_rel(both[a], both[b]).pvalue
            else:
                p_pair = None
            top = max(pat_a.max(), pat_b.max())
            if pd.isna(top):
                top = y0
            ax.text(1.5, top + 0.02 * span, fmt_p(p_pair),
                    ha='center', va='bottom', fontsize=fontsize)
            needed = top + 0.02 * span + 0.07 * span

            # Healthy vs baseline and healthy vs drug (unpaired), shown as
            # brackets stacked above the box plot and the paired label
            if has_ctrl:
                def p_unpaired(pat):
                    if len(ctrl) < 2 or len(pat) < 2:
                        return None
                    return stats.ttest_ind(
                        ctrl, pat, equal_var=equal_var).pvalue

                base = max(needed, ctrl.max()) + 0.04 * span
                h = 0.03 * span
                _bracket(ax, 0, 1, base, h,
                         fmt_p(p_unpaired(pat_a)), fontsize)
                _bracket(ax, 0, 2, base + 0.12 * span, h,
                         fmt_p(p_unpaired(pat_b)), fontsize)
                needed = base + 0.12 * span + h + 0.08 * span

            # Make room if the fixed y-limits would clip the brackets
            if needed > y1:
                ax.set_ylim(y0, needed)

    # Hide unused panels
    for ax in axes.flat[n:]:
        ax.set_visible(False)

    folder = os.path.dirname(figfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(figfile, bbox_inches='tight')
    if close:
        plt.close(fig)
        return None
    return fig

def fmt_p(p):
    if p is None or pd.isna(p):
        return 'p = n/a'
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'


def _bracket(ax, x1, x2, y, h, text, fontsize):
    """Draw a bracket from x1 to x2 at height y with a label above it."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
            color='black', lw=1, clip_on=False)
    ax.text((x1 + x2) / 2, y + h, text, ha='center', va='bottom',
            fontsize=fontsize)

    

def lineplot_variable_pairs(
    table, figfile, ncols=3, panel_size=(3.2, 4), fontsize=10,
    show_p=True, close=False,
):
    """Plot pairs of variables as one line per subject, with a paired t-test.

    Parameters
    ----------
    table : str or pandas.DataFrame
        Results table in wide format (a CSV path or a DataFrame). The first
        column is the subject ID, the second the study ID, and the
        remaining columns are variables.
    figfile : str
        Path to save the figure to.
    ncols : int
        Maximum number of panels per row.
    show_p : bool
        Show the p-value of a paired t-test in each panel.
    close : bool
        Close the figure after saving (useful when generating many).
    """
    pairs = [['k_1_e2h', 'ki_2_e2h'], ['k_1_h2b', 'k_2_h2b']]
    study = 'tristan_humans_patients_rifampicin'
    labels = {}
    scale = 6000
    ylabels = {
        'k_1_e2h': 'k_e2h (mL/min/100cm3)',
        'k_1_h2b': 'k_h2b (mL/min/100cm3)',
    }
    ylims = {
        'k_1_e2h': [-1, 6],
    }
    ylims = {
        'k_1_e2h': [0, 10],
        'k_1_h2b': [0, 6.5],
    }

    df = pd.read_csv(table) if isinstance(table, str) else table.copy()
    subject_col, study_col = df.columns[0], df.columns[1]

    if study is not None:
        studies = [study] if isinstance(study, str) else list(study)
        df = df[df[study_col].isin(studies)]

    # One colour and marker per subject, the same in every panel
    subjects = sorted(df[subject_col].unique())
    cmap = plt.get_cmap('tab10')
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
    style = {
        s: dict(color=cmap(i % 10), marker=markers[i % len(markers)])
        for i, s in enumerate(subjects)
    }

    n = len(pairs)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
        squeeze=False,
    )
    fig.subplots_adjust(wspace=0.4, hspace=0.35)

    for i, (ax, (a, b)) in enumerate(zip(axes.flat, pairs)):

        # One row per subject (averaged if a subject has several rows)
        wide = df.groupby(subject_col)[[a, b]].mean()

        # One line per subject
        for s, row in wide.iterrows():
            ax.plot(
                [1, 2], [scale * row[a], scale * row[b]],
                '-', lw=1.8, markersize=8, markeredgecolor='white',
                markeredgewidth=0.8, label=s, **style[s],
            )

        ax.set_xticks([1, 2])
        ax.set_xticklabels(['control', 'drug'])
        ax.set_xlim(0.6, 2.4)
        ax.tick_params(labelsize=fontsize)

        # Axis labels and limits (looked up by pair index or first variable)
        ylab = ylabels.get(i, ylabels.get(a))
        if ylab is not None:
            ax.set_ylabel(ylab, fontsize=fontsize)
        lim = ylims.get(i, ylims.get(a))
        if lim is not None:
            ax.set_ylim(lim)
        else:
            ax.margins(y=0.2)

        # Paired t-test on subjects with both values
        if show_p:
            both = wide.dropna()
            if len(both) >= 2:
                _, p = stats.ttest_rel(both[a], both[b])
                label = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
            else:
                label = 'p = n/a'
            ax.text(0.5, 0.97, label, transform=ax.transAxes,
                    ha='center', va='top', fontsize=fontsize)

    # Hide unused panels
    for ax in axes.flat[n:]:
        ax.set_visible(False)

    # # One shared legend to the right of the figure
    # handles, leg_labels = axes.flat[0].get_legend_handles_labels()
    # fig.legend(handles, leg_labels, title='Subject', fontsize=fontsize,
    #            loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False)

    folder = os.path.dirname(figfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(figfile, bbox_inches='tight')
    if close:
        plt.close(fig)
        return None
    return fig



def plot_six_drugs_effects(csv_file, outputdir, filename):

    results = pd.read_csv(csv_file)
    pngfile = os.path.join(outputdir, filename)

    studies = {5: 'Asunaprevir', 10: 'Bosentan', 8: 'Cyclosporine',
            7: 'Ketoconazole', 6: 'Pioglitazone', 12: 'Rifampicin'}

    fs = 10

    clr = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown']
    fs = 10
    scale = 6000  # rate constants in mL/min/100mL
    rows = [('k_e2h', 300), ('k_h2b', 30)]   # (parameter, y-axis maximum)

    fig, ax = plt.subplots(len(rows), len(studies), figsize=(9, 8), sharey='row')
    fig.subplots_adjust(wspace=0.2, hspace=0.1)

    for col, (study, drug) in enumerate(studies.items()):
        ax[0, col].set_title(drug, fontsize=fs, pad=10)
        study_data = results[results.study == study]

        for row, (par, _) in enumerate(rows):
            # subjects x visits table for this parameter
            vals = (study_data[study_data.parameter == par]
                    .pivot(index='subject', columns='visit', values='value'))
            for subj, v in vals.iterrows():
                ax[row, col].plot(v.index, scale * v, '-o', ms=6, label=subj,
                                color=clr[int(subj[-2:]) - 1])

    # Axis formatting (y-axes are shared along each row)
    for row, (par, ymax) in enumerate(rows):
        ax[row, 0].set_ylim(0, ymax)
        ax[row, 0].set_ylabel(f'{par} (mL/min/100cm3)', fontsize=fs)
        ax[row, 0].tick_params(axis='y', labelsize=fs)
    for a in ax.flat:
        a.tick_params(labelbottom=False)

    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(pngfile, dpi=150)
    plt.close()


def plot_six_drugs_traffic_light(csv_file, outputdir, filename):
    results = pd.read_csv(csv_file)
    pngfile = os.path.join(outputdir, filename)

    studies = {5: 'Asunaprevir', 10: 'Bosentan', 8: 'Cyclosporine',
            7: 'Ketoconazole', 6: 'Pioglitazone', 12: 'Rifampicin'}

    params = ['k_e2h', 'k_h2b']

    def effect_color(mean, ci):
        """Colour by the 95% CI of the effect (in %)."""
        lower, upper = mean - ci, mean + ci
        if lower > 0:
            return 'tab:blue'      # induction: whole CI above zero
        if upper < -20:
            return 'tab:red'
        if upper < 0:
            return 'tab:orange'
        return 'tab:green'

    fs = 10

    # Set up figure
    fig, axes = plt.subplots(1, 2, figsize=(6, 5), sharey=True)
    fig.subplots_adjust(left=0.3, right=0.7, wspace=0.25)
    for ax, par in zip(axes, params):
        ax.set_title(f'{par} effect (%)', fontsize=fs, pad=10)
        ax.set_xlim(-100, 50)
        ax.grid(which='major', axis='x', linestyle='-')

    # Loop over all studies
    for study, drug in studies.items():
        study_data = results[results.study == study]

        # One pivot for both visits: columns are (visit, parameter)
        wide = study_data.pivot_table(index='subject', columns=['visit', 'parameter'],
                                    values='value')

        # Effect of the drug in % (subjects x parameters)
        effect = 100 * (wide[2] - wide[1]) / wide[1]

        # Mean effect and 95% CI on the mean
        mean = effect.mean()
        ci = 1.96 * effect.sem()

        for ax, par in zip(axes, params):
            ax.errorbar(mean[par], f"{drug} (rats)", xerr=ci[par], fmt='o',
                        color=effect_color(mean[par], ci[par]))

    # Legend (proxy handles instead of dummy out-of-range points)
    legend = [Line2D([], [], marker='o', ls='', color=c, label=label)
              for c, label in [('tab:blue', 'induction'),
                               ('tab:green', 'no effect'),
                               ('tab:orange', 'inhibition'),
                               ('tab:red', 'inhibition > 20%')]]
    axes[1].legend(handles=legend, loc='center left', bbox_to_anchor=(1, 0.5))

    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(pngfile, dpi=150)
    plt.close()



def plot_three_drugs_traffic_light(csv_file, outputdir, filename):
    results = pd.read_csv(csv_file, index_col=['subject', 'study'])
    pngfile = os.path.join(outputdir, filename)

    studies = {
        'tristan_humans_healthy_rifampicin': 'Rifampicin',
        'tristan_humans_healthy_ciclosporin': 'Cyclosporine', 
        'tristan_humans_healthy_metformin': 'Metformin',  
    }

    params = ['ke_e2h', 'ke_h2b']
    label = {'ke_e2h':'k_e2h', 'ke_h2b': 'k_h2b'}

    def effect_color(mean, ci):
        """Colour by the 95% CI of the effect (in %)."""
        lower, upper = mean - ci, mean + ci
        if lower > 0:
            return 'tab:blue'      # induction: whole CI above zero
        if upper < -20:
            return 'tab:red'
        if upper < 0:
            return 'tab:orange'
        return 'tab:green'

    fs = 10

    # Set up figure
    fig, axes = plt.subplots(1, 2, figsize=(6, 5), sharey=True)
    fig.subplots_adjust(left=0.3, right=0.7, wspace=0.25)
    for ax, par in zip(axes, params):
        ax.set_title(f'{label[par]} effect (%)', fontsize=fs, pad=10)
        ax.set_xlim(-100, 50)
        ax.grid(which='major', axis='x', linestyle='-')

    # Loop over all studies
    for study, drug in studies.items():
        # Effects per subject (subjects x parameters), given directly in the data
        effect = 100 * results.xs(study, level='study')[params]

        # Mean effect and 95% CI on the mean
        mean = effect.mean()
        ci = 1.96 * effect.sem()

        for ax, par in zip(axes, params):
            ax.errorbar(mean[par], f"{drug} (humans)", xerr=ci[par], fmt='D',
                        color=effect_color(mean[par], ci[par]))

    # Legend (proxy handles instead of dummy out-of-range points)
    legend = [Line2D([], [], marker='o', ls='', color=c, label=label)
              for c, label in [('tab:blue', 'induction'),
                               ('tab:green', 'no effect'),
                               ('tab:orange', 'inhibition'),
                               ('tab:red', 'inhibition > 20%')]]
    axes[1].legend(handles=legend, loc='center left', bbox_to_anchor=(1, 0.5))

    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(pngfile, dpi=150)
    plt.close()


def plot_traffic_light_humans_rats(human_csv, rat_csv, outputdir, filename):
    human = pd.read_csv(human_csv, index_col=['subject', 'study'])
    rat = pd.read_csv(rat_csv)
    pngfile = os.path.join(outputdir, filename)

    # Study identifiers per drug and species
    human_studies = {'Rifampicin': 'tristan_humans_healthy_rifampicin',
                     'Cyclosporine': 'tristan_humans_healthy_ciclosporin',
                     'Metformin': 'tristan_humans_healthy_metformin'}
    rat_studies = {'Asunaprevir': 5, 'Bosentan': 10, 'Cyclosporine': 8,
                   'Ketoconazole': 7, 'Pioglitazone': 6, 'Rifampicin': 12}

    # Panels from top to bottom: lists of (drug, species), one row each
    panels = [
        [('Rifampicin', 'humans'), ('Rifampicin', 'rats')],
        [('Cyclosporine', 'humans'), ('Cyclosporine', 'rats')],
        [('Metformin', 'humans'), ('Ketoconazole', 'rats'),
         ('Asunaprevir', 'rats'), ('Bosentan', 'rats'),
         ('Pioglitazone', 'rats')],
    ]
    marker = {'humans': 'D', 'rats': 'o'}

    params = ['ke_e2h', 'ke_h2b']
    label = {'ke_e2h': 'k_e2h', 'ke_h2b': 'k_h2b'}
    rat_param = {'ke_e2h': 'k_e2h', 'ke_h2b': 'k_h2b'}  # names in the rat csv

    def effect_color(mean, ci):
        """Colour by the 95% CI of the effect (in %)."""
        lower, upper = mean - ci, mean + ci
        if lower > 0:
            return 'tab:blue'      # induction: whole CI above zero
        if upper < -20:
            return 'tab:red'
        if upper < 0:
            return 'tab:orange'
        return 'tab:green'

    def human_effect(study):
        """Effects per subject in % (subjects x parameters), given directly."""
        return 100 * human.xs(study, level='study')[params]

    def rat_effect(study):
        """Effects per subject in %, computed from the two visits."""
        d = rat[rat.study == study]
        wide = d.pivot_table(index='subject', columns=['visit', 'parameter'],
                             values='value')
        eff = 100 * (wide[2] - wide[1]) / wide[1]
        return eff.rename(columns={v: k for k, v in rat_param.items()})[params]

    def get_effect(drug, species):
        if species == 'humans':
            return human_effect(human_studies[drug])
        return rat_effect(rat_studies[drug])

    fs = 10

    # Panel heights proportional to the number of rows -> equal row spacing
    heights = [len(p) for p in panels]
    fig, axes = plt.subplots(len(panels), 2, sharex='col', figsize=(7, 5),
                             gridspec_kw={'height_ratios': heights})
    fig.subplots_adjust(left=0.2, right=0.6, wspace=0.25, hspace=0.08)

    x0, x1 = 54, 57   # bracket start and end (data units)

    for r, rows in enumerate(panels):
        n = len(rows)

        for c, par in enumerate(params):
            ax = axes[r, c]
            ax.set_xlim(-100, 100)
            ax.set_xticks([-100, -50, 0])
            ax.tick_params(axis='x', labelsize=8)
            ax.grid(which='major', axis='x', linestyle='-')
            ax.set_ylim(n - 0.5, -0.5)          # first row at the top
            if r == 0:
                ax.set_title(f'{label[par]} effect (%)', fontsize=fs, pad=10)

        # Plot one row per (drug, species), equally spaced
        effects = {}
        for y, (drug, species) in enumerate(rows):
            effect = get_effect(drug, species)
            effects[(drug, species)] = (y, effect)
            mean = effect.mean()
            ci = 1.96 * effect.sem()
            for c, par in enumerate(params):
                axes[r, c].errorbar(mean[par], y, xerr=ci[par],
                                    fmt=marker[species],
                                    color=effect_color(mean[par], ci[par]))

        # Left: one label per drug, centred on its rows
        drug_pos = {}
        for y, (drug, species) in enumerate(rows):
            drug_pos.setdefault(drug, []).append(y)
        axes[r, 0].set_yticks([np.mean(p) for p in drug_pos.values()])
        axes[r, 0].set_yticklabels(list(drug_pos), fontsize=fs)
        axes[r, 0].tick_params(axis='y', length=0)
        axes[r, 1].set_yticks([])

        # Right: species label next to each row
        for y, (drug, species) in enumerate(rows):
            axes[r, 1].text(1.02, y, species, fontsize=fs, va='center',
                            transform=axes[r, 1].get_yaxis_transform())

        # Human vs rat p-values for drugs that have both
        for drug in drug_pos:
            if (drug, 'humans') not in effects or (drug, 'rats') not in effects:
                continue
            yh, eff_h = effects[(drug, 'humans')]
            yr, eff_r = effects[(drug, 'rats')]
            for c, par in enumerate(params):
                p = stats.ttest_ind(eff_h[par].dropna(), eff_r[par].dropna(),
                                    equal_var=False).pvalue
                ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
                ax = axes[r, c]
                ax.plot([x0, x1, x1, x0], [yh, yh, yr, yr],
                        color='black', lw=0.8)
                ax.annotate(ptxt, xy=(x1, (yh + yr) / 2),
                            xytext=(4, 0), textcoords='offset points',
                            rotation=90, ha='left', va='center', fontsize=8)

    # Single legend for the whole figure
    legend = [Line2D([], [], marker='o', ls='', color=c, label=lab)
              for c, lab in [('tab:blue', 'induction'),
                             ('tab:green', 'no effect'),
                             ('tab:orange', 'inhibition'),
                             ('tab:red', 'inhibition > 20%')]]
    fig.legend(handles=legend, loc='center left', bbox_to_anchor=(0.71, 0.5))

    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(pngfile, dpi=150)
    plt.close()





def plot_traffic_light_humans_rats_short(human_csv, rat_csv, outputdir, filename):
    human = pd.read_csv(human_csv, index_col=['subject', 'study'])
    rat = pd.read_csv(rat_csv)
    pngfile = os.path.join(outputdir, filename)

    human_studies = {'Rifampicin': 'tristan_humans_healthy_rifampicin',
                     'Cyclosporine': 'tristan_humans_healthy_ciclosporin',
                     'Metformin': 'tristan_humans_healthy_metformin'}
    rat_studies = {'Cyclosporine': 8, 'Rifampicin': 12}

    drugs = ['Rifampicin', 'Cyclosporine', 'Metformin']

    params = ['ke_e2h', 'ke_h2b']
    label = {'ke_e2h': 'k_e2h', 'ke_h2b': 'k_h2b'}
    rat_param = {'ke_e2h': 'k_e2h', 'ke_h2b': 'k_h2b'}  # names in the rat csv

    def effect_color(mean, ci):
        """Colour by the 95% CI of the effect (in %)."""
        lower, upper = mean - ci, mean + ci
        if lower > 0:
            return 'tab:blue'      # induction: whole CI above zero
        if upper < -20:
            return 'tab:red'
        if upper < 0:
            return 'tab:orange'
        return 'tab:green'

    def human_effect(study):
        return 100 * human.xs(study, level='study')[params]

    def rat_effect(study):
        d = rat[rat.study == study]
        wide = d.pivot_table(index='subject', columns=['visit', 'parameter'],
                             values='value')
        eff = 100 * (wide[2] - wide[1]) / wide[1]
        return eff.rename(columns={v: k for k, v in rat_param.items()})[params]

    # Rows: (y position, drug, species, effect table, marker)
    rows, dividers, y = [], [], 0.0
    same_drug_step = 0.2   # human row -> rat row of the same drug
    drug_step = 0.2        # between drugs
    for i, drug in enumerate(drugs):
        rows.append((y, drug, 'humans', human_effect(human_studies[drug]), 'D'))
        if drug in rat_studies:
            y += same_drug_step
            rows.append((y, drug, 'rats', rat_effect(rat_studies[drug]), 'o'))
        if i < len(drugs) - 1:
            dividers.append(y + drug_step / 2)
            y += drug_step

    fs = 10

    # Same layout and font/marker sizes as the full figure, only less tall
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.6, wspace=0.25)
    for ax, par in zip(axes, params):
        ax.set_title(f'{label[par]} effect (%)', fontsize=fs, pad=10)
        ax.set_xlim(-100, 100)
        ax.set_xticks([-100, -50, 0])
        ax.tick_params(axis='x', labelsize=8)
        ax.grid(which='major', axis='x', linestyle='-')
        for yd in dividers:
            ax.axhline(yd, color='gray', lw=0.8)

    for ypos, drug, species, effect, marker in rows:
        mean = effect.mean()
        ci = 1.96 * effect.sem()
        alpha = 1.0 if species == 'rats' else 1.0
        for ax, par in zip(axes, params):
            ax.errorbar(mean[par], ypos, xerr=ci[par], fmt=marker,
                        color=effect_color(mean[par], ci[par]), alpha=alpha)

    # Left: one label per drug, centred on its rows
    drug_pos = {}
    for ypos, drug, *_ in rows:
        drug_pos.setdefault(drug, []).append(ypos)
    axes[0].set_yticks([np.mean(p) for p in drug_pos.values()])
    axes[0].set_yticklabels(list(drug_pos), fontsize=fs)
    axes[0].tick_params(axis='y', length=0)
    axes[0].set_ylim(rows[-1][0] + drug_step / 2, -drug_step / 2)  # first drug at the top

    # Right: species label next to each row
    for ypos, drug, species, effect, marker in rows:
        axes[1].text(1.02, ypos, species, fontsize=fs, va='center',
                     transform=axes[1].get_yaxis_transform())

    # p-values: human vs rat means for drugs that have both
    by_key = {(drug, species): (ypos, effect)
              for ypos, drug, species, effect, marker in rows}
    x0, x1 = 54, 57   # bracket start and end (data units)

    for drug in drugs:
        if (drug, 'humans') not in by_key or (drug, 'rats') not in by_key:
            continue
        yh, eff_h = by_key[(drug, 'humans')]
        yr, eff_r = by_key[(drug, 'rats')]
        for ax, par in zip(axes, params):
            p = stats.ttest_ind(eff_h[par].dropna(), eff_r[par].dropna(),
                                equal_var=False).pvalue
            ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
            ax.plot([x0, x1, x1, x0], [yh, yh, yr, yr], color='black', lw=0.8)
            ax.annotate(ptxt, xy=(x1, (yh + yr) / 2),
                        xytext=(4, 0), textcoords='offset points',
                        rotation=90, ha='left', va='center', fontsize=8)

    # Legend
    legend = [Line2D([], [], marker='o', ls='', color=c, label=label)
              for c, label in [('tab:blue', 'induction'),
                               ('tab:green', 'no effect'),
                               ('tab:orange', 'inhibition'),
                               ('tab:red', 'inhibition > 20%')]]
    # legend += [Line2D([], [], marker='D', ls='', color='gray', label='humans'),
    #            Line2D([], [], marker='o', ls='', color='gray', alpha=1.0, label='rats')]
    axes[1].legend(handles=legend, loc='center left', bbox_to_anchor=(1.6, 0.5))

    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(pngfile, dpi=150)
    plt.close()


from matplotlib.patches import Rectangle
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform


def effects_correlations(human_csv, outputdir, filename, method='pearson',
                            linkage='average'):
    """Top: clustered correlation matrix of all effect sizes.
    Bottom: scatter plots of the bilirubin and ALP effects against model effects.

    Effects are (parameter 2 - parameter 1) per subject, pooled over the studies.
    """
    studies = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    markers = {'Rifampicin': 'o', 'Ciclosporin': 's', 'Metformin': '^'}
    colors = {'Rifampicin': 'tab:blue', 'Ciclosporin': 'tab:orange',
              'Metformin': 'tab:green'}

    # Model parameters from human_csv: (label, parameter 2, parameter 1, scale)
    model_diffs = [
        ('k_e2h', 'ki_2_e2h', 'k_1_e2h', 6000),
        ('k_h2b', 'k_2_h2b', 'k_1_h2b', 6000),
        ('AUC', 'AUCC_2', 'AUCC_1', 1000),
        ('RE', 'RE_2', 'RE_1', 100),
    ]
    # Lab values from the dmr files: (label, parameter name)
    lfts = [('Bilirubin', 'Bil'), ('Albumin', 'Alb'), ('ALT', 'ALT'), ('ALP', 'ALP')]
    lab_names = [f'{par}({v})' for _, par in lfts for v in (0, 1)]

    # Scatter panels: (x column, x label, y column, y label)
    scatter_panels = [
        ('Bilirubin', 'Bilirubin effect (umol/L)',
         'k_e2h', 'k_e2h effect (mL/min/100cm3)'),
        ('ALP', 'ALP effect (U/L)',
         'k_h2b', 'k_h2b effect (mL/min/100cm3)'),
    ]

    test = stats.spearmanr if method == 'spearman' else stats.pearsonr

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    # ---- Effect sizes: one table per study ----
    tables = {}
    for name, study in studies.items():
        human = human_all.xs(study, level='study')

        data = pydmr.read(dc.fetch(study))['pars']
        df = pd.DataFrame(
            [(s, st, p, v) for (s, st, p), v in data.items()],
            columns=['subject', 'study', 'parameter', 'value'],
        )
        sub = df[(df.study == 'drug') & (df.parameter.isin(lab_names))].copy()
        sub['value'] = pd.to_numeric(sub['value'], errors='coerce')
        wide = sub.pivot_table(index='subject', columns='parameter', values='value')

        t = pd.DataFrame({
            lab: scale * (human[p2] - human[p1]).astype(float)
            for lab, p2, p1, scale in model_diffs
        })
        for lab, par in lfts:
            t[lab] = wide[f'{par}(1)'] - wide[f'{par}(0)']
        tables[name] = t

    effects = pd.concat(list(tables.values()), keys=list(tables))
    cols = list(effects.columns)
    n = len(cols)

    # ---- Pairwise correlations on subjects with both values ----
    rmat = np.full((n, n), np.nan)
    pmat = np.full((n, n), np.nan)
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            if i == j:
                rmat[i, j] = 1.0
                continue
            pair = effects[[a, b]].dropna()
            if len(pair) >= 3:
                res = test(pair[a], pair[b])
                rmat[i, j], pmat[i, j] = res[0], res[1]

    # Hierarchical clustering on the distance 1 - |r|
    dist = 1 - np.abs(np.nan_to_num(rmat, nan=0.0))
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    Z = hierarchy.linkage(squareform(dist, checks=False), method=linkage)

    # ---- Layout ----
    fig = plt.figure(figsize=(9, 11.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.35)

    # Top row: dendrogram, heatmap and colorbar, centred
    gs_top = outer[0].subgridspec(2, 4, width_ratios=[0.25, 1, 0.03, 0.25],
                                  height_ratios=[0.2, 1], hspace=0.02, wspace=0.05)
    ax_d = fig.add_subplot(gs_top[0, 1])
    ax = fig.add_subplot(gs_top[1, 1])
    ax_c = fig.add_subplot(gs_top[1, 2])

    # Bottom row: two scatter plots
    gs_bot = outer[1].subgridspec(1, 2, wspace=0.3)
    sc_axes = [fig.add_subplot(gs_bot[0, 0]), fig.add_subplot(gs_bot[0, 1])]

    # ---- Heatmap with dendrogram ----
    dn = hierarchy.dendrogram(Z, ax=ax_d, orientation='top', no_labels=True,
                              color_threshold=0, above_threshold_color='black')
    order = dn['leaves']
    ax_d.set_xlim(0, 10 * n)   # leaf k sits at 10 * k + 5
    ax_d.axis('off')

    rmat = rmat[np.ix_(order, order)]
    pmat = pmat[np.ix_(order, order)]
    hcols = [cols[k] for k in order]

    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad('0.92')   # missing pairs
    im = ax.imshow(np.ma.masked_invalid(rmat), cmap=cmap, vmin=-1, vmax=1,
                   aspect='auto')   # auto keeps cells aligned with the dendrogram

    for i in range(n):
        for j in range(n):
            if np.isnan(rmat[i, j]):
                continue
            sig = pmat[i, j] < 0.05
            ax.text(j, i, f'{rmat[i, j]:.2f}', ha='center', va='center',
                    fontsize=9, fontweight='bold' if sig else 'normal',
                    color='white' if abs(rmat[i, j]) > 0.6 else 'black')
            if sig:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor='black', lw=2.2, zorder=3))

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(hcols, rotation=45, ha='right')
    ax.set_yticklabels(hcols)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which='minor', color='white', lw=1)
    ax.tick_params(which='minor', length=0)

    cb = fig.colorbar(im, cax=ax_c)
    cb.set_label(f'{method.capitalize()} correlation coefficient')

    # ---- Scatter plots ----
    for sax, (xcol, xlabel, ycol, ylabel) in zip(sc_axes, scatter_panels):

        # Subjects with both values for this panel
        panel = {name: t[[xcol, ycol]].dropna() for name, t in tables.items()}

        for name, t in panel.items():
            sax.scatter(t[xcol], t[ycol], marker=markers[name], color=colors[name],
                        s=60, edgecolor='white', linewidth=0.5, label=name,
                        zorder=3)

        # Pooled correlation and straight-line fit over all studies
        x = np.concatenate([t[xcol].values for t in panel.values()])
        y = np.concatenate([t[ycol].values for t in panel.values()])
        r_s, p_s = stats.pearsonr(x, y)
        slope, intercept = np.polyfit(x, y, 1)
        xx = np.array([x.min(), x.max()])
        if p_s < 0.05:
            sax.plot(xx, slope * xx + intercept, color='black', lw=1.2, zorder=2)

        ptxt = 'p < 0.001' if p_s < 0.001 else f'p = {p_s:.3f}'
        sax.text(0.04, 0.96, f'r = {r_s:.2f}, {ptxt}\nn = {len(x)}',
                 transform=sax.transAxes, ha='left', va='top', fontsize=9)

        sax.axhline(0, color='gray', lw=0.8, ls='--')
        sax.axvline(0, color='gray', lw=0.8, ls='--')
        sax.set_xlabel(xlabel)
        sax.set_ylabel(ylabel)

    sc_axes[0].legend(loc='lower right', fontsize=9)

    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(os.path.join(outputdir, filename), dpi=150, bbox_inches='tight')
    plt.close()
    return pd.DataFrame(rmat, index=hcols, columns=hcols)

def effects_correlation_heatmap(human_csv, outputdir, filename, method='pearson',
                                linkage='average'):
    """Clustered correlation matrix between all effect sizes, pooled over studies.

    Effects are (parameter 2 - parameter 1) per subject. Variables are ordered by
    hierarchical clustering on 1 - |r|. Significant correlations (p < 0.05) are
    boxed. method: 'pearson' or 'spearman'.
    """
    studies = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    # Model parameters from human_csv: (label, parameter 2, parameter 1, scale)
    model_diffs = [
        ('k_e2h', 'ki_2_e2h', 'k_1_e2h', 6000),
        ('k_h2b', 'k_2_h2b', 'k_1_h2b', 6000),
        ('AUC', 'AUCC_2', 'AUCC_1', 1000),
        ('RE', 'RE_2', 'RE_1', 100),
    ]
    # Lab values from the dmr files: (label, parameter name)
    lfts = [('Bilirubin', 'Bil'), ('Albumin', 'Alb'), ('ALT', 'ALT'), ('ALP', 'ALP')]
    lab_names = [f'{par}({v})' for _, par in lfts for v in (0, 1)]

    test = stats.spearmanr if method == 'spearman' else stats.pearsonr

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    # One table of effects per study, then pooled
    frames = []
    for name, study in studies.items():
        human = human_all.xs(study, level='study')

        data = pydmr.read(dc.fetch(study))['pars']
        df = pd.DataFrame(
            [(s, st, p, v) for (s, st, p), v in data.items()],
            columns=['subject', 'study', 'parameter', 'value'],
        )
        sub = df[(df.study == 'drug') & (df.parameter.isin(lab_names))].copy()
        sub['value'] = pd.to_numeric(sub['value'], errors='coerce')
        wide = sub.pivot_table(index='subject', columns='parameter', values='value')

        t = pd.DataFrame({
            lab: scale * (human[p2] - human[p1]).astype(float)
            for lab, p2, p1, scale in model_diffs
        })
        for lab, par in lfts:
            t[lab] = wide[f'{par}(1)'] - wide[f'{par}(0)']
        frames.append(t)

    effects = pd.concat(frames, keys=list(studies))
    cols = list(effects.columns)
    n = len(cols)

    # Pairwise correlations on subjects with both values
    r = np.full((n, n), np.nan)
    p = np.full((n, n), np.nan)
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            if i == j:
                r[i, j] = 1.0
                continue
            pair = effects[[a, b]].dropna()
            if len(pair) >= 3:
                res = test(pair[a], pair[b])
                r[i, j], p[i, j] = res[0], res[1]

    # Hierarchical clustering on the distance 1 - |r|
    dist = 1 - np.abs(np.nan_to_num(r, nan=0.0))
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    Z = hierarchy.linkage(squareform(dist, checks=False), method=linkage)

    # Layout: dendrogram on top, heatmap below, colorbar on the right
    fig = plt.figure(figsize=(7.5, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.04], height_ratios=[0.2, 1],
                          hspace=0.02, wspace=0.05)
    ax_d = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    dn = hierarchy.dendrogram(Z, ax=ax_d, orientation='top', no_labels=True,
                              color_threshold=0, above_threshold_color='black')
    order = dn['leaves']
    ax_d.set_xlim(0, 10 * n)   # leaf k sits at 10 * k + 5
    ax_d.axis('off')

    # Reorder the matrix by the dendrogram leaves
    r = r[np.ix_(order, order)]
    p = p[np.ix_(order, order)]
    cols = [cols[k] for k in order]

    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad('0.92')   # diagonal and missing pairs
    im = ax.imshow(np.ma.masked_invalid(r), cmap=cmap, vmin=-1, vmax=1,
                   aspect='auto')   # auto keeps the cells aligned with the dendrogram

    for i in range(n):
        for j in range(n):
            if np.isnan(r[i, j]):
                continue
            sig = p[i, j] < 0.05
            ax.text(j, i, f'{r[i, j]:.2f}', ha='center', va='center',
                    fontsize=9, fontweight='bold' if sig else 'normal',
                    color='white' if abs(r[i, j]) > 0.6 else 'black')
            if sig:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor='black', lw=2.2, zorder=3))

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(cols, rotation=45, ha='right')
    ax.set_yticklabels(cols)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which='minor', color='white', lw=1)
    ax.tick_params(which='minor', length=0)

    cb = fig.colorbar(im, cax=ax_c)
    cb.set_label(f'{method.capitalize()} correlation coefficient')

    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(os.path.join(outputdir, filename), dpi=150, bbox_inches='tight')
    plt.close()
    return pd.DataFrame(r, index=cols, columns=cols)

def best_lft_vs_model_scatter(human_csv, outputdir, filename):
    studies = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Cyclosporine': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    markers = {'Rifampicin': 'o', 'Cyclosporine': 's', 'Metformin': '^'}
    colors = {'Rifampicin': 'tab:blue', 'Cyclosporine': 'tab:orange',
              'Metformin': 'tab:green'}

    # (label, parameter 2, parameter 1): y = parameter 2 - parameter 1
    model_diffs = [
        ('k_h2e', 'ki_2_e2h', 'k_1_e2h'),
        ('k_h2b', 'k_2_h2b', 'k_1_h2b'),
    ]
    k_scale = 6000

    # One entry per panel: (lab column, x label, model column on the y-axis)
    panels = [
        ('Bil', 'Bilirubin effect (umol/L)', 'k_h2e'),
        ('ALP', 'ALP effect (U/L)', 'k_h2b'),
    ]
    lab_names = [f'{par}({v})' for par in ('Bil', 'ALP') for v in (0, 1)]

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    # One table per study: lab differences and the two model differences
    tables = {}
    for name, study in studies.items():
        human = human_all.xs(study, level='study')

        data = pydmr.read(dc.fetch(study))['pars']
        df = pd.DataFrame(
            [(s, st, p, v) for (s, st, p), v in data.items()],
            columns=['subject', 'study', 'parameter', 'value'],
        )
        sub = df[(df.study == 'drug') & (df.parameter.isin(lab_names))].copy()
        sub['value'] = pd.to_numeric(sub['value'], errors='coerce')
        wide = sub.pivot_table(index='subject', columns='parameter', values='value')

        t = pd.DataFrame({
            'Bil': wide['Bil(1)'] - wide['Bil(0)'],
            'ALP': wide['ALP(1)'] - wide['ALP(0)'],
        })
        for lab, p2, p1 in model_diffs:
            t[lab] = k_scale * (human[p2] - human[p1]).astype(float)
        tables[name] = t   # joined on subject; missing values dropped per panel

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))

    for ax, (xcol, xlabel, ycol) in zip(axes, panels):

        # Subjects with both values for this panel
        panel = {name: t[[xcol, ycol]].dropna() for name, t in tables.items()}

        for name, t in panel.items():
            ax.scatter(t[xcol], t[ycol], marker=markers[name], color=colors[name],
                       s=60, edgecolor='white', linewidth=0.5, label=name, zorder=3)

        # Pooled correlation and straight-line fit over all studies
        x = np.concatenate([t[xcol].values for t in panel.values()])
        y = np.concatenate([t[ycol].values for t in panel.values()])
        r, p = stats.pearsonr(x, y)
        slope, intercept = np.polyfit(x, y, 1)
        xx = np.array([x.min(), x.max()])
        if p < 0.05:
            ax.plot(xx, slope * xx + intercept, color='black', lw=1.2, zorder=2)

        ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
        ax.text(0.04, 0.96, f'r = {r:.2f}, {ptxt}\nn = {len(x)}',
                transform=ax.transAxes, ha='left', va='top', fontsize=9)

        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.axvline(0, color='gray', lw=0.8, ls='--')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f'{ycol} effect (mL/min/100cm3)')

    axes[0].legend(loc='lower right', fontsize=9)

    fig.tight_layout()
    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(os.path.join(outputdir, filename), dpi=150)
    plt.close()



def lft_vs_model_scatter(human_csv, outputdir, filename):
    studies = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    markers = {'Rifampicin': 'o', 'Ciclosporin': 's', 'Metformin': '^'}
    colors = {'Rifampicin': 'tab:blue', 'Ciclosporin': 'tab:orange',
              'Metformin': 'tab:green'}

    # (label, parameter 2, parameter 1): y = parameter 2 - parameter 1
    model_diffs = [
        ('k_h2e', 'ki_2_e2h', 'k_1_e2h'),
        ('k_h2b', 'k_2_h2b', 'k_1_h2b'),
    ]
    k_scale = 6000

    # One entry per row: (parameter name, label, units)
    lfts = [
        ('Bil', 'Bilirubin', 'umol/L'),
        ('Alb', 'Albumin', 'g/L'),
        ('ALT', 'ALT', 'U/L'),
        ('ALP', 'ALP', 'U/L'),
    ]
    lab_names = [f'{par}({v})' for par, _, _ in lfts for v in (0, 1)]

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    # One table per study: LFT differences and the two model differences
    tables = {}
    for name, study in studies.items():
        human = human_all.xs(study, level='study')

        data = pydmr.read(dc.fetch(study))['pars']
        df = pd.DataFrame(
            [(s, st, p, v) for (s, st, p), v in data.items()],
            columns=['subject', 'study', 'parameter', 'value'],
        )
        sub = df[(df.study == 'drug') & (df.parameter.isin(lab_names))].copy()
        sub['value'] = pd.to_numeric(sub['value'], errors='coerce')
        wide = sub.pivot_table(index='subject', columns='parameter', values='value')

        t = pd.DataFrame({par: wide[f'{par}(1)'] - wide[f'{par}(0)']
                          for par, _, _ in lfts})
        for lab, p2, p1 in model_diffs:
            t[lab] = k_scale * (human[p2] - human[p1]).astype(float)
        tables[name] = t   # joined on subject; missing values dropped per panel

    fig, axes = plt.subplots(len(lfts), len(model_diffs), sharey='col',
                             figsize=(9, 3.8 * len(lfts)))

    for i, (par, xname, unit) in enumerate(lfts):
        for j, (lab, _, _) in enumerate(model_diffs):
            ax = axes[i, j]

            # Subjects with both values for this panel
            panel = {name: t[[par, lab]].dropna() for name, t in tables.items()}

            for name, t in panel.items():
                ax.scatter(t[par], t[lab], marker=markers[name],
                           color=colors[name], s=60, edgecolor='white',
                           linewidth=0.5, label=name, zorder=3)

            # Pooled correlation and straight-line fit over all studies
            x = np.concatenate([t[par].values for t in panel.values()])
            y = np.concatenate([t[lab].values for t in panel.values()])
            r, p = stats.pearsonr(x, y)
            slope, intercept = np.polyfit(x, y, 1)
            xx = np.array([x.min(), x.max()])
            if p < 0.05:
                ax.plot(xx, slope * xx + intercept, color='black', lw=1.2,
                        zorder=2)

            ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
            ax.text(0.04, 0.96, f'r = {r:.2f}, {ptxt}\nn = {len(x)}',
                    transform=ax.transAxes, ha='left', va='top', fontsize=9)

            ax.axhline(0, color='gray', lw=0.8, ls='--')
            ax.axvline(0, color='gray', lw=0.8, ls='--')
            ax.set_xlabel(f'{xname} effect ({unit})')
            ax.set_ylabel(f'{lab} effect (mL/min/100cm3)')

    axes[0, 0].legend(loc='lower right', fontsize=9)

    fig.tight_layout()
    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(os.path.join(outputdir, filename), dpi=150)
    plt.close()


def uptake_vs_excretion_scatter(human_csv, outputdir, filename):
    studies = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    markers = {'Rifampicin': 'o', 'Ciclosporin': 's', 'Metformin': '^'}
    colors = {'Rifampicin': 'tab:blue', 'Ciclosporin': 'tab:orange',
              'Metformin': 'tab:green'}

    # y-axis, shared by all panels: (parameter 2, parameter 1), effect = p2 - p1
    y_pars = ('k_2_h2b', 'k_1_h2b')    # k_h2b effect
    k_scale = 6000

    # One entry per panel: (parameter 2, parameter 1, scale, x label)
    x_defs = [
        ('ki_2_e2h', 'k_1_e2h', 6000, 'k_e2h effect (mL/min/100cm3)'),
        ('AUCC_2', 'AUCC_1', 1000, 'AUC effect (mM*sec)'),
        ('RE_2', 'RE_1', 100, 'RE effect (%)'),
    ]

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    fig, axes = plt.subplots(1, len(x_defs), sharey=True,
                             figsize=(4.2 * len(x_defs), 4.5))

    for pi, (ax, (p2, p1, scale, xlabel)) in enumerate(zip(axes, x_defs)):

        # One table per study: x effect and k_h2b effect
        tables = {}
        for name, study in studies.items():
            human = human_all.xs(study, level='study')
            t = pd.DataFrame({
                'x': scale * (human[p2] - human[p1]).astype(float),
                'y': k_scale * (human[y_pars[0]] - human[y_pars[1]]).astype(float),
            })
            tables[name] = t.dropna()

        for name, t in tables.items():
            ax.scatter(t['x'], t['y'], marker=markers[name], color=colors[name],
                       s=60, edgecolor='white', linewidth=0.5, label=name, zorder=3)

        # Pooled correlation and straight-line fit over all studies
        x = np.concatenate([t['x'].values for t in tables.values()])
        y = np.concatenate([t['y'].values for t in tables.values()])
        r, p = stats.pearsonr(x, y)
        slope, intercept = np.polyfit(x, y, 1)
        xx = np.array([x.min(), x.max()])
        if p < 0.05:
            ax.plot(xx, slope * xx + intercept, color='black', lw=1.2, zorder=2)

        ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
        ax.text(0.04, 0.96, f'r = {r:.2f}, {ptxt}\nn = {len(x)}',
                transform=ax.transAxes, ha='left', va='top', fontsize=9)

        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.axvline(0, color='gray', lw=0.8, ls='--')
        ax.set_xlabel(xlabel)
        if pi == 0:
            ax.set_ylabel('k_h2b effect (mL/min/100cm3)')

    axes[0].legend(loc='lower right', fontsize=9)

    fig.tight_layout()
    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(os.path.join(outputdir, filename), dpi=150)
    plt.close()






def _format_p(p):
    if pd.isna(p):
        return 'p = n/a'
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'


def _holm(pvals):
    """Holm-adjusted p-values; NaNs are left out of the correction."""
    p = np.asarray(pvals, dtype=float)
    adj = np.full_like(p, np.nan)
    valid = np.where(~np.isnan(p))[0]
    m = len(valid)
    if m == 0:
        return adj
    order = valid[np.argsort(p[valid])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def _overall_test(arrays_by_drug, test='anova'):
    """Return (label, p_value) for testing differences across drug groups."""
    arrays = [np.asarray(v, dtype=float) for v in arrays_by_drug.values()]
    if any(len(a) < 2 for a in arrays):
        return ('ANOVA', np.nan)

    try:
        if test == 'kruskal':
            return ('Kruskal', stats.kruskal(*arrays).pvalue)
        if test == 'welch':
            try:
                import pingouin as pg
                df = pd.concat(
                    [
                        pd.DataFrame({'effect': v, 'drug': d})
                        for d, v in arrays_by_drug.items()
                    ],
                    ignore_index=True,
                )
                p = pg.welch_anova(data=df, dv='effect', between='drug')['p_unc'].iloc[0]
                return ('Welch ANOVA', float(p))
            except ImportError:
                return ('ANOVA', stats.f_oneway(*arrays).pvalue)
        return ('ANOVA', stats.f_oneway(*arrays).pvalue)
    except ValueError:
        return ('ANOVA', np.nan)


def k_rel_effect_box_panel(
    human_csv,
    outputdir,
    filename,
    test='anova',
    correction='holm',
    figsize_per_panel=4.4,
    height=5.6,
    sharey=True,
):
    """Build a 1x2 panel of relative effect sizes (post - pre) / pre in % for k_e2h and k_h2b."""
    if test not in ('welch', 'anova', 'kruskal'):
        raise ValueError("test must be 'welch', 'anova' or 'kruskal'")
    if correction not in ('holm', None):
        raise ValueError("correction must be 'holm' or None")

    groups = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    drug_names = list(groups.keys())
    pairs = list(itertools.combinations(range(len(drug_names)), 2))

    # (label, control/pre column, treatment/post column, scale)
    measures = [
        ('Hepatocellular uptake (k_e2h)', 'k_1_e2h', 'ki_2_e2h', 6000),
        ('Bilary excretion (k_h2b)', 'k_1_h2b', 'k_2_h2b', 6000),
    ]

    def effect_of(pre, post):
        both = pd.concat([pre, post], axis=1, join='inner').dropna()
        return 100.0 * (both.iloc[:, 1] - both.iloc[:, 0]) / both.iloc[:, 0]

    def p_pair(a, b):
        if len(a) < 2 or len(b) < 2:
            return np.nan
        try:
            if test == 'kruskal':
                return stats.mannwhitneyu(a, b, alternative='two-sided').pvalue
            return stats.ttest_ind(a, b, equal_var=(test == 'anova')).pvalue
        except ValueError:
            return np.nan

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    panel_effects = {}   # title -> {drug: Series of % relative effects}
    panel_colors = {}    # title -> {drug: {subject: rgba}}
    panel_p_pairs = {}   # title -> adjusted/raw pairwise p-values
    panel_overall = {}   # title -> (test_label, p_value)
    all_vals = []

    for label, pre_col, post_col, scale in measures:
        by_drug = {}
        colors_by_drug = {}

        for drug, study in groups.items():
            human = human_all.xs(study, level='study')
            pre = scale * human[pre_col].astype(float)
            post = scale * human[post_col].astype(float)
            eff = effect_of(pre, post).dropna()
            by_drug[drug] = eff

            subjects = sorted(eff.index.unique())
            cmap = plt.cm.tab20 if len(subjects) > 10 else plt.cm.tab10
            colors_by_drug[drug] = {
                s: cmap(k % cmap.N) for k, s in enumerate(subjects)
            }

            if len(eff) > 0:
                all_vals.append(eff.values)

        panel_effects[label] = by_drug
        panel_colors[label] = colors_by_drug

        arrays_by_drug = {d: by_drug[d].to_numpy() for d in drug_names}
        panel_overall[label] = _overall_test(arrays_by_drug, test=test)

        raw_p = [
            p_pair(arrays_by_drug[drug_names[i]], arrays_by_drug[drug_names[j]])
            for i, j in pairs
        ]
        panel_p_pairs[label] = _holm(raw_p) if correction == 'holm' else raw_p

    if not all_vals:
        raise ValueError("No valid relative effect values to plot.")

    concat_vals = np.concatenate(all_vals)
    global_ymin, global_ymax = float(np.nanmin(concat_vals)), float(np.nanmax(concat_vals))

    n_panels = len(measures)
    fig, axes = plt.subplots(
        1,
        n_panels,
        sharey=sharey,
        figsize=(figsize_per_panel * n_panels + 0.8, height),
    )
    if n_panels == 1:
        axes = [axes]

    rng = np.random.default_rng(0)

    for ax, (label, _, _, _) in zip(axes, measures):
        by_drug = panel_effects[label]
        positions = np.arange(len(drug_names))

        if sharey:
            ymin, ymax = global_ymin, global_ymax
        else:
            vals_list = [by_drug[d].values for d in drug_names if len(by_drug[d]) > 0]
            if vals_list:
                pv = np.concatenate(vals_list)
                ymin, ymax = float(np.nanmin(pv)), float(np.nanmax(pv))
            else:
                ymin, ymax = -100.0, 100.0

        y_floor = min(ymin, -100.0)
        data_span = max(ymax - y_floor, 1.0)
        bracket_base = ymax + 0.08 * data_span
        bracket_step = 0.12 * data_span
        tick_h = 0.025 * data_span
        top_bracket = bracket_base + (len(pairs) - 1) * bracket_step

        for d_idx, drug in enumerate(drug_names):
            vals = by_drug[drug]
            if len(vals) == 0:
                continue

            ax.boxplot(
                vals.values,
                positions=[d_idx],
                widths=0.5,
                showfliers=False,
                medianprops=dict(color='black'),
            )

            jitter_x = d_idx + rng.uniform(-0.12, 0.12, len(vals))
            colors = [panel_colors[label][drug][s] for s in vals.index]
            ax.scatter(
                jitter_x,
                vals.values,
                color=colors,
                s=40,
                zorder=3,
                edgecolor='white',
                linewidth=0.5,
            )

            # One-sample t-test against 0 below each box plot
            p0 = stats.ttest_1samp(vals.values, 0.0).pvalue
            ax.text(
                d_idx,
                y_floor - 0.04 * data_span,
                _format_p(p0),
                ha='center',
                va='top',
                fontsize=9,
            )

        # Pairwise brackets above the box plots
        for k, ((i, j), p_val) in enumerate(zip(pairs, panel_p_pairs[label])):
            y_br = bracket_base + k * bracket_step
            ax.plot(
                [i, i, j, j],
                [y_br - tick_h, y_br, y_br, y_br - tick_h],
                color='black',
                lw=0.8,
                clip_on=False,
            )
            ax.text(
                0.5 * (i + j),
                y_br + 0.4 * tick_h,
                _format_p(p_val),
                ha='center',
                va='bottom',
                fontsize=8.5,
            )

        # Overall across-drug test above the pairwise brackets
        overall_label, p_overall = panel_overall[label]
        y_overall = top_bracket + 0.11 * data_span
        ax.text(
            0.5 * (len(drug_names) - 1),
            y_overall,
            f'{overall_label}: {_format_p(p_overall)}',
            ha='center',
            va='bottom',
            fontsize=9,
            fontweight='bold',
        )

        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.axhline(-100, color='gray', lw=0.8, ls='--')
        ax.set_xticks(positions)
        ax.set_xticklabels(drug_names)
        ax.set_xlim(-0.6, len(drug_names) - 0.4)
        ax.set_ylim(y_floor - 0.14 * data_span, y_overall + 0.08 * data_span)
        ax.set_title(label, fontweight='bold', pad=14)

    axes[0].set_ylabel('Effect size (%)')

    fig.tight_layout()
    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(os.path.join(outputdir, filename), dpi=150, bbox_inches='tight')
    plt.close(fig)


def _format_p(p):
    if pd.isna(p):
        return 'p = n/a'
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'


def _holm(pvals):
    """Holm-adjusted p-values; NaNs are left out of the correction."""
    p = np.asarray(pvals, dtype=float)
    adj = np.full_like(p, np.nan)
    valid = np.where(~np.isnan(p))[0]
    m = len(valid)
    if m == 0:
        return adj
    order = valid[np.argsort(p[valid])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def k_tstat_box_panel(
    human_csv,
    outputdir,
    filename,
    test='welch',
    correction=None,
    ncols=4,
    figsize_per_panel=3.9,
    height_per_row=5.0,
    sharey=False,
):
    """Build a panel of SE-normalised (mean = t-statistic) box plots for MRI & LFTs."""
    if test not in ('welch', 'anova', 'kruskal'):
        raise ValueError("test must be 'welch', 'anova' or 'kruskal'")
    if correction not in ('holm', None):
        raise ValueError("correction must be 'holm' or None")

    groups = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    drug_names = list(groups.keys())
    pairs = list(itertools.combinations(range(len(drug_names)), 2))

    # (label, control column, treatment column, scale)
    measures = [
        ('k_e2h (mL/min/100cm3)', 'k_1_e2h', 'ki_2_e2h', 6000),
        ('k_h2b (mL/min/100cm3)', 'k_1_h2b', 'k_2_h2b', 6000),
        ('AUC (mM*sec)', 'AUCC_1', 'AUCC_2', 1000),
        ('RE (%)', 'RE_1', 'RE_2', 100),
    ]
    lfts = [('ALT', 'ALT'), ('ALP', 'ALP'), ('Alb', 'Albumin'), ('Bil', 'Bilirubin')]

    def per_subject(d, visit, parameter):
        sel = d[(d['study'] == visit) & (d['parameter'] == parameter)]
        return (
            pd.to_numeric(sel['value'], errors='coerce')
            .groupby(sel['subject'])
            .mean()
        )

    # def effect_of(control, treatment):
    #     both = pd.concat([control, treatment], axis=1, join='inner').dropna()
    #     return 100.0 * (both.iloc[:, 1] - both.iloc[:, 0]) / both.iloc[:, 0]

    def effect_of(control, treatment):
        both = pd.concat([control, treatment], axis=1, join='inner').dropna()
        return both.iloc[:, 1] - both.iloc[:, 0]

    def p_pair(a, b):
        if len(a) < 2 or len(b) < 2:
            return np.nan
        try:
            if test == 'kruskal':
                return stats.mannwhitneyu(a, b, alternative='two-sided').pvalue
            return stats.ttest_ind(a, b, equal_var=(test == 'anova')).pvalue
        except ValueError:
            return np.nan

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    raw_effects = {}   # param_label -> {drug: Series of % effects}
    units = {}         # LFT label -> units

    for drug, study in groups.items():
        # 1. MRI measures from human_csv
        human = human_all.xs(study, level='study')
        for label, c_col, t_col, scale in measures:
            control = scale * human[c_col].astype(float)
            treatment = scale * human[t_col].astype(float)
            raw_effects.setdefault(label, {})[drug] = effect_of(control, treatment)

        # 2. LFTs from dmr file
        file = dc.fetch(study)
        d = pydmr.read(file, 'pandas')['pars']
        info = pydmr.read(file)['data']

        def units_of(par):
            for key in (par, f'{par}(0)', f'{par}(1)'):
                if key in info:
                    return info[key][1]
            return ''

        for par, label in lfts:
            pre = per_subject(d, 'drug', f'{par}(0)')
            post = per_subject(d, 'drug', f'{par}(1)')
            raw_effects.setdefault(label, {})[drug] = effect_of(pre, post)
            if not units.get(label):
                units[label] = units_of(par)

    # Assemble ordered panel metadata (MRI + LFT with units)
    panel_order = []
    panel_norm = {}     # panel_title -> {drug: Series of SE-normalised effects}
    panel_colors = {}   # panel_title -> {drug: {subject: rgba}}
    panel_p_pairs = {}  # panel_title -> list of adjusted/raw pairwise p-values
    all_vals = []

    for label, _, _, _ in measures:
        title = label
        panel_order.append(title)
        by_drug = raw_effects[label]
        panel_norm[title] = {}
        panel_colors[title] = {}

        for drug in drug_names:
            eff = by_drug[drug].dropna()
            subjects = sorted(eff.index.unique())
            cmap = plt.cm.tab20 if len(subjects) > 10 else plt.cm.tab10
            panel_colors[title][drug] = {
                s: cmap(k % cmap.N) for k, s in enumerate(subjects)
            }

            n = len(eff)
            if n >= 2:
                se = eff.std(ddof=1) / np.sqrt(n)
                norm = eff / se if se > 0 else eff * np.nan
            else:
                norm = eff * np.nan
            panel_norm[title][drug] = norm
            if len(norm.dropna()) > 0:
                all_vals.append(norm.dropna().values)

        raw_p = [
            p_pair(
                by_drug[drug_names[i]].dropna().to_numpy(),
                by_drug[drug_names[j]].dropna().to_numpy(),
            )
            for i, j in pairs
        ]
        panel_p_pairs[title] = _holm(raw_p) if correction == 'holm' else raw_p

    for par, label in lfts:
        title = f'{label} ({units[label]})' if units.get(label) else label
        panel_order.append(title)
        by_drug = raw_effects[label]
        panel_norm[title] = {}
        panel_colors[title] = {}

        for drug in drug_names:
            eff = by_drug[drug].dropna()
            subjects = sorted(eff.index.unique())
            cmap = plt.cm.tab20 if len(subjects) > 10 else plt.cm.tab10
            panel_colors[title][drug] = {
                s: cmap(k % cmap.N) for k, s in enumerate(subjects)
            }

            n = len(eff)
            if n >= 2:
                se = eff.std(ddof=1) / np.sqrt(n)
                norm = eff / se if se > 0 else eff * np.nan
            else:
                norm = eff * np.nan
            panel_norm[title][drug] = norm
            if len(norm.dropna()) > 0:
                all_vals.append(norm.dropna().values)

        raw_p = [
            p_pair(
                by_drug[drug_names[i]].dropna().to_numpy(),
                by_drug[drug_names[j]].dropna().to_numpy(),
            )
            for i, j in pairs
        ]
        panel_p_pairs[title] = _holm(raw_p) if correction == 'holm' else raw_p

    if not all_vals:
        raise ValueError("No valid SE-normalised values to plot.")

    concat_vals = np.concatenate(all_vals)
    global_ymin, global_ymax = float(np.nanmin(concat_vals)), float(np.nanmax(concat_vals))

    n_panels = len(panel_order)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        sharey=sharey,
        figsize=(figsize_per_panel * ncols + 0.8, height_per_row * nrows),
    )
    axes_flat = np.atleast_1d(axes).ravel()
    rng = np.random.default_rng(0)

    for idx_ax, title in enumerate(panel_order):
        ax = axes_flat[idx_ax]
        by_norm = panel_norm[title]
        positions = np.arange(len(drug_names))

        if sharey:
            ymin, ymax = global_ymin, global_ymax
        else:
            vals_list = [
                by_norm[d].dropna().values
                for d in drug_names
                if len(by_norm[d].dropna()) > 0
            ]
            if vals_list:
                pv = np.concatenate(vals_list)
                ymin, ymax = float(np.nanmin(pv)), float(np.nanmax(pv))
            else:
                ymin, ymax = -1.0, 1.0

        y_floor = min(ymin, 0.0)
        data_span = max(ymax - y_floor, 1.0)
        bracket_base = ymax + 0.08 * data_span
        bracket_step = 0.12 * data_span
        tick_h = 0.025 * data_span
        top_bracket = bracket_base + (len(pairs) - 1) * bracket_step

        for d_idx, drug in enumerate(drug_names):
            vals = by_norm[drug].dropna()
            if len(vals) == 0:
                continue

            ax.boxplot(
                vals.values,
                positions=[d_idx],
                widths=0.5,
                showfliers=False,
                medianprops=dict(color='black'),
            )

            jitter_x = d_idx + rng.uniform(-0.12, 0.12, len(vals))
            colors = [panel_colors[title][drug][s] for s in vals.index]
            ax.scatter(
                jitter_x,
                vals.values,
                color=colors,
                s=35,
                zorder=3,
                edgecolor='white',
                linewidth=0.5,
            )

            # One-sample t-test against 0 below each box plot
            p0 = stats.ttest_1samp(vals.values, 0.0).pvalue
            ax.text(
                d_idx,
                y_floor - 0.05 * data_span,
                _format_p(p0),
                ha='center',
                va='top',
                fontsize=8.5,
            )

        # Pairwise brackets above the box plots
        for k, ((i, j), p_val) in enumerate(zip(pairs, panel_p_pairs[title])):
            y_br = bracket_base + k * bracket_step
            ax.plot(
                [i, i, j, j],
                [y_br - tick_h, y_br, y_br, y_br - tick_h],
                color='black',
                lw=0.8,
                clip_on=False,
            )
            ax.text(
                0.5 * (i + j),
                y_br + 0.4 * tick_h,
                _format_p(p_val),
                ha='center',
                va='bottom',
                fontsize=8,
            )

        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.set_xticks(positions)
        ax.set_xticklabels(drug_names, rotation=15, ha='right')
        ax.set_xlim(-0.6, len(drug_names) - 0.4)
        ax.set_ylim(y_floor - 0.16 * data_span, top_bracket + 0.12 * data_span)
        ax.set_title(title, fontweight='bold', pad=14)

        if idx_ax % ncols == 0:
            ax.set_ylabel('Effect / SE (t-statistic)')

    for extra_ax in axes_flat[n_panels:]:
        extra_ax.set_visible(False)

    fig.tight_layout()
    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(os.path.join(outputdir, filename), dpi=150, bbox_inches='tight')
    plt.close(fig)


def k_combined_figure(human_csv, outputdir, filename):
    studies = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Cyclosporine': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    # Line plot rows: (label, parameter before, parameter after)
    line_rows = [
        ('k_e2h', 'k_1_e2h', 'ki_2_e2h'),
        ('k_h2b', 'k_1_h2b', 'k_2_h2b'),
    ]
    k_scale = 6000   # to mL/min/100cm3
    ylims = [(0, 40), (0, 4)]   # per line-plot row: k_e2h, k_h2b

    # Box plot effects: (label, parameter 2, parameter 1), effect = (p2 - p1) / p1, in %
    effects_def = [
        ('k_e2h', 'ki_2_e2h', 'k_1_e2h'),
        ('k_h2b', 'k_2_h2b', 'k_1_h2b'),
    ]

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])
    humans = {name: human_all.xs(study, level='study')
              for name, study in studies.items()}

    # Relative effects per study, and a common y-range for the box plot row
    tables = {}
    for name, human in humans.items():
        tables[name] = pd.DataFrame({
            lab: 100 * (human[p2] - human[p1]).astype(float) / human[p1].astype(float)
            for lab, p2, p1 in effects_def
        })
    allvals = np.concatenate([t.values.ravel() for t in tables.values()])
    allvals = allvals[~np.isnan(allvals)]

    ymin, ymax = allvals.min(), allvals.max()
    y_floor = min(ymin, -100)          # text goes below this level
    rng_y = ymax - y_floor
    y_br_box = ymax + 0.06 * rng_y     # bracket level
    tick_box = 0.02 * rng_y            # bracket end height

    nr = len(line_rows) + 1            # line plot rows + box plot row
    fig, axes = plt.subplots(nr, len(studies), sharey='row',
                             figsize=(3.0 * len(studies) + 1, 3.6 * nr))
    rng = np.random.default_rng(0)

    for j, (name, study) in enumerate(studies.items()):
        human = humans[name]

        # One color per subject within each column, shared by all rows
        subjects = sorted(human.index)
        cmap = plt.cm.tab20 if len(subjects) > 10 else plt.cm.tab10
        subject_color = {s: cmap(k % cmap.N) for k, s in enumerate(subjects)}

        # ---- Rows 1-2: before/after line plots ----
        for i, (lab, p_before, p_after) in enumerate(line_rows):
            ax = axes[i + 1, j]
            t = pd.DataFrame({
                'control': k_scale * human[p_before].astype(float),
                'treatment': k_scale * human[p_after].astype(float),
            }).dropna()   # keep subjects with both values

            # Color-coded line per subject, symbol at each end
            for s, row in t.iterrows():
                ax.plot([0, 1], [row['control'], row['treatment']], '-o',
                        color=subject_color[s], lw=1.2, ms=6,
                        markeredgecolor='white', markeredgewidth=0.5)

            # Fixed y-range per row; bracket and p-value above the data
            y0, y1 = ylims[i]
            ax.set_ylim(y0, y1)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['Control', 'Treatment'])
            ax.set_xlim(-0.3, 1.3)
            # if i == 0:
            #     ax.set_title(name, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'{lab} (mL/min/100cm3)')

        # ---- Row 3: box plots of the relative effects ----
        ax = axes[0, j]
        t = tables[name]

        for i, lab in enumerate(t.columns):
            vals = t[lab].dropna()
            ax.boxplot(vals, positions=[i], widths=0.5, showfliers=False,
                       medianprops=dict(color='black'))
            x = i + rng.uniform(-0.12, 0.12, len(vals))
            ax.scatter(x, vals.values,
                       color=[subject_color[s] for s in vals.index],
                       s=40, zorder=3, edgecolor='white', linewidth=0.5)

            # One-sample t-test: is the mean effect different from zero?
            p0 = stats.ttest_1samp(vals, 0).pvalue
            p0txt = 'p < 0.001' if p0 < 0.001 else f'p = {p0:.3f}'
            ax.text(i, y_floor - 0.03 * rng_y, p0txt, ha='center', va='top',
                    fontsize=9)

        # Paired t-test between the two effects (same subjects)
        pair = t.dropna()
        p = stats.ttest_rel(pair.iloc[:, 0], pair.iloc[:, 1]).pvalue
        ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'

        # Bracket spanning the two boxes, p-value above it
        ax.plot([0, 0, 1, 1],
                [y_br_box - tick_box, y_br_box, y_br_box, y_br_box - tick_box],
                color='black', lw=0.8, clip_on=False)
        ax.text(0.5, y_br_box + 0.5 * tick_box, ptxt, ha='center', va='bottom',
                fontsize=9)

        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.axhline(-100, color='gray', lw=0.8, ls='--')
        ax.set_xticks(range(len(t.columns)))
        ax.set_xticklabels(t.columns)
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(name, fontweight='bold', pad=18)

    # Shared y-limits for the box plot row (shared across the row)
    axes[0, 0].set_ylim(y_floor - 0.12 * rng_y, y_br_box + 0.12 * rng_y)
    axes[0, 0].set_ylabel('Effect size (%)')

    fig.tight_layout()
    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(os.path.join(outputdir, filename), dpi=150)
    plt.close()

def k_before_after_lineplot(human_csv, outputdir, filename):
    studies = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Cyclosporine': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    # One entry per row: (label, parameter before, parameter after)
    rows = [
        ('k_e2h', 'k_1_e2h', 'ki_2_e2h'),
        ('k_h2b', 'k_1_h2b', 'k_2_h2b'),
    ]
    k_scale = 6000   # to mL/min/100cm3, as in the scatter plots
    ylims = [(0, 40), (0, 3)]   # per row: k_e2h, k_h2b

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    fig, axes = plt.subplots(len(rows), len(studies), sharey='row',
                             figsize=(3.0 * len(studies) + 1, 3.6 * len(rows)))

    for j, (name, study) in enumerate(studies.items()):
        human = human_all.xs(study, level='study')

        # One color per subject within each column, same rule as the box plots
        subjects = sorted(human.index)
        cmap = plt.cm.tab20 if len(subjects) > 10 else plt.cm.tab10
        subject_color = {s: cmap(k % cmap.N) for k, s in enumerate(subjects)}

        for i, (lab, p_before, p_after) in enumerate(rows):
            ax = axes[i, j]
            t = pd.DataFrame({
                'before': k_scale * human[p_before].astype(float),
                'after': k_scale * human[p_after].astype(float),
            }).dropna()   # keep subjects with both values

            # Color-coded line per subject, symbol at each end
            for s, row in t.iterrows():
                ax.plot([0, 1], [row['before'], row['after']], '-o',
                        color=subject_color[s], lw=1.2, ms=6,
                        markeredgecolor='white', markeredgewidth=0.5)

            # Paired t-test: before vs after (same subjects)
            p = stats.ttest_rel(t['before'], t['after']).pvalue
            ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'

            # Fixed y-range per row; bracket and p-value above the data
            y0, y1 = ylims[i]
            span = y1 - y0
            ax.set_ylim(y0, y1)
            y_br = y0 + 0.90 * span
            tick = 0.02 * span
            ax.plot([0, 0, 1, 1], [y_br - tick, y_br, y_br, y_br - tick],
                    color='black', lw=0.8)
            ax.text(0.5, y_br + 0.5 * tick, ptxt, ha='center', va='bottom',
                    fontsize=9)

            ax.set_xticks([0, 1])
            ax.set_xticklabels(['Before', 'After'])
            ax.set_xlim(-0.3, 1.3)
            if i == 0:
                ax.set_title(name, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'{lab} (mL/min/100cm3)')

    fig.tight_layout()
    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(os.path.join(outputdir, filename), dpi=150)
    plt.close()


def k_effects_boxplot_3studies(human_csv, outputdir, filename):
    studies = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Cyclosporine': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    # (label, parameter 2, parameter 1): effect = (p2 - p1) / p1, in %
    effects_def = [
        ('k_e2h', 'ki_2_e2h', 'k_1_e2h'),
        ('k_h2b', 'k_2_h2b', 'k_1_h2b'),
    ]

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    # Relative effects per study: DataFrame with one column per effect
    tables = {}
    for name, study in studies.items():
        human = human_all.xs(study, level='study')
        t = pd.DataFrame({
            lab: 100 * (human[p2] - human[p1]).astype(float) / human[p1].astype(float)
            for lab, p2, p1 in effects_def
        })
        tables[name] = t

    # Common y-range for all panels, with room for bracket and p-value
    allvals = np.concatenate([t.values.ravel() for t in tables.values()])
    allvals = allvals[~np.isnan(allvals)]

    ymin, ymax = allvals.min(), allvals.max()
    y_floor = min(ymin, -100)          # text goes below this level
    rng_y = ymax - y_floor
    y_br = ymax + 0.06 * rng_y         # bracket level
    tick = 0.02 * rng_y                # bracket end height

    fig, axes = plt.subplots(1, len(tables), sharey=True,
                             figsize=(3.0 * len(tables) + 1, 4.5))
    rng = np.random.default_rng(0)

    for ax, (name, t) in zip(axes, tables.items()):
        # One color per subject within this panel
        subjects = sorted(t.index)
        cmap = plt.cm.tab20 if len(subjects) > 10 else plt.cm.tab10
        subject_color = {s: cmap(k % cmap.N) for k, s in enumerate(subjects)}

        for i, lab in enumerate(t.columns):
            vals = t[lab].dropna()
            ax.boxplot(vals, positions=[i], widths=0.5, showfliers=False,
                       medianprops=dict(color='black'))
            x = i + rng.uniform(-0.12, 0.12, len(vals))
            ax.scatter(x, vals.values,
                       color=[subject_color[s] for s in vals.index],
                       s=40, zorder=3, edgecolor='white', linewidth=0.5)

            # One-sample t-test: is the mean effect different from zero?
            p0 = stats.ttest_1samp(vals, 0).pvalue
            p0txt = 'p < 0.001' if p0 < 0.001 else f'p = {p0:.3f}'
            ax.text(i, y_floor - 0.03 * rng_y, p0txt, ha='center', va='top',
                    fontsize=9)

        # Paired t-test between the two effects (same subjects)
        pair = t.dropna()
        p = stats.ttest_rel(pair.iloc[:, 0], pair.iloc[:, 1]).pvalue
        ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'

        # Bracket spanning the two boxes, p-value above it
        ax.plot([0, 0, 1, 1], [y_br - tick, y_br, y_br, y_br - tick],
                color='black', lw=0.8, clip_on=False)
        ax.text(0.5, y_br + 0.5 * tick, ptxt, ha='center', va='bottom', fontsize=9)

        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.axhline(-100, color='gray', lw=0.8, ls='--')
        ax.set_xticks(range(len(t.columns)))
        ax.set_xticklabels(t.columns)
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(name, fontweight='bold', pad=18)

    axes[0].set_ylim(y_floor - 0.12 * rng_y, y_br + 0.12 * rng_y)
    axes[0].set_ylabel('Effect relative to baseline (%)')

    fig.tight_layout()
    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(os.path.join(outputdir, filename), dpi=150)
    plt.close()



def volunteers_reference_effects_boxplot(human_csv, outputdir, filename):
    studies = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    parameters = ['Alb', 'ALT', 'ALP', 'Bil']
    ylabels = {
        'Alb': 'Albumin', 'AST': 'AST', 'ALT': 'ALT', 'ALP': 'ALP',
        'Bil': 'Bilirubin', 'INR': 'INR', 'K': 'K', 'Na': 'Na',
        'HB': 'Hemoglobin',
    }
    # Model parameters from human_csv: (label, parameter 2, parameter 1)
    model_diffs = [
        ('k_h2e', 'ki_2_e2h', 'k_1_e2h'),
        ('k_h2b', 'k_2_h2b', 'k_1_h2b'),
    ]

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    def study_effects(study):
        """List of (label, t-scaled differences) for one study."""
        human = human_all.xs(study, level='study')

        data = pydmr.read(dc.fetch(study))['pars']
        df = pd.DataFrame(
            [(s, st, p, v) for (s, st, p), v in data.items()],
            columns=['subject', 'study', 'parameter', 'value'],
        )
        # Keep only the lab parameters we plot, as numbers
        lab_names = [f"{par}({v})" for par in parameters for v in (0, 1)]
        sub = df[(df.study == 'drug') & (df.parameter.isin(lab_names))].copy()
        sub['value'] = pd.to_numeric(sub['value'], errors='coerce')
        wide = sub.pivot_table(index='subject', columns='parameter', values='value')

        diffs = []
        # Model parameters first (left), then the lab values
        for lab, p2, p1 in model_diffs:
            d = (human[p2] - human[p1]).dropna().astype(float)
            diffs.append((lab, d))
        for par in parameters:
            d = (wide[f"{par}(1)"] - wide[f"{par}(0)"]).dropna().astype(float)
            diffs.append((ylabels[par], d))

        # Normalise by the standard error of the difference -> t-statistic scale
        # (p-value is computed on the raw differences)
        out = []
        for lab, d in diffs:
            se = d.std(ddof=1) / np.sqrt(len(d))
            res = stats.ttest_1samp(d, 0)
            out.append((lab, d / se, res.pvalue, res.statistic))
        return out

    n_boxes = len(model_diffs) + len(parameters)
    fig, axes = plt.subplots(len(studies), 1,
                             figsize=(1.0 * n_boxes + 1.5, 4.0 * len(studies)))

    for ax, (name, study) in zip(axes, studies.items()):
        effects = study_effects(study)
        rng = np.random.default_rng(0)

        # One color per subject, shared across all boxes in this row
        subjects = sorted(set().union(*[set(e[1].index) for e in effects]))
        cmap = plt.cm.tab20 if len(subjects) > 10 else plt.cm.tab10
        subject_color = {s: cmap(k % cmap.N) for k, s in enumerate(subjects)}

        for i, (lab, vals, p, t) in enumerate(effects):
            ax.boxplot(vals, positions=[i], widths=0.5, showfliers=False,
                       medianprops=dict(color='black'))

            x = i + rng.uniform(-0.12, 0.12, len(vals))
            ax.scatter(x, vals.values,
                       color=[subject_color[s] for s in vals.index],
                       s=25, zorder=3, edgecolor='white', linewidth=0.5)

            # Mean = paired t-statistic
            ax.scatter(i, vals.mean(), marker='D', color='black', s=30, zorder=4)

            ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
            ax.text(i, 1.01, ptxt, ha='center', va='bottom', fontsize=9,
                    transform=ax.get_xaxis_transform())
            ax.text(i, 1.01, f't = {t:.1f}', ha='center', va='bottom', fontsize=9,
                    transform=ax.get_xaxis_transform(),
                    position=(i, 1.09))

        # Separator between model parameters and lab values
        ax.axvline(len(model_diffs) - 0.5, color='gray', lw=0.8)
        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.set_xticks(range(len(effects)))
        ax.set_xticklabels([e[0] for e in effects], rotation=45, ha='right')
        ax.set_ylabel('t-statistic of difference')
        ax.set_title(name, loc='left', fontweight='bold', pad=36)

    fig.tight_layout()
    os.makedirs(outputdir, exist_ok=True)
    plt.savefig(os.path.join(outputdir, filename), dpi=150)
    plt.close()
