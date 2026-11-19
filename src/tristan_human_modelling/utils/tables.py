import os
from decimal import Decimal
import pandas as pd
from scipy import stats

import dcmri as dc
import pydmr


def patients_v_controls_summary(
        csvfile, outfile, sig=2,
        equal_var=False,
    ):
    df = pd.read_csv(csvfile)
    is_patient = df['study'] == 'tristan_humans_patients_rifampicin'
    is_control = df['study'] != 'tristan_humans_patients_rifampicin'
    is_rifampicin_control = df['study'] == 'tristan_humans_healthy_rifampicin'

    

    def fmt(x):
        # Round to `sig` significant figures, then write out without exponent
        return format(Decimal(f'{x:.{sig}g}'), 'f')

    # def fmt(x):
    #     return f'{x:.{sig}g}'

    def fmt_p(p):
        if pd.isna(p):
            return ''
        if p < 0.001:
            return '<0.001'
        return f'{p:.3f}'

    def summarise_median_range(vals):
        vals = vals.dropna()
        if len(vals) == 0:
            return ''
        return (f'{fmt(vals.median())} '
                f'({fmt(vals.min())} - {fmt(vals.max())})')

    def summarise(vals):
        vals = vals.dropna()
        if len(vals) == 0:
            return ''
        return (f'{fmt(vals.mean())} '
                f'({fmt(vals.std())})')

    def ttest_unpaired(pat, con):
        pat = pat.dropna()
        con = con.dropna()
        # Need at least 2 observations per group for a variance estimate
        if len(pat) < 2 or len(con) < 2:
            return float('nan')
        return stats.ttest_ind(pat, con, equal_var=equal_var).pvalue

    def ttest_paired(first, second):
        """Paired t-test; first and second are Series indexed by subject."""
        both = pd.concat([first, second], axis=1, join='inner').dropna()
        # Need at least 2 complete pairs to estimate the variance of the differences
        if len(both) < 2:
            return float('nan')
        return stats.ttest_rel(both.iloc[:, 0], both.iloc[:, 1]).pvalue

    def new_row(par, con, pat_before, pat_after=None):
        return {
            'parameter': par,
            'HC': summarise(con),
            'PSC-pre': summarise(pat_before),
            'PSC-post': summarise(pat_after) if pat_after is not None else '-',
            'p-pre': fmt_p(ttest_unpaired(pat_before, con)),
            'p-effect': fmt_p(ttest_paired(pat_before, pat_after)) if pat_after is not None else '-',
            'p-post': fmt_p(ttest_unpaired(pat_after, con)) if pat_after is not None else '-',
        }

    files = dc.fetch('tristan_humans_healthy_drug')
    data_healthy = [pydmr.read(file, 'pandas')['pars'] for file in files]
    data_healthy = pd.concat(data_healthy, ignore_index=True)

    file = dc.fetch('tristan_humans_patients_rifampicin')
    data_patients = pydmr.read(file, 'pandas')['pars']
    info = pydmr.read(file)['data']
    
    rows = []

    def append_demographic(par, name, scl=1, unit=None):
        con = scl * data_healthy.loc[
            data_healthy['parameter'] == par
        ].groupby('subject')['value'].mean().astype(float) # This is read as object type for some reason -> bug in pydmr?
        pat_before = scl * data_patients.loc[
            (data_patients['study'] == 'screening') & (data_patients['parameter'] == par)
        ].groupby('subject')['value'].mean()
        units = info[par][1] if unit is None else unit
        rows.append(new_row(f'{name} ({units})', con, pat_before))

    def append_parameter(par, name):
        con = data_healthy.loc[
            data_healthy['parameter'] == f"{par}(0)"
        ].groupby('subject')['value'].mean().astype(float) # This is read as object type for some reason -> bug in pydmr?
        pat_before = data_patients.loc[
            (data_patients['study'] == 'control') & (data_patients['parameter'] == par)
        ].groupby('subject')['value'].mean()
        pat_after = data_patients.loc[
            (data_patients['study'] == 'drug') & (data_patients['parameter'] == par)
        ].groupby('subject')['value'].mean()
        rows.append(new_row(f'{name} ({info[par][1]})', con, pat_before, pat_after))

    # Count
    rows.append({
        'parameter': 'n',
        'HC': len(df.loc[is_control, 'k_1_e2h']),
        'PSC-pre': len(df.loc[is_patient, 'k_1_e2h']),
        'PSC-post': len(df.loc[is_patient, 'ki_2_e2h']),
        'p-pre': '-',
        'p-effect': '-',
        'p-post': '-',
    })

    # ALT
    append_demographic('Age', 'Age')
    append_demographic('Sex', 'Male', 100, '%')
    append_parameter('ALT', 'ALT')
    append_parameter('ALP', 'ALP')
    append_parameter('Alb', 'Albumin')
    append_parameter('Bil', 'Bilirubin')


    # k_e2h
    scale = 6000
    con = df.loc[is_control, 'k_1_e2h'] * scale
    pat_before = df.loc[is_patient, 'k_1_e2h'] * scale
    pat_after = df.loc[is_patient, 'ki_2_e2h'] * scale
    rows.append(new_row('Uptake (mL/min/100cm3)', con, pat_before, pat_after))

    # k_h2b
    scale = 6000
    con = df.loc[is_control, 'k_1_h2b'] * scale
    pat_before = df.loc[is_patient, 'k_1_h2b'] * scale
    pat_after = df.loc[is_patient, 'k_2_h2b'] * scale
    rows.append(new_row('Excretion (mL/min/100cm3)', con, pat_before, pat_after))

    scale = 1000
    con = df.loc[is_control, 'AUCC_1'] * scale
    pat_before = df.loc[is_patient, 'AUCC_1'] * scale
    pat_after = df.loc[is_patient, 'AUCC_2'] * scale
    rows.append(new_row('AUC (mM*sec)', con, pat_before, pat_after)) 

    scale = 100
    con = df.loc[is_control, 'RE_1'] * scale
    pat_before = df.loc[is_patient, 'RE_1'] * scale
    pat_after = df.loc[is_patient, 'RE_2'] * scale
    rows.append(new_row('RE (%)', con, pat_before, pat_after))

    table = pd.DataFrame(
        rows,
        columns = ['parameter', 'HC', 'PSC-pre', 'PSC-post', 'p-pre', 'p-effect', 'p-post'],
    )

    folder = os.path.dirname(outfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    table.to_csv(outfile, index=False, encoding='utf-8-sig')
    return table



def patients_vs_controls(
    csvfile, outfile, sig=2,
    range_sep=' to ',
    equal_var=False,
):
    """Export a summary table (median and range) of selected parameters,
    with an unpaired t-test p-value comparing patients and controls.

    Parameters
    ----------
    csvfile : str
        CSV in wide format with index columns 'subject' and 'study' and
        one column per parameter.
    outfile : str
        Path of the CSV file to write.
    sig : int
        Significant figures used for the median and range.
    range_sep : str
        Separator between minimum and maximum in the range column.
    equal_var : bool
        If True (default), standard Student's unpaired t-test. If False,
        Welch's t-test (does not assume equal variances).

    Returns
    -------
    pandas.DataFrame
        The summary table that was written.
    """

    df = pd.read_csv(csvfile)
    is_patient = df['study'] == 'tristan_humans_patients_rifampicin'
    is_control = df['study'] != 'tristan_humans_patients_rifampicin'
    is_rifampicin_control = df['study'] == 'tristan_humans_healthy_rifampicin'

    if 'ki_2_e2h' in df:
        parameters = ['k_1_e2h', 'k_1_h2b', 'ki_2_e2h', 'k_2_h2b', 'ke_e2h', 'ke_h2b', 'kc_2_e2h']
    else:
        parameters = ['k_1_e2h', 'k_1_h2b', 'k_2_h2b', 'ke_e2h', 'ke_h2b']

    ctrl = {
        'k_1_e2h': is_control,
        'k_1_h2b': is_control,
        'ki_2_e2h': is_rifampicin_control,
        'k_2_h2b': is_rifampicin_control,
        'ke_e2h': is_rifampicin_control,
        'ke_h2b': is_rifampicin_control,
        'kc_2_e2h': is_rifampicin_control,
    }
    scale = {
        'k_1_e2h': 6000,
        'k_1_h2b': 6000,
        'ki_2_e2h': 6000,
        'k_2_h2b': 6000,
        'ke_e2h': 100,
        'ke_h2b': 100,
        'kc_2_e2h': 6000,
    }
    units = {
        'k_1_e2h': 'mL/min/100cm3',
        'k_1_h2b': 'mL/min/100cm3',
        'ki_2_e2h': 'mL/min/100cm3',
        'k_2_h2b': 'mL/min/100cm3',
        'ke_e2h': '%',
        'ke_h2b': '%',
        'kc_2_e2h': 'mL/min/100cm3',
    }
    desc = {
        'k_1_e2h': 'Baseline uptake rate',
        'k_1_h2b': 'Baseline excretion rate',
        'ki_2_e2h': 'Rifampicin uptake rate',
        'k_2_h2b': 'Rifampicin excretion rate',
        'ke_e2h': 'Uptake rate effect size',
        'ke_h2b': 'Excretion rate effect size',
        'kc_2_e2h': 'Uptake rate recovery',
    }

    def fmt(x):
        return f'{x:.{sig}g}'

    def fmt_p(p):
        if pd.isna(p):
            return ''
        if p < 0.001:
            return '<0.001'
        return f'{p:.3f}'

    def summarise(vals):
        vals = vals.dropna()
        if len(vals) == 0:
            return ''
        return (f'{fmt(vals.median())} '
                f'({fmt(vals.min())}{range_sep}{fmt(vals.max())})')

    def ttest(pat, con):
        pat = pat.dropna()
        con = con.dropna()
        # Need at least 2 observations per group for a variance estimate
        if len(pat) < 2 or len(con) < 2:
            return float('nan')
        return stats.ttest_ind(pat, con, equal_var=equal_var).pvalue

    rows = []
    for par in parameters:
        pat = df.loc[is_patient, par] * scale[par]
        con = df.loc[ctrl[par], par] * scale[par]
        rows.append({
            'parameter': desc[par],
            'unit': units[par],
            'patients': summarise(pat),
            'controls': summarise(con),
            'p-value': fmt_p(ttest(pat, con)),
        })

    table = pd.DataFrame(
        rows,
        columns=['parameter', 'unit', 'patients', 'controls', 'p-value'],
    )

    folder = os.path.dirname(outfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    table.to_csv(outfile, index=False, encoding='utf-8-sig')
    return table



def outcomes(statspath, tablespath):

    cols = ['Biomarker', 'Control', 'Treatment', 'Effect size', 'p-value']
    units = ['', 'mL/min/100mL', 'mL/min/100mL', '%', '']

    file = os.path.join(statspath, f'ttest.csv')
    ttest = pd.read_csv(file)
    file = os.path.join(statspath, f'describe.csv')
    desc = pd.read_csv(file, index_col='parameter')

    # Effect size is measured at peak inhibition
    k_2_e2h = 'ki_2_e2h' if 'ki_2_e2h' in desc.index else 'k_2_e2h'

    rows = [
        units,
        [
            'k_e2h',
            f"{6000 * desc.at['k_1_e2h','mean']:.2g} +/- {6000 * desc.at['k_1_e2h','95%CI']:.2g}", 
            f"{6000 * desc.at[k_2_e2h,'mean']:.2g} +/- {6000 * desc.at[k_2_e2h,'95%CI']:.2g}", 
            f"{100 * desc.at['ke_e2h','mean']:.2g} +/- {100 * desc.at['ke_e2h','95%CI']:.2g}", 
            f"{ttest[(ttest['A']=='k_1_e2h') & (ttest['B']==k_2_e2h)]['p_unc'].values[0]:.2g}",
        ],
        [   
            'k_h2b',
            f"{6000 * desc.at['k_1_h2b','mean']:.2g} +/- {6000 * desc.at['k_1_h2b','95%CI']:.2g}", 
            f"{6000 * desc.at['k_2_h2b','mean']:.2g} +/- {6000 * desc.at['k_2_h2b','95%CI']:.2g}", 
            f"{100 * desc.at['ke_h2b','mean']:.2g} +/- {100 * desc.at['ke_h2b','95%CI']:.2g}", 
            f"{ttest[(ttest['A']=='k_1_h2b') & (ttest['B']=='k_2_h2b')]['p_unc'].values[0]:.2g}", 
        ]
    ]

    os.makedirs(tablespath, exist_ok=True)
    file = os.path.join(tablespath, f'outcomes.csv')
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(file, index=False)



def outcomes_diurnal(statspath, tablespath):
    
    cols = ['Biomarker', 'Visit', 'Start', 'End', 'Change', 'p-value']
    units = ['', '', 'mL/min/100mL', 'mL/min/100mL', 'mL/min/100mL', '']

    file = os.path.join(statspath, f'ttest_diurnal.csv')
    ttest = pd.read_csv(file)
    file = os.path.join(statspath, f'describe.csv')
    desc = pd.read_csv(file, index_col='parameter')

    rows = [
        units,
        [
            'k_e2h', 
            'Control',
            f"{6000 * desc.at['ki_1_e2h','mean']:.2g} +/- {6000 * desc.at['ki_1_e2h','95%CI']:.2g}", 
            f"{6000 * desc.at['kf_1_e2h','mean']:.2g} +/- {6000 * desc.at['kf_1_e2h','95%CI']:.2g}", 
            f"{6000 * desc.at['kc_1_e2h','mean']:.2g} +/- {6000 * desc.at['kc_1_e2h','95%CI']:.2g}",  
            f"{ttest[ttest['parameter']=='kc_1_e2h']['p_val'].values[0]:.2g}",
        ],
        [
            'k_e2h', 
            'Treatment',
            f"{6000 * desc.at['ki_2_e2h','mean']:.2g} +/- {6000 * desc.at['ki_2_e2h','95%CI']:.2g}", 
            f"{6000 * desc.at['kf_2_e2h','mean']:.2g} +/- {6000 * desc.at['kf_2_e2h','95%CI']:.2g}", 
            f"{6000 * desc.at['kc_2_e2h','mean']:.2g} +/- {6000 * desc.at['kc_2_e2h','95%CI']:.2g}",  
            f"{ttest[ttest['parameter']=='kc_2_e2h']['p_val'].values[0]:.2g}",
        ],
    ]

    os.makedirs(tablespath, exist_ok=True)
    file = os.path.join(tablespath, f'outcomes_diurnal.csv')
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(file, index=False)


def constants(statspath, tablespath):

    file = os.path.join(statspath, f'describe.csv')
    desc = pd.read_csv(file, index_col='parameter')

    cols = ['biomarker', 'units', 'value (95%CI)']

    rows = [
        [
            'Cardiac output',
            'L/min',
            f"{desc.at['CO','mean'] * 60 / 1000:.2g} +/- {desc.at['CO','95%CI'] * 60 / 1000:.2g}", 
        ],
        [
            'Heart-lung mean transit time',
            'sec',
            f"{desc.at['T_hl','mean']:.2g} +/- {desc.at['T_hl','95%CI']:.2g}", 
        ],
        [
            'Heart-lung dispersion',
            '%',
            f"{100 * desc.at['D_hl','mean']:.2g} +/- {100 * desc.at['D_hl','95%CI']:.2g}", 
        ],
        [
            'Organs blood mean transit time',
            'sec',
            f"{desc.at['T_b_or','mean']:.2g} +/- {desc.at['T_b_or','95%CI']:.2g}", 
        ],
        [
            'Organs extraction fraction',
            '%',
            f"{100 * desc.at['E_or','mean']:.2g} +/- {100 * desc.at['E_or','95%CI']:.2g}", 
        ],
        [
            'Organs extravascular mean transit time',
            'min',
            f"{desc.at['T_e_or','mean'] / 60:.2g} +/- {desc.at['T_e_or','95%CI'] / 60:.2g}", 
        ],
        [
            'Kidneys extraction fractions',
            '%',
            f"{100 * desc.at['E_ki','mean']:.2g} +/- {100 * desc.at['E_ki','95%CI']:.2g}", 
        ],
        [
            'Liver artery and gut mean transit time',
            'sec',
            f"{desc.at['T_lag','mean']:.2g} +/- {desc.at['T_lag','95%CI']:.2g}", #f"{x:.2g}"
        ],
        [
            'Liver fraction of cardiac output',
            '%',
            f"{100 * desc.at['fCO_li','mean']:.2g} +/- {100 * desc.at['fCO_li','95%CI']:.2g}", 
        ],
        # [
        #     'Gut dispersion',
        #     '%',
        #     f"{100 * desc.at['Dg','mean'], 0)} +/- {100 * desc.at['Dg','95%CI'], 0)}", 
        # ],
        [
            'Liver extracellular volume fraction',
            '%',
            f"{100 * desc.at['v_e_li','mean']:.2g} +/- {100 * desc.at['v_e_li','95%CI']:.2g}", 
        ],
    ]

    os.makedirs(tablespath, exist_ok=True)
    file = os.path.join(tablespath, f'constants.csv')
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(file, index=False)