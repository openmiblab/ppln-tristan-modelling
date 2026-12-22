import os
from decimal import Decimal
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

import dcmri as dc
import pydmr
import pingouin as pg




def controls_drug_comparison(human_csv, outfile, test='welch', correction='holm'):
    """Test for differences between drugs in the effect on each parameter.

    For every gadoxetate measure and LFT, the per-subject effect
    (treatment - control) / control, in %, is compared across the three
    drug groups. The table has one row per parameter, one overall p-value,
    and one p-value for each pair of drugs.

    Args:
        human_csv: csv with the gadoxetate measures (as in
            controls_all_results_combined).
        outfile: path of the csv file to write.
        test: 'welch' (Welch's ANOVA overall, Welch's t-test pairwise;
            no equal-variance assumption, default), 'anova' (one-way ANOVA
            overall, Student's t-test pairwise) or 'kruskal' (Kruskal-Wallis
            overall, Mann-Whitney U pairwise; rank-based).
        correction: 'holm' (default) adjusts the three pairwise p-values of
            each parameter with the Holm method; None leaves them unadjusted.

    Returns:
        pd.DataFrame with columns 'parameter', 'p-value' (overall) and one
        column per pair of drugs.
    """
    if test not in ('welch', 'anova', 'kruskal'):
        raise ValueError("test must be 'welch', 'anova' or 'kruskal'")
    if correction not in ('holm', None):
        raise ValueError("correction must be 'holm' or None")

    groups = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    pairs = list(combinations(groups, 2))
    pair_labels = [f'{a} vs {b}' for a, b in pairs]

    # (label, control column, treatment column, scale)
    measures = [
        ('k_e2h (mL/min/100cm3)', 'k_1_e2h', 'ki_2_e2h', 6000),
        ('k_h2b (mL/min/100cm3)', 'k_1_h2b', 'k_2_h2b', 6000),
        ('AUC (mM*sec)', 'AUCC_1', 'AUCC_2', 1000),
        ('RE (%)', 'RE_1', 'RE_2', 100),
    ]
    lfts = [('ALT', 'ALT'), ('ALP', 'ALP'), ('Alb', 'Albumin'), ('Bil', 'Bilirubin')]

    def fmt_p(p):
        if pd.isna(p):
            return ''
        if p < 0.001:
            return '<0.001'
        return f'{p:.3f}'

    def per_subject(d, visit, parameter):
        sel = d[(d['study'] == visit) & (d['parameter'] == parameter)]
        return pd.to_numeric(sel['value'], errors='coerce').groupby(
            sel['subject']).mean()

    def effect_of(control, treatment):
        # Effect per subject in %, for subjects with both values
        both = pd.concat([control, treatment], axis=1, join='inner').dropna()
        return 100 * (both.iloc[:, 1] - both.iloc[:, 0]) / both.iloc[:, 0]

    def p_overall(data):
        """data: {drug: array of per-subject effects in %}."""
        if any(len(e) < 2 for e in data.values()):
            return float('nan')
        try:
            if test == 'anova':
                return stats.f_oneway(*data.values()).pvalue
            if test == 'kruskal':
                return stats.kruskal(*data.values()).pvalue
            
            df = pd.concat(
                [pd.DataFrame({'effect': e, 'drug': d}) for d, e in data.items()])
            return pg.welch_anova(data=df, dv='effect',
                                  between='drug')['p_unc'].iloc[0]
        except ValueError:
            # e.g. all values identical
            return float('nan')

    def p_pair(a, b):
        if len(a) < 2 or len(b) < 2:
            return float('nan')
        try:
            if test == 'kruskal':
                return stats.mannwhitneyu(a, b, alternative='two-sided').pvalue
            return stats.ttest_ind(a, b, equal_var=(test == 'anova')).pvalue
        except ValueError:
            return float('nan')

    def holm(pvals):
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

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    effects = {}  # parameter label -> {drug: Series of per-subject effects}
    units = {}    # LFT label -> units (taken from the first file that has them)

    for drug, study in groups.items():
        # Gadoxetate measures, from the human csv
        human = human_all.xs(study, level='study')
        for label, c_col, t_col, scale in measures:
            control = scale * human[c_col].astype(float)
            treatment = scale * human[t_col].astype(float)
            effects.setdefault(label, {})[drug] = effect_of(control, treatment)

        # Liver function tests, from the dmr file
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
            effects.setdefault(label, {})[drug] = effect_of(pre, post)
            if not units.get(label):
                units[label] = units_of(par)

    rows = []
    for label, by_drug in effects.items():
        data = {drug: e.dropna().to_numpy() for drug, e in by_drug.items()}
        name = f'{label} ({units[label]})' if units.get(label) else label

        raw = [p_pair(data[a], data[b]) for a, b in pairs]
        adjusted = holm(raw) if correction == 'holm' else raw

        row = {'parameter': name, 'p-value': fmt_p(p_overall(data))}
        for pair_label, p in zip(pair_labels, adjusted):
            row[pair_label] = fmt_p(p)
        rows.append(row)

    table = pd.DataFrame(rows, columns=['parameter', 'p-value'] + pair_labels)

    folder = os.path.dirname(outfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    table.to_csv(outfile, index=False, encoding='utf-8-sig')
    return table


def controls_all_results_combined(human_csv, outfile, sig=2):
    """Control vs treatment for gadoxetate measures and LFTs, healthy controls.

    Gadoxetate: first-visit vs second-visit value from the human csv.
    LFTs: LFT(0) vs LFT(1) in the 'drug' study.
    Effect: (treatment - control) / control per subject, in %.
    """
    groups = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    # (label, control column, treatment column, scale)
    measures = [
        ('k_e2h (mL/min/100cm3)', 'k_1_e2h', 'ki_2_e2h', 6000),
        ('k_h2b (mL/min/100cm3)', 'k_1_h2b', 'k_2_h2b', 6000),
        ('AUC (mM*sec)', 'AUCC_1', 'AUCC_2', 1000),
        ('RE (%)', 'RE_1', 'RE_2', 100),
    ]
    lfts = [('ALT', 'ALT'), ('ALP', 'ALP'), ('Alb', 'Albumin'), ('Bil', 'Bilirubin')]

    def fmt(x):
        # Round to `sig` significant figures, then write out without exponent
        return format(Decimal(f'{x:.{sig}g}'), 'f')

    def fmt_p(p):
        if pd.isna(p):
            return ''
        if p < 0.001:
            return '<0.001'
        return f'{p:.3f}'

    def mean_ci(vals):
        """mean (1.96 * standard error)"""
        vals = vals.dropna()
        if len(vals) < 2:
            return ''
        return f'{fmt(vals.mean())} ({fmt(1.96 * vals.sem())})'

    def per_subject(d, visit, parameter):
        sel = d[(d['study'] == visit) & (d['parameter'] == parameter)]
        return pd.to_numeric(sel['value'], errors='coerce').groupby(
            sel['subject']).mean()

    def make_row(drug, parameter, control, treatment):
        # Effect per subject in %, for subjects with both values
        both = pd.concat([control, treatment], axis=1, join='inner').dropna()
        effect = 100 * (both.iloc[:, 1] - both.iloc[:, 0]) / both.iloc[:, 0]

        # Is the mean percentage effect different from zero?
        p = (stats.ttest_1samp(effect, 0).pvalue
             if len(effect) >= 2 else float('nan'))

        return {
            'drug': drug,
            'parameter': parameter,
            'n': len(effect),
            'control': mean_ci(control),
            'treatment': mean_ci(treatment),
            'effect (%)': mean_ci(effect),
            'p-value': fmt_p(p),
        }

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    rows = []
    for drug, study in groups.items():
        # Gadoxetate measures, from the human csv
        human = human_all.xs(study, level='study')
        for label, c_col, t_col, scale in measures:
            control = scale * human[c_col].astype(float)
            treatment = scale * human[t_col].astype(float)
            rows.append(make_row(drug, label, control, treatment))

        # Liver function tests, from the dmr file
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
            rows.append(make_row(drug, f'{label} ({units_of(par)})', pre, post))

    table = pd.DataFrame(rows, columns=['drug', 'parameter', 'n', 'control',
                                        'treatment', 'effect (%)', 'p-value'])

    folder = os.path.dirname(outfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    table.to_csv(outfile, index=False, encoding='utf-8-sig')
    return table

def controls_all_gadoxetate_results(human_csv, outfile, sig=2):
    """Control vs treatment visit of the healthy controls, from the human csv.

    Control: first-visit value (k_1_e2h, ...). Treatment: second-visit value
    (ki_2_e2h, ...). Effect: (treatment - control) / control per subject, in %.
    """
    groups = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    # (label, control column, treatment column, scale)
    measures = [
        ('Uptake (mL/min/100cm3)', 'k_1_e2h', 'ki_2_e2h', 6000),
        ('Excretion (mL/min/100cm3)', 'k_1_h2b', 'k_2_h2b', 6000),
        ('AUC (mM*sec)', 'AUCC_1', 'AUCC_2', 1000),
        ('RE (%)', 'RE_1', 'RE_2', 100),
    ]

    def fmt(x):
        # Round to `sig` significant figures, then write out without exponent
        return format(Decimal(f'{x:.{sig}g}'), 'f')

    def fmt_p(p):
        if pd.isna(p):
            return ''
        if p < 0.001:
            return '<0.001'
        return f'{p:.3f}'

    def mean_ci(vals):
        """mean (1.96 * standard error)"""
        vals = vals.dropna()
        if len(vals) < 2:
            return ''
        return f'{fmt(vals.mean())} ({fmt(1.96 * vals.sem())})'

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    rows = []
    for drug, study in groups.items():
        human = human_all.xs(study, level='study')

        for label, c_col, t_col, scale in measures:
            control = scale * human[c_col].astype(float)
            treatment = scale * human[t_col].astype(float)

            # Effect per subject in %, for subjects with both values
            both = pd.concat([control, treatment], axis=1, join='inner').dropna()
            effect = 100 * (both.iloc[:, 1] - both.iloc[:, 0]) / both.iloc[:, 0]

            # Is the mean percentage effect different from zero?
            p = (stats.ttest_1samp(effect, 0).pvalue
                 if len(effect) >= 2 else float('nan'))

            rows.append({
                'drug': drug,
                'parameter': label,
                'n': len(effect),
                'control': mean_ci(control),
                'treatment': mean_ci(treatment),
                'effect (%)': mean_ci(effect),
                'p-value': fmt_p(p),
            })

    table = pd.DataFrame(rows, columns=['drug', 'parameter', 'n', 'control',
                                        'treatment', 'effect (%)', 'p-value'])

    folder = os.path.dirname(outfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    table.to_csv(outfile, index=False, encoding='utf-8-sig')
    return table

def controls_all_results(outfile, sig=2):
    """Pre/post LFTs in the drug study for the three healthy studies.

    Pre: LFT(0) in study 'drug'. Post: LFT(1) in study 'drug'.
    Effect: (post - pre) / pre per subject, in %.
    """
    groups = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    lfts = [('ALT', 'ALT'), ('ALP', 'ALP'), ('Alb', 'Albumin'), ('Bil', 'Bilirubin')]

    def fmt(x):
        # Round to `sig` significant figures, then write out without exponent
        return format(Decimal(f'{x:.{sig}g}'), 'f')

    def fmt_p(p):
        if pd.isna(p):
            return ''
        if p < 0.001:
            return '<0.001'
        return f'{p:.3f}'

    def mean_ci(vals):
        """mean (1.96 * standard error)"""
        vals = vals.dropna()
        if len(vals) < 2:
            return ''
        return f'{fmt(vals.mean())} ({fmt(1.96 * vals.sem())})'

    def per_subject(d, visit, parameter):
        sel = d[(d['study'] == visit) & (d['parameter'] == parameter)]
        return pd.to_numeric(sel['value'], errors='coerce').groupby(
            sel['subject']).mean()

    rows = []
    for drug, study in groups.items():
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

            # Effect per subject in %, for subjects with both values
            both = pd.concat([pre, post], axis=1, join='inner').dropna()
            effect = 100 * (both.iloc[:, 1] - both.iloc[:, 0]) / both.iloc[:, 0]

            # Is the mean percentage effect different from zero?
            p = (stats.ttest_1samp(effect, 0).pvalue
                 if len(effect) >= 2 else float('nan'))

            rows.append({
                'drug': drug,
                'parameter': f'{label} ({units_of(par)})',
                'control': mean_ci(pre),
                'treatment': mean_ci(post),
                'effect (%)': mean_ci(effect),
                'p-value': fmt_p(p),
            })

    table = pd.DataFrame(rows, columns=['drug', 'parameter', 'control', 'treatment',
                                        'effect (%)', 'p-value'])

    folder = os.path.dirname(outfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    table.to_csv(outfile, index=False, encoding='utf-8-sig')
    return table


def controls_visit_comparison(outfile, sig=2):
    """Control-visit vs drug-visit baseline LFTs for the three healthy studies.

    Control value: LFT(1) in study 'control'.
    Drug-study value: LFT(0) in study 'drug' (before drug administration).
    """
    groups = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    lfts = [('ALT', 'ALT'), ('ALP', 'ALP'), ('Alb', 'Albumin'), ('Bil', 'Bilirubin')]

    def fmt(x):
        # Round to `sig` significant figures, then write out without exponent
        return format(Decimal(f'{x:.{sig}g}'), 'f')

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
        return f'{fmt(vals.mean())} ({fmt(vals.std())})'

    def ttest_paired(first, second):
        """Paired t-test on subjects present in both series."""
        both = pd.concat([first, second], axis=1, join='inner').dropna()
        if len(both) < 2:
            return float('nan')
        return stats.ttest_rel(both.iloc[:, 0], both.iloc[:, 1]).pvalue

    def per_subject(d, visit, parameter):
        sel = d[(d['study'] == visit) & (d['parameter'] == parameter)]
        return pd.to_numeric(sel['value'], errors='coerce').groupby(
            sel['subject']).mean()

    rows = []
    for drug, study in groups.items():
        file = dc.fetch(study)
        d = pydmr.read(file, 'pandas')['pars']
        info = pydmr.read(file)['data']

        def units_of(par):
            for key in (par, f'{par}(0)', f'{par}(1)'):
                if key in info:
                    return info[key][1]
            return ''

        for par, label in lfts:
            control = per_subject(d, 'control', f'{par}(1)')
            drug_pre = per_subject(d, 'drug', f'{par}(0)')
            rows.append({
                'drug': drug,
                'parameter': f'{label} ({units_of(par)})',
                'control': summarise(control),
                'treatment': summarise(drug_pre),
                'p-value': fmt_p(ttest_paired(control, drug_pre)),
            })

    table = pd.DataFrame(rows, columns=['drug', 'parameter', 'control', 'treatment', 'p-value'])

    folder = os.path.dirname(outfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    table.to_csv(outfile, index=False, encoding='utf-8-sig')
    return table




def controls_summary(human_csv, outfile, sig=2, test='anova'):
    """Demographics, baseline LFTs, and baseline gadoxetate metrics of the three healthy control groups.

    test : 'anova' (one-way ANOVA on the means) or 'kruskal' (rank-based).
    """
    if test not in ('anova', 'kruskal'):
        raise ValueError("test must be 'anova' or 'kruskal'")

    groups = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }

    # (label, baseline/control column in human_csv, scale)
    baseline_measures = [
        ('k_e2h (mL/min/100cm3)', 'k_1_e2h', 6000),
        ('k_h2b (mL/min/100cm3)', 'k_1_h2b', 6000),
        ('AUC (mM*sec)', 'AUCC_1', 1000),
        ('RE (%)', 'RE_1', 100),
    ]

    def fmt(x):
        # Round to `sig` significant figures, then write out without exponent
        return format(Decimal(f'{x:.{sig}g}'), 'f')

    def fmt_p(p):
        if pd.isna(p):
            return ''
        if p < 0.001:
            return '<0.001'
        return f'{p:.3f}'

    def summarise(vals):
        vals = pd.Series(vals).dropna()
        if len(vals) == 0:
            return ''
        return f'{fmt(vals.mean())} ({fmt(vals.std())})'

    def p_groups(samples):
        """Test whether the group means/distributions differ (needs >= 2 groups with n >= 2)."""
        cleaned = [pd.Series(s).dropna().astype(float) for s in samples]
        cleaned = [s for s in cleaned if len(s) >= 2]
        if len(cleaned) < 2:
            return float('nan')
        if test == 'kruskal':
            return stats.kruskal(*cleaned).pvalue
        return stats.f_oneway(*cleaned).pvalue

    # Load each healthy study separately
    pars, infos = {}, {}
    for name, study in groups.items():
        file = dc.fetch(study)
        pars[name] = pydmr.read(file, 'pandas')['pars']
        infos[name] = pydmr.read(file)['data']

    def units_of(par):
        for info in infos.values():
            for key in (par, f'{par}(0)'):
                if key in info:
                    return info[key][1]
        return ''

    def per_subject(name, parameter, scl=1):
        d = pars[name]
        return scl * (
            d.loc[d['parameter'] == parameter]
            .groupby('subject')['value']
            .mean()
            .astype(float)
        )

    def new_row(label, samples):
        row = {'parameter': label}
        for name, s in samples.items():
            row[name] = summarise(s)
        row['p'] = fmt_p(p_groups(list(samples.values())))
        return row

    rows = []

    # Count: number of subjects per group
    n_row = {'parameter': 'n'}
    for name in groups:
        n_row[name] = pars[name]['subject'].nunique()
    n_row['p'] = '-'
    rows.append(n_row)

    # Demographics
    def add_demographic(par, label, scl=1, unit=None):
        samples = {name: per_subject(name, par, scl) for name in groups}
        unit = units_of(par) if unit is None else unit
        rows.append(new_row(f'{label} ({unit})', samples))

    add_demographic('Age', 'Age')
    add_demographic('Sex', 'Male', 100, '%')
    add_demographic('BMI', 'BMI')
    add_demographic('Weight', 'Weight')
    add_demographic('eGFR', 'eGFR')

    # Liver function tests (baseline value, parameter(0))
    def add_lft(par, label):
        samples = {name: per_subject(name, f'{par}(0)') for name in groups}
        rows.append(new_row(f'{label} ({units_of(par)})', samples))

    add_lft('ALT', 'ALT')
    add_lft('ALP', 'ALP')
    add_lft('Alb', 'Albumin')
    add_lft('Bil', 'Bilirubin')

    # Baseline / control gadoxetate metrics from human_csv
    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])
    humans = {
        name: human_all.xs(study, level='study')
        for name, study in groups.items()
    }

    for label, col, scale in baseline_measures:
        samples = {
            name: (scale * humans[name][col].astype(float)).groupby(level=0).mean()
            for name in groups
        }
        rows.append(new_row(label, samples))

    table = pd.DataFrame(rows, columns=['parameter', *groups, 'p'])

    folder = os.path.dirname(outfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    table.to_csv(outfile, index=False, encoding='utf-8-sig')
    return table

def _controls_summary(outfile, sig=2, test='anova'):
    """Demographics and LFTs of the three healthy control groups.

    test : 'anova' (one-way ANOVA on the means) or 'kruskal' (rank-based).
    """
    groups = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }

    def fmt(x):
        # Round to `sig` significant figures, then write out without exponent
        return format(Decimal(f'{x:.{sig}g}'), 'f')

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
        return f'{fmt(vals.mean())} ({fmt(vals.std())})'

    def p_groups(samples):
        """Test whether the group means differ (needs >= 2 groups with n >= 2)."""
        samples = [s.dropna() for s in samples]
        samples = [s for s in samples if len(s) >= 2]
        if len(samples) < 2:
            return float('nan')
        if test == 'kruskal':
            return stats.kruskal(*samples).pvalue
        return stats.f_oneway(*samples).pvalue

    # Load each healthy study separately
    pars, infos = {}, {}
    for name, study in groups.items():
        file = dc.fetch(study)
        pars[name] = pydmr.read(file, 'pandas')['pars']
        infos[name] = pydmr.read(file)['data']

    def units_of(par):
        for info in infos.values():
            for key in (par, f'{par}(0)'):
                if key in info:
                    return info[key][1]
        return ''

    def per_subject(name, parameter, scl=1):
        d = pars[name]
        return scl * (d.loc[d['parameter'] == parameter]
                      .groupby('subject')['value'].mean().astype(float))

    def new_row(label, samples):
        row = {'parameter': label}
        for name, s in samples.items():
            row[name] = summarise(s)
        row['p'] = fmt_p(p_groups(list(samples.values())))
        return row

    rows = []

    # Count: number of subjects per group
    n_row = {'parameter': 'n'}
    for name in groups:
        n_row[name] = pars[name]['subject'].nunique()
    n_row['p'] = '-'
    rows.append(n_row)

    # Demographics
    def add_demographic(par, label, scl=1, unit=None):
        samples = {name: per_subject(name, par, scl) for name in groups}
        unit = units_of(par) if unit is None else unit
        rows.append(new_row(f'{label} ({unit})', samples))

    add_demographic('Age', 'Age')
    add_demographic('Sex', 'Male', 100, '%')
    add_demographic('BMI', 'BMI')
    add_demographic('Weight', 'Weight')
    add_demographic('eGFR', 'eGFR')

    # Liver function tests (baseline value, parameter(0))
    def add_lft(par, label):
        samples = {name: per_subject(name, f'{par}(0)') for name in groups}
        rows.append(new_row(f'{label} ({units_of(par)})', samples))

    add_lft('ALT', 'ALT')
    add_lft('ALP', 'ALP')
    add_lft('Alb', 'Albumin')
    add_lft('Bil', 'Bilirubin')

    table = pd.DataFrame(rows, columns=['parameter', *groups, 'p'])

    folder = os.path.dirname(outfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    table.to_csv(outfile, index=False, encoding='utf-8-sig')
    return table




def diurnal_variations(human_csv, outfile, sig=2, scale=6000):
    """Compare ki and kf (e2h) at the control and treatment visits.

    Control visit: ki_1_e2h vs kf_1_e2h. Treatment visit: ki_2_e2h vs kf_2_e2h.
    p-value: paired t-test of ki vs kf on the same subjects.
    """
    groups = {
        'Rifampicin': 'tristan_humans_healthy_rifampicin',
        'Ciclosporin': 'tristan_humans_healthy_ciclosporin',
        'Metformin': 'tristan_humans_healthy_metformin',
    }
    # (visit label, ki column, kf column)
    visits = [
        ('control', 'ki_1_e2h', 'kf_1_e2h'),
        ('treatment', 'ki_2_e2h', 'kf_2_e2h'),
    ]

    def fmt(x):
        # Round to `sig` significant figures, then write out without exponent
        return format(Decimal(f'{x:.{sig}g}'), 'f')

    def fmt_p(p):
        if pd.isna(p):
            return ''
        if p < 0.001:
            return '<0.001'
        return f'{p:.3f}'

    def mean_ci(vals):
        """mean (1.96 * standard error)"""
        vals = vals.dropna()
        if len(vals) < 2:
            return ''
        return f'{fmt(vals.mean())} ({fmt(1.96 * vals.sem())})'

    human_all = pd.read_csv(human_csv, index_col=['subject', 'study'])

    rows = []
    for drug, study in groups.items():
        human = human_all.xs(study, level='study')

        for visit, ki_col, kf_col in visits:
            ki = scale * human[ki_col].astype(float)
            kf = scale * human[kf_col].astype(float)

            # Subjects with both values
            both = pd.concat([ki, kf], axis=1, join='inner').dropna()

            p = (stats.ttest_rel(both.iloc[:, 0], both.iloc[:, 1]).pvalue
                 if len(both) >= 2 else float('nan'))

            rows.append({
                'drug': drug,
                'visit': visit,
                'n': len(both),
                'ki (mL/min/100cm3)': mean_ci(ki),
                'kf (mL/min/100cm3)': mean_ci(kf),
                'p-value': fmt_p(p),
            })

    table = pd.DataFrame(rows, columns=['drug', 'visit', 'n', 'ki (mL/min/100cm3)',
                                        'kf (mL/min/100cm3)', 'p-value'])

    folder = os.path.dirname(outfile)
    if folder:
        os.makedirs(folder, exist_ok=True)
    table.to_csv(outfile, index=False, encoding='utf-8-sig')
    return table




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