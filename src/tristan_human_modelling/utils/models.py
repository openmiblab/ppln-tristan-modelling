import os
import logging

import numpy as np
import dcmri as dc

# Note: 36 = 18 x 2 free parameters of original study (Radiology)
# s02a, s02l, BAT2, BAT CO Thl Dhl To Eo Toe Eb Te De ve khei khef Thi Thf
# Now down to 20. by:
# -- Joint fitting of baseline and drug data: cuts 10 (CO Thl Dhl To Eo Toe Eb Te De ve)
# -- Deriving scaling factor: cuts 4 parameters (s02a, s02l x 2)
# -- Fixing excretion rate per visit: cuts 2 (Thf, Thi)


CONFIG = {
    'heartlung': 'chain',          # Smoother first pass data
    'organs': '2cxm',              # Long acquisition times reveal extravasation
    'lagut': 'comp',
    #'lagut': 'plucom',
    'liver': '1I-IC',              # Intracellular agent
    'baseline': 'measured',        # Data are available on precontrast T1
    'sequence': 'ZTE-3D-SPGR-SS',  # Echo times are assumed to be zero
    't2s_relaxation_ao': None,     # No T2* relaxation with TE=0
    't2s_relaxation_li': None,     # No T2* relaxation with TE=0
    'calibrate': True,             # Derive signal scaling factor from data
    'trigger': True,               # Signals are retrospectively triggered
    'estimate_bat': 'ttp',         # Use the dedicated BAT estimator
}


#Shared parameters between drug an control visit
INIT = {
    'dt': 0.1, 
    'dose_tolerance': 0.01,
    'H': 0.45,

    'fCO_li': 0.20,
    'CO': 100,
    'T_hl': 10,
    'D_hl': 0.05,
    'T_b_or': 5,
    'E_or': 0.25,
    'E_ki': 0.1,
    'T_e_or': 120,
    'T_lag': 30,
    'v_e_li': 0.25,

    'E_li': 0.1,
    'T_h': 4 * 60 * 60,
}
FREE = {
    'BAT': (-30, 30),

    'fCO_li': (0.01, 0.99),
    'CO': (20, 200),
    'T_hl': (0, 30),
    'D_hl': (0.01, 0.99),
    'T_b_or': (2, 60),
    'T_e_or': (0, 600), 
    'E_or': (0.01, 0.5),
    'E_ki': (0.01, 0.5),
    'T_lag': (0, 120),
    'v_e_li': (0.01, 0.5),

    'E_li': (0, 1),
    'T_h': (600, 6 * 60 * 60),
}


def one_scan_controls(subj, data, subjects, dir_results):
    config = CONFIG
    data |= INIT
    data['pfree'] = FREE 

    model = dc.InverseAortaLiver(**config)
    study = subjects[subj]
    return _fit_model(subj, data, dir_results, model, study, scans=1)


def two_scan_controls(subj, data, subjects, dir_results, dir_results_one_scan):
    config = CONFIG | {
        'bolus': 'dual',           # Two independent injections performed
        'non_stationary': 'U',     # Uptake rate changes during the course of the experiment
        'estimate_bat': 'dual',    # If initialized with first scan fit, only 2nd bat's from each scan are fitted
    }
    data |= INIT | { 
        'Ei_li': INIT['E_li'],
        'Ef_li': INIT['E_li'],
    }
    data['pfree'] = FREE | {
        'BAT_1': FREE['BAT'],
        'BAT_2': FREE['BAT'],
        'Ei_li': FREE['E_li'],
        'Ef_li': FREE['E_li'],
    }

    # Initialize with one-scan model results
    model_one_scan = dc.InverseAortaLiver(**CONFIG)
    pars_one_scan = os.path.join(dir_results_one_scan, 'Pars', subj + '.dmr')
    results_one_scan, _, _ = model_one_scan.load(pars_one_scan)
    data |= results_one_scan['popt'] 
    data |= { 
        'BAT_1': data['BAT'], #bat in one scan is bat 1 in two scan
        'Ei_li': data['E_li'],
        'Ef_li': data['E_li'],
    }

    # Ad-hoc solution for one case LDS-003 without a second dose at control visit
    # Since there is no second dose, the estimates of uptake and excretion cannot be 
    # improved from the one-scan results so we fix them. Also there is no point 
    # in fitting for BAT_2
    if data['dose_2'] == 0:
        fix = ['Ei_li', 'Ef_li', 'T_h', 'BAT_2']
        data['pfree'] = {k: v for k, v in data['pfree'].items() if k not in fix}

    model = dc.InverseAortaLiverSplit(**config)
    study = subjects[subj]
    return _fit_model(subj, data, dir_results, model, study, scans=2)


def one_scan(subj, data, subjects, dir_results):
    config = CONFIG
    data |= INIT | { 
        'E_1_li': INIT['E_li'],
        'E_2_li': INIT['E_li'],
        'T_1_h': INIT['T_h'],
        'T_2_h': INIT['T_h'],
    }
    data['pfree'] = FREE | {
        'BAT_1': FREE['BAT'],
        'BAT_2': FREE['BAT'],
        'E_1_li': FREE['E_li'],
        'E_2_li': FREE['E_li'],
        'T_1_h': FREE['T_h'],
        'T_2_h': FREE['T_h'],
    }
    model = dc.InverseAortaLiverDrug(**config)
    study = subjects[subj]
    return _fit_model(subj, data, dir_results, model, study, scans=1)


def two_scan(subj, data, subjects, dir_results, dir_results_one_scan=None):
    config = CONFIG | {
        'bolus': 'dual',           # Two independent injections performed
        'non_stationary': 'U',     # Uptake rate changes during the course of the experiment
        'estimate_bat': 'dual',    # If initialized with first scan fit, only 2nd bat's from each scan are fitted
    }
    data |= INIT | { 
        'Ei_1_li': INIT['E_li'],
        'Ei_2_li': INIT['E_li'],
        'Ef_1_li': INIT['E_li'],
        'Ef_2_li': INIT['E_li'],
        'T_1_h': INIT['T_h'],
        'T_2_h': INIT['T_h'],
    }
    data['pfree'] = FREE | {
        'BAT_1': FREE['BAT'],
        'BAT_2': FREE['BAT'],
        'BAT_3': FREE['BAT'],
        'BAT_4': FREE['BAT'],
        'Ei_1_li': FREE['E_li'],
        'Ei_2_li': FREE['E_li'],
        'Ef_1_li': FREE['E_li'],
        'Ef_2_li': FREE['E_li'],
        'T_1_h': FREE['T_h'],
        'T_2_h': FREE['T_h'],
    }
    study = subjects[subj]
    model = dc.InverseAortaLiverSplitDrug(**config)

    # Initialize with one-scan model results
    model_one_scan = dc.InverseAortaLiverDrug(**CONFIG)
    pars_one_scan = os.path.join(dir_results_one_scan, 'Pars', subj + '.dmr')
    results_one_scan, _, _ = model_one_scan.load(pars_one_scan)
    data |= results_one_scan['popt'] 
    data |= { 
        'BAT_3': data['BAT_2'], #bat 2 in one scan is bat 3 in two scan
        'Ei_1_li': data['E_1_li'],
        'Ei_2_li': data['E_2_li'],
        'Ef_1_li': data['E_1_li'],
        'Ef_2_li': data['E_2_li'],
    }

    # Ad-hoc solution for one case LDS-003 without a second dose at control visit
    # Since there is no second dose, the estimates of uptake and excretion cannot be 
    # improved from the one-scan results so we fix them. Also there is no point 
    # in fitting for BAT_2
    if data['dose_2'] == 0:
        fix = ['Ei_1_li', 'Ef_1_li', 'T_1_h', 'BAT_2']
        data['pfree'] = {k: v for k, v in data['pfree'].items() if k not in fix}

    # Fit
    return _fit_model(subj, data, dir_results, model, study, scans=2)



def _fit_model(subj, data, dir_results, model, study, scans=None, **kwargs):

    # Prepare output files
    pars_path = os.path.join(dir_results, 'Pars')
    pars_file = os.path.join(pars_path, subj + '.dmr')
    os.makedirs(pars_path, exist_ok=True)

    if os.path.exists(pars_file + '.zip'):
        return

    logging.info(f"Training subject {subj}")

    try:
        result = model(data, verbose=2, **kwargs)
        logging.info(f"Success training subject {subj}")
    except:
        logging.exception(f"Failed training subject {subj}")
        return False

    model.save(result, pars_file, subj=subj, study=study)

    _plot_model_fit(subj, data, dir_results, dir_results, model, scans=scans)

    return True

def plot_one_scan_controls(subj, data, dir_results, dir_plots):
    config = CONFIG
    data |= INIT 
    model = dc.InverseAortaLiver(**config)

    return _plot_model_fit(subj, data, dir_results, dir_plots, model, scans=1)


def plot_two_scan_controls(subj, data, dir_results, dir_plots):
    config = CONFIG | {
        'bolus': 'dual',             
        'non_stationary': 'U',        
        'estimate_bat': 'dual',
    }
    data |= INIT
    model = dc.InverseAortaLiverSplit(**config)

    return _plot_model_fit(subj, data, dir_results, dir_plots, model,  scans=2)

def plot_one_scan(subj, data, dir_results, dir_plots):
    config = CONFIG
    data |= INIT 
    model = dc.InverseAortaLiverDrug(**config)

    return _plot_model_fit(subj, data, dir_results, dir_plots, model, scans=1)


def plot_two_scan(subj, data, dir_results, dir_plots):
    config = CONFIG | {
        'bolus': 'dual',             
        'non_stationary': 'U',        
        'estimate_bat': 'dual',
    }
    data |= INIT
    model = dc.InverseAortaLiverSplitDrug(**config)

    return _plot_model_fit(subj, data, dir_results, dir_plots, model,  scans=2)


def _plot_model_fit(subj, data, dir_results, dir_plots, model, scans=None):

    pars_path = os.path.join(dir_results, 'Pars')
    pars_file = os.path.join(pars_path, subj + '.dmr')
    if not os.path.exists(pars_file + '.zip'):
        return

    # Prepare output files
    plot_path = os.path.join(dir_plots,  'Plots')
    pcov_path = os.path.join(dir_plots, 'Cov')
    pvar_path = os.path.join(dir_plots, 'Sdev')
    os.makedirs(plot_path, exist_ok=True)
    os.makedirs(pcov_path, exist_ok=True)
    os.makedirs(pvar_path, exist_ok=True)

    plot_file_all = os.path.join(plot_path, subj + '.png')
    plot_file_init = os.path.join(plot_path, subj + '_first_pass.png')
    plot_file_2nd = os.path.join(plot_path, subj + '_second_pass.png')
    plot_file_pcov = os.path.join(pcov_path, subj + '.png')
    plot_file_pvar = os.path.join(pvar_path, subj + '.png')

    logging.info(f"Plotting subject {subj}")

    try:
        result, _, _ = model.load(pars_file)
    except:
        logging.exception(f"Failed plotting subject {subj}")
        return False

    model.plot(data, result, fname=plot_file_all, show=False)
    
    if scans==2:
        if 'tS_4_ao' in data:
            xlim = {1: [0, 5 * 60], 2: [0, 5 * 60]}
            model.plot(data, result, fname=plot_file_init, show=False, xlim=xlim)

            x1, x2 = data['tS_2_ao'][0], data['tS_4_ao'][0]
            xlim = {1: [x1, x1 + 15 * 60], 2: [x2, x2 + 15 * 60]}
            model.plot(data, result, fname=plot_file_2nd, show=False, xlim=xlim)
        else:
            xlim = [0, 5 * 60]
            model.plot(data, result, fname=plot_file_init, show=False, xlim=xlim)

            x1 = data['tS_2_ao'][0]
            xlim = [x1, x1 + 15 * 60]
            model.plot(data, result, fname=plot_file_2nd, show=False, xlim=xlim)
    else:
        model.plot(data, result, fname=plot_file_init, show=False, xlim=[0, 5 * 60])

    model.plot_pcov(result, plot_file_pcov, show=False, vmin=-0.01, vmax=0.01)
    model.plot_pvar(result, plot_file_pvar, show=False, xlim=[-3, 3])

    logging.info(f"Success plotting subject {subj}")
    return True