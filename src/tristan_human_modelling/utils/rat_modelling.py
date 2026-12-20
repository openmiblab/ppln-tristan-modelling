import os
from pathlib import Path

import numpy as np
import pandas as pd
import dcmri as dc
import pydmr


# Original approach with fixed AIF

def get_data(study, subject, visit):

    # --- Load the data
    data = dc.load_tristan_rats(study, subject, visit)

    # --- Define time points for simulation
    dt = 0.5
    tmax = np.amax(data['tS_li']) + 120
    t = np.arange(0, tmax, dt)

    # --- Constants
    const = {
        'ci_li': dc.aif_tristan_rat(t, BAT=data['BAT'], duration=data['duration']),
        'dt': dt,
        'H': 0.418, 
        'k_e2h': 0.0147,
        'v_e_li': 0.23,
        'v_li': 1.0,
        'T_h': 30 * 60, # ADDED!!!
        'pfree': {'k_e2h':[0, 1], 'T_h': [0, 60 * 60]},
    }

    return data | const


def compute_all_results(dir_output, filename, project = 'tristan_rats_healthy_six_drugs'):
    plot_path = os.path.join(dir_output,  'Plots')
    os.makedirs(plot_path, exist_ok=True)

    csv_file = os.path.join(dir_output, filename)

    # --- Configure the model
    liver = dc.InverseLiver().set({'kinetics':'1I-IC-HF', 'calibrate':True})

    # --- Fit all datasets and save results in a list
    records = []
    for file in dc.fetch(project):
        data = pydmr.read(file, 'nest')
        for subj, visits in data['rois'].items():
            for visit in visits:
                study = Path(file).stem[:-4]
                inputs = get_data(study, subj, visit)
                result = liver.run(inputs) 

                plot_file = os.path.join(plot_path, subj + '.png')
                liver.plot(inputs, result, fname=plot_file, show=False)

                visit_data = data['pars'][subj][visit]
                for parameter, value in result['popt'].items():
                    records.append({
                        'subject': subj,
                        'study': visit_data['study'],
                        'visit': visit_data['visit'],
                        'parameter': parameter,
                        'value': value,
                    })

    # --- Return as a dataframe for analysis
    result = pd.DataFrame(records)
    result.to_csv(csv_file)



# New approach with k_e2h dependent AIF


def get_data_whole_body(study, subject, visit):

    # --- Load the data
    data = dc.load_tristan_rats(study, subject, visit)

    # --- Constants
    const = {
        'tmax': np.amax(data['tS_li']) + 120,
        'dt': 0.5,
        'H': 0.418, 
        'k_e2h': 0.0147,
        'v_e_li': 0.23,
        'v_li': 1.0,
        'T_h': 30 * 60, # ADDED!!!
        'pfree': {'k_e2h':[0, 1], 'T_h': [0, 60 * 60]},
    }

    return data | const


def compute_all_results_whole_body(dir_output, filename, project = 'tristan_rats_healthy_six_drugs'):
    plot_path = os.path.join(dir_output,  'Plots')
    os.makedirs(plot_path, exist_ok=True)

    csv_file = os.path.join(dir_output, filename)

    # --- Configure the model
    liver = dc.InverseLiver().set({'kinetics':'1I-IC-HF', 'calibrate':True, 'input':'tristan_rat'})

    # --- Fit all datasets and save results in a list
    records = []
    for file in dc.fetch(project):
        data = pydmr.read(file, 'nest')
        for subj, visits in data['rois'].items():
            for visit in visits:
                study = Path(file).stem[:-4]
                inputs = get_data_whole_body(study, subj, visit)
                result = liver.run(inputs) 

                plot_file = os.path.join(plot_path, subj + '.png')
                liver.plot(inputs, result, fname=plot_file, show=False)

                visit_data = data['pars'][subj][visit]
                for parameter, value in result['popt'].items():
                    records.append({
                        'subject': subj,
                        'study': visit_data['study'],
                        'visit': visit_data['visit'],
                        'parameter': parameter,
                        'value': value,
                    })

    # --- Return as a dataframe for analysis
    result = pd.DataFrame(records)
    result.to_csv(csv_file)

