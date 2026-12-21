import os
import logging
import sys

from joblib import Parallel, delayed

import dcmri as dc
from miblab.pipe import run_stage

import tristan_human_modelling.utils.models as models


PIPELINE = 'human_modelling'

def run(build, logfile):
    dir_input = os.path.join(build, PIPELINE, 'stage_1_modelfit')
    dir_output = os.path.join(build, PIPELINE, 'stage_2_plotdata')
    for scans in [[1], [1,2]]:
        for group in ['controls_scans', 'scans']:
            dir_input_scans = os.path.join(dir_input, f"{group}_{len(scans)}")
            dir_output_scans = os.path.join(dir_output, f"{group}_{len(scans)}")
            visits=['control', 'drug'] if group=='scans' else ['control']
            data = dc.load_tristan_humans(scans=scans, visits=visits)
            success = Parallel(n_jobs=-1)(delayed(plot_subject)(subj, data, dir_input_scans, dir_output_scans, logfile, scans, group) for subj in data.keys())
            # success = [plot_subject(subj, data, dir_input_scans, dir_output_scans, logfile, scans, group) for subj in data.keys()]

            logging.info(f"--- {len(scans)} scans --- ")
            success = [s for s in success if s is not None]
            if success == []:
                logging.info(f"Found all results on disk. Nothing else to do here.")
            else:
                logging.info(f"Successfully plotted {sum(success)} / {len(success)} cases.")


def plot_subject(subj, data, dir_input, dir_output, logfile, scans, group):
    # Re-initialize logging inside the child process
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(logfile),
            logging.StreamHandler(sys.stdout),
        ],
        force=True # Required to ensure the child process adopts this
    )
    plot_func = {
        (1, 'scans'): models.plot_one_scan,
        (2, 'scans'): models.plot_two_scan,
        (1, 'controls_scans'): models.plot_one_scan_controls,
        (2, 'controls_scans'): models.plot_two_scan_controls,
    }
    return plot_func[len(scans), group](subj, data[subj], dir_input, dir_output)
    # if len(scans)==1 and group == 'scans':
    #     return models.plot_one_scan(subj, data[subj], dir_input, dir_output) 
    # if len(scans)==1 and group == 'controls_scans':
    #     return models.plot_one_scan_controls(subj, data[subj], dir_input, dir_output) 
    # if len(scans)==2 and group == 'scans':
    #     return models.plot_two_scan(subj, data[subj], dir_input, dir_output) 
    # if len(scans)==2 and group == 'controls_scans':
    #     return models.plot_two_scan_controls(subj, data[subj], dir_input, dir_output) 



if __name__ == '__main__':
    build = r"C:\Users\md1spsx\Documents\Data\tristan"
    run_stage(run, build, PIPELINE, __file__)