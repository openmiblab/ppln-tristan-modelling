import os
import logging
import sys


from joblib import Parallel, delayed


import dcmri as dc
from miblab.pipe import run_stage

from tristan_human_modelling.utils import models, rat_modelling

PIPELINE = 'human_modelling'



def run(build, logfile):
    run_one_scan_drug_effect(build, logfile)
    run_two_scans_drug_effect(build, logfile)
    run_one_scan_controls(build, logfile)
    run_two_scan_controls(build, logfile)
    run_six_drugs_rat_study(build, logfile)


def run_six_drugs_rat_study(build, logfile):
    dir_output = os.path.join(build, PIPELINE, 'stage_1_modelfit', 'rats')

    # Original version with fixed AIF
    # rat_modelling.compute_all_results(dir_output, 'six_drugs_results.csv')

    # New version with variable AIF
    rat_modelling.compute_all_results_whole_body(dir_output, 'six_drugs_results.csv')


def run_one_scan_controls(build, logfile):
    # LDS 1-5, SHF 7, 10, 16
    dir_output = os.path.join(build, PIPELINE, 'stage_1_modelfit')
    subjects = dc.load_tristan_human_subjects()

    scans = [1]

    dir_results = os.path.join(dir_output, f"controls_scans_{len(scans)}")
    data = dc.load_tristan_humans(scans=scans, visits=['control'])

    logging.info(f"--- started fitting {len(scans)} scans (controls) --- ")

    success = Parallel(n_jobs=-1)(delayed(train_subject_one_scan_controls)(subj, data, subjects, dir_results, logfile) for subj in data.keys())
    #success = [train_subject_one_scan_controls(subj, data, subjects, dir_results, logfile) for subj in data.keys()]

    logging.info(f"--- finished fitting {len(scans)} scans (controls) --- ")
    success = [s for s in success if s is not None]
    if success == []:
        logging.info(f"Found all results on disk. Nothing else to do here.")
    else:
        logging.info(f"Successfully trained {sum(success)} / {len(success)} cases.")


def run_two_scan_controls(build, logfile):
    dir_output = os.path.join(build, PIPELINE, 'stage_1_modelfit')
    subjects = dc.load_tristan_human_subjects()

    scans = [1,2]

    dir_results = os.path.join(dir_output, f"controls_scans_{len(scans)}")
    dir_results_one_scan = os.path.join(dir_output, f"controls_scans_1")
    data = dc.load_tristan_humans(scans=scans, visits=['control'])

    logging.info(f"--- started fitting {len(scans)} scans (controls) --- ")

    success = Parallel(n_jobs=-1)(delayed(train_subject_two_scan_controls)(subj, data, subjects, dir_results, logfile, dir_results_one_scan) for subj in data.keys())
    #success = [train_subject_two_scan_controls(subj, data, subjects, dir_results, logfile, dir_results_one_scan) for subj in data.keys()]

    logging.info(f"--- finished fitting {len(scans)} scans (controls) --- ")
    success = [s for s in success if s is not None]
    if success == []:
        logging.info(f"Found all results on disk. Nothing else to do here.")
    else:
        logging.info(f"Successfully trained {sum(success)} / {len(success)} cases.")


def run_one_scan_drug_effect(build, logfile):
    dir_output = os.path.join(build, PIPELINE, 'stage_1_modelfit')
    subjects = dc.load_tristan_human_subjects()

    scans = [1]

    dir_results = os.path.join(dir_output, f"scans_{len(scans)}")
    data = dc.load_tristan_humans(scans=scans)

    logging.info(f"--- started fitting {len(scans)} scans --- ")

    success = Parallel(n_jobs=-1)(delayed(train_subject_one_scan)(subj, data, subjects, dir_results, logfile) for subj in data.keys())
    #success = [train_subject_one_scan(subj, data, subjects, dir_results, logfile) for subj in data.keys()]

    logging.info(f"--- finished fitting {len(scans)} scans --- ")
    success = [s for s in success if s is not None]
    if success == []:
        logging.info(f"Found all results on disk. Nothing else to do here.")
    else:
        logging.info(f"Successfully trained {sum(success)} / {len(success)} cases.")


def run_two_scans_drug_effect(build, logfile):
    dir_output = os.path.join(build, PIPELINE, 'stage_1_modelfit')
    subjects = dc.load_tristan_human_subjects()

    scans = [1, 2]

    dir_results = os.path.join(dir_output, f"scans_{len(scans)}")
    dir_results_one_scan = os.path.join(dir_output, f"scans_1")
    data = dc.load_tristan_humans(scans=scans)

    logging.info(f"--- started fitting {len(scans)} scans --- ")

    success = Parallel(n_jobs=-1)(delayed(train_subject_two_scans)(subj, data, subjects, dir_results, logfile, dir_results_one_scan) for subj in data.keys())
    #success = [train_subject_two_scans(subj, data, subjects, dir_results, logfile, dir_results_one_scan) for subj in data.keys()]

    logging.info(f"--- finished fitting {len(scans)} scans --- ")
    success = [s for s in success if s is not None]
    if success == []:
        logging.info(f"Found all results on disk. Nothing else to do here.")
    else:
        logging.info(f"Successfully trained {sum(success)} / {len(success)} cases.")


def train_subject_one_scan_controls(subj, data, subjects, dir_results, logfile):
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
    return models.one_scan_controls(subj, data[subj], subjects, dir_results) 

def train_subject_two_scan_controls(subj, data, subjects, dir_results, logfile, dir_results_one_scan=None):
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
    return models.two_scan_controls(subj, data[subj], subjects, dir_results, dir_results_one_scan) 


def train_subject_one_scan(subj, data, subjects, dir_results, logfile):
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
    return models.one_scan(subj, data[subj], subjects, dir_results) 


def train_subject_two_scans(subj, data, subjects, dir_results, logfile, dir_results_one_scan=None):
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
    return models.two_scan(subj, data[subj], subjects, dir_results, dir_results_one_scan) 



if __name__ == '__main__':
    build = r"C:\Users\md1spsx\Documents\Data\tristan"
    run_stage(run, build, PIPELINE, __file__)