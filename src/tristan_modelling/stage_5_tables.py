import os
import logging

from miblab.pipe import run_stage

from tristan_modelling.utils import tables

PIPELINE = 'human_modelling'


def run(build, logfile):
    dir_stats = os.path.join(build, PIPELINE, 'stage_4_stats')
    dir_output = os.path.join(build, PIPELINE, 'stage_5_tables')
    dir_results = os.path.join(build, 'human_modelling', 'stage_3_concatenate')

    dir_scans = 'scans_2'
    csv_file = os.path.join(dir_results, dir_scans, 'all_results_vals_wide.csv')

    table_file = os.path.join(dir_output, dir_scans, 'controls_summary.csv')
    tables.controls_summary(csv_file, table_file)

    table_file = os.path.join(dir_output, dir_scans, 'controls_visit_comparison.csv')
    tables.controls_visit_comparison(table_file)

    table_file = os.path.join(dir_output, dir_scans, 'controls_all_results_combined.csv')
    tables.controls_all_results_combined(csv_file, table_file)

    table_file = os.path.join(dir_output, dir_scans, 'controls_drug_comparison.csv')
    tables.controls_drug_comparison(csv_file, table_file, test='welch', correction=None)

    table_file = os.path.join(dir_output, dir_scans, 'controls_all_results.csv')
    tables.controls_all_results(table_file)

    table_file = os.path.join(dir_output, dir_scans, 'controls_all_gadoxetate_results.csv')
    tables.controls_all_gadoxetate_results(csv_file, table_file)

    table_file = os.path.join(dir_output, dir_scans, 'diurnal_variation_gadoxetate_results.csv')
    tables.diurnal_variations(csv_file, table_file)

    table_file = os.path.join(dir_output, dir_scans, 'patients_v_controls_summary.csv')
    tables.patients_v_controls_summary(csv_file, table_file)

    for scans in [[1], [1,2]]:
        dir_scans = f"scans_{len(scans)}"

        # dmr_file = os.path.join(dir_results, dir_scans, 'all_results.dmr.zip') 
        csv_file = os.path.join(dir_results, dir_scans, 'all_results_vals_wide.csv') 
        table_file = os.path.join(dir_output, dir_scans, 'patients_v_controls.csv')
        tables.patients_vs_controls(csv_file, table_file)

        # Per study
        for study in ['healthy_rifampicin', 'healthy_ciclosporin', 'healthy_metformin', 'patients_rifampicin']:
            dir_study_stats = os.path.join(dir_stats, dir_scans, study)
            dir_tables = os.path.join(dir_output, dir_scans, study)

            tables.outcomes(dir_study_stats, dir_tables)
            tables.constants(dir_study_stats, dir_tables)
            if len(scans)==2:
                tables.outcomes_diurnal(dir_study_stats, dir_tables)

        # Constants for all healthy volunteers
        dir_study_stats = os.path.join(dir_stats, dir_scans, 'healthy')
        dir_tables = os.path.join(dir_output, dir_scans, 'healthy')
        tables.constants(dir_study_stats, dir_tables)


if __name__ == '__main__':

    build = r"C:\Users\md1spsx\Documents\Data\tristan"
    run_stage(run, build, PIPELINE, __file__)