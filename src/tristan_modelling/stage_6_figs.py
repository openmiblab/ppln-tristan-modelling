import os
import logging

import dcmri as dc

from miblab.pipe import run_stage
from tristan_modelling.utils import figs

PIPELINE = 'human_modelling'


def run(build, logfile):
    dir_output = os.path.join(build, 'human_modelling', 'stage_6_figs')
    dir_results = os.path.join(build, 'human_modelling', 'stage_3_concatenate')

    rat_csv = os.path.join(build, 'human_modelling', 'stage_1_modelfit', 'rats', 'six_drugs_results.csv')
    figs.plot_six_drugs_effects(rat_csv, dir_output, 'six_drugs_effect.png')
    figs.plot_six_drugs_traffic_light(rat_csv, dir_output, 'six_drugs_traffic_light.png')

    human_csv = os.path.join(dir_results, 'scans_2', 'all_results_vals_wide.csv')
    figs.plot_traffic_light_humans_rats(human_csv, rat_csv, dir_output, 'traffic_light.png')
    figs.plot_traffic_light_humans_rats_short(human_csv, rat_csv, dir_output, 'traffic_light_reduced.png')

    figs.k_rel_effect_box_panel(human_csv, dir_output, 'rates_comparison_of_drugs.png')
    figs.k_tstat_box_panel(human_csv, dir_output, 'comparison_of_drugs.png')
    figs.k_combined_figure(human_csv, dir_output, 'primary_outcomes.png')
    figs.k_before_after_lineplot(human_csv, dir_output, 'volunteers_before_vs_after_lineplots.png')
    figs.k_effects_boxplot_3studies(human_csv, dir_output, 'volunteers_uptake_vs_excretion_effects.png')
    figs.volunteers_reference_effects_boxplot(human_csv, dir_output, 'volunteers_reference_effects.png')
    figs.effects_correlations(human_csv, dir_output, 'volunteers_effects_correlations.png')
    figs.effects_correlation_heatmap(human_csv, dir_output, 'volunteers_effects_heatmap.png')
    figs.best_lft_vs_model_scatter(human_csv, dir_output, 'volunteers_reference_effects_scatter_best_lft.png')
    figs.lft_vs_model_scatter(human_csv, dir_output, 'volunteers_reference_effects_scatter.png')
    figs.uptake_vs_excretion_scatter(human_csv, dir_output, 'volunteers_uptake_vs_excretion_effects_scatter.png')
    figs.plot_three_drugs_traffic_light(human_csv, dir_output, 'three_drugs_traffic_light.png')
    figs.diurnal_k_all_drugs(human_csv, dir_output, 'diurnal_variation.png')


    # Patient effect size in blood and urine markers
    png_file = os.path.join(dir_output, 'patients_reference_effects.png')
    figs.patients_reference_effects(png_file)

    png_file = os.path.join(dir_output, 'scans_2', 'single_patient_values.png')
    figs.lineplot_variable_pairs(human_csv, png_file)

    png_file = os.path.join(dir_output, 'scans_2', 'single_patient_values_control.png')
    figs.lineplot_variable_pairs_controlref(human_csv, png_file)


    for scans in [[1], [1,2]]:
        dir_scans = f"scans_{len(scans)}"

        csv_file = os.path.join(dir_results, dir_scans, 'all_results_vals_wide.csv') 

        png_file = os.path.join(dir_output, dir_scans, 'patients_baseline.png')
        figs.patients_vs_controls_baseline(csv_file, png_file)

        png_file = os.path.join(dir_output, dir_scans, 'patients_rifampicin_effect.png')
        figs.patients_vs_controls_rifampicin_effect(csv_file, png_file)

        if len(scans) == 2:
            png_file = os.path.join(dir_output, dir_scans, 'patients_rifampicin_recovery.png')
            figs.patients_vs_controls_rifampicin_recovery(csv_file, png_file)

        for study in ['healthy_rifampicin', 'healthy_ciclosporin', 'healthy_metformin', 'patients_rifampicin']:
            file_data = dc.fetch(f"tristan_humans_{study}")
            file_output = os.path.join(dir_results, dir_scans, 'all_results')
            dir_figs = os.path.join(dir_output, dir_scans, study)
            
            figs.effect_plot_combined(file_output, dir_figs, f"tristan_humans_{study}")
            figs.diurnal_k_combined(file_data, file_output, dir_figs, f"tristan_humans_{study}")




if __name__ == '__main__':

    build = r"C:\Users\md1spsx\Documents\Data\tristan"
    run_stage(run, build, 'human_modelling', __file__)