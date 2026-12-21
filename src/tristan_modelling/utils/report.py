import os

import miblab
import dcmri as dc

STUDIES = ['healthy_rifampicin', 'healthy_ciclosporin', 'healthy_metformin', 'patients_rifampicin']


def volunteer_study(        
        resultspath, 
        outputpath,
        title = 'Volunteer study',
        subtitle = 'The TRISTAN project',
        subject = 'Internal report'
    ):

    print('Creating report..')

    doc = miblab.Report(
        outputpath,
        'volunteer_study',
        title = title,
        subtitle = subtitle,
        subject = subject,
    )

    doc.chapter('Results')

    doc.section('Tables')

    file = os.path.join(resultspath, 'stage_5_tables', 'scans_2', 'controls_summary.csv')
    caption = f"Data (mean and standard deviation) from the screening visit comparing demographics and liver / kidney function tests between populations (one way ANOVA). "
    doc.table(file, caption=caption, align='l')

    doc.clearpage()

    file = os.path.join(resultspath, 'stage_5_tables', 'scans_2', 'controls_all_results_combined.csv')
    caption = f"Comparison of functional measurements and effect size at peak inhibition. Data show mean (95% CI on the mean) and a p-value testing if the mean effect size is non-zero (one sample t-test)."
    doc.table(file, caption=caption, align='l')

    doc.section('Figures', clearpage=True)

    fig = os.path.join(resultspath, 'stage_6_figs', 'primary_outcomes.png')
    caption = f"Drug effects in human volunteers"
    doc.figure(fig, caption=caption)

    doc.clearpage()

    fig = os.path.join(resultspath, 'stage_6_figs', 'volunteers_effects_correlations.png')
    caption = f"Gadoxetate uptake, concentration or signal enhancement do not predict gadoxetate excretion"
    doc.figure(fig, caption=caption)

    # fig = os.path.join(resultspath, 'stage_6_figs', 'volunteers_effects_heatmap.png')
    # caption = f"Gadoxetate uptake, concentration or signal enhancement do not predict gadoxetate excretion"
    # doc.figure(fig, caption=caption)

    # fig = os.path.join(resultspath, 'stage_6_figs', 'volunteers_reference_effects_scatter_best_lft.png')
    # caption = f"LFTs does not predict gadoxetate uptake or excretion"
    # doc.figure(fig, caption=caption)

    doc.clearpage()

    fig = os.path.join(resultspath, 'stage_6_figs', 'traffic_light.png')
    caption = f"Drug effects on rat livers do not predict drug effects on human livers. Inhibition of excretion is worse in humans than in rats, suggesting that preclinical toxicology could underestimate the risk of liver injury."
    doc.figure(fig, caption=caption)

    doc.clearpage()

    fig = os.path.join(resultspath, 'stage_6_figs', 'diurnal_variation.png')
    caption = f"Recovery of gadoxetate uptake over the duration of the visit. "
    doc.figure(fig, caption=caption)

    doc.chapter('Optional results')

    doc.section('Tables')

    file = os.path.join(resultspath, 'stage_5_tables', 'scans_2', 'controls_visit_comparison.csv')
    caption = f"Comparison of liver function tests (mean and standard deviation) at the start of each visit, confirming similar liver function at each visit (paired t-test)."
    doc.table(file, caption=caption, align='l')

    file = os.path.join(resultspath, 'stage_5_tables', 'scans_2', 'diurnal_variation_gadoxetate_results.csv')
    caption = f"Change in gadoxetate uptake over the duration of the visit. Data show mean (95% CI on the mean) and a p-value testing if the mean effect size is non-zero."
    doc.table(file, caption=caption, align='l')

    doc.section('Figures', clearpage=True)

    fig = os.path.join(resultspath, 'stage_6_figs', 'volunteers_reference_effects.png')
    caption = f"Drug effects in human volunteers: comparison to LFTs"
    doc.figure(fig, width='4in', caption=caption)

    fig = os.path.join(resultspath, 'stage_6_figs', 'volunteers_uptake_vs_excretion_effects_scatter.png')
    caption = f"Gadoxetate uptake, concentration or signal enhancement do not predict gadoxetate excretion"
    doc.figure(fig, caption=caption)



    doc.build()


def patient_study(        
        resultspath, 
        outputpath,
        title = 'Rifampicin patient study',
        subtitle = 'The TRISTAN project',
        subject = 'Internal report'
    ):

    print('Creating report..')

    doc = miblab.Report(
        outputpath,
        'patient_study',
        title = title,
        subtitle = subtitle,
        subject = subject,
    )

    doc.chapter('Primary outcomes')

    fig = os.path.join(resultspath, 'stage_6_figs', 'scans_2', 'single_patient_values_control.png')
    caption = f"Measurements of uptake and excretion in patients vs controls"
    doc.figure(fig, caption=caption)

    file = os.path.join(resultspath, 'stage_5_tables', 'scans_2', 'patients_v_controls_summary.csv')
    caption = f"Measurements in patients vs controls"
    doc.table(file, caption=caption, align='l')

    doc.chapter('Additional results')

    fig = os.path.join(resultspath, 'stage_6_figs', 'scans_2', 'patients_baseline.png')
    caption = f"Baseline function in patients and controls"
    doc.figure(fig, width='6in', caption=caption)

    fig = os.path.join(resultspath, 'stage_6_figs', 'scans_2', 'patients_rifampicin_effect.png')
    caption = f"Rifampicin effect sizes in patients and controls"
    doc.figure(fig, width='6in', caption=caption)

    fig = os.path.join(resultspath, 'stage_6_figs', 'scans_2', 'patients_rifampicin_recovery.png')
    caption = f"Functional recovery of uptake function after rifampicin between patients and controls"
    doc.figure(fig, width='3in', caption=caption)

    file = os.path.join(resultspath, 'stage_5_tables', 'scans_2', 'patients_v_controls.csv')
    caption = f"Measurements of uptake and excretion in patients vs controls"
    doc.table(file, caption=caption, align='l')


    doc.chapter('Individual values')

    fig = os.path.join(resultspath, 'stage_6_figs', 'scans_2', 'single_patient_values.png')
    caption = f"Rifampicin effect on imaging markers of liver function."
    doc.figure(fig, width='6in', caption=caption)

    fig = os.path.join(resultspath, 'stage_6_figs', 'patients_reference_effects.png')
    caption = f"Rifampicin effect on non-imaging markers for comparison."
    doc.figure(fig, width='6in', caption=caption)


    doc.chapter('Case reports')

    plot_folder = os.path.join(resultspath, 'stage_2_plotdata', 'scans_2', 'Plots')
    cov_folder = os.path.join(resultspath, 'stage_2_plotdata', 'scans_2', 'Cov')
    studies_per_subj = dc.load_tristan_human_subjects()

    study = 'patients_rifampicin'

    for subj, subj_study in studies_per_subj.items():
        if subj_study != f"tristan_humans_{study}":
            continue

        doc.section(subj, clearpage=True)

        fig = os.path.join(plot_folder, f"{subj}.png")
        caption = f"Volunteer {subj}"
        doc.figure(fig, width='7in', caption=caption)

        fig = os.path.join(plot_folder, f"{subj}_first_pass.png")
        caption = f"Volunteer {subj} (first pass, first scan)"
        doc.figure(fig, width='7in', caption=caption)

        fig = os.path.join(plot_folder, f"{subj}_second_pass.png")
        caption = f"Volunteer {subj} (first pass, second scan)"
        doc.figure(fig, width='7in', caption=caption)

        fig = os.path.join(cov_folder, f"{subj}.png")
        caption = f"Volunteer {subj} (Covariance matrix)"
        doc.figure(fig, width='3in', caption=caption)

    doc.build()


def two_scans(        
        resultspath, 
        outputpath,
        title = 'Liver-mediated DDI study',
        subtitle = 'Two scans',
        subject = 'Internal report'
    ):

    print('Creating report..')

    doc = miblab.Report(
        outputpath,
        'two_scans',
        title = title,
        subtitle = subtitle,
        subject = subject,
    )

    doc.chapter('Study summaries')

    doc.section('Patient study')

    doc.subsection('Main outcomes')

    fig = os.path.join(resultspath, 'stage_5_tables', 'scans_2', 'patients_v_controls.csv')
    caption = f"Measurements of uptake and excretion in patients vs controls"
    doc.table(fig, caption=caption, align='l')

    fig = os.path.join(resultspath, 'stage_6_figs', 'scans_2', 'patients_baseline.png')
    caption = f"Chronic effect: baseline function in patients and controls"
    doc.figure(fig, width='6in', caption=caption)

    fig = os.path.join(resultspath, 'stage_6_figs', 'scans_2', 'patients_rifampicin_effect.png')
    caption = f"Acute effect: rifampicin effect sizes in patients and controls"
    doc.figure(fig, width='6in', caption=caption)

    fig = os.path.join(resultspath, 'stage_6_figs', 'scans_2', 'patients_rifampicin_recovery.png')
    caption = f"Post-acute effect: functional recovery of uptake function after rifampicin between patients and controls"
    doc.figure(fig, width='3in', caption=caption)

    doc.subsection('Individual values')

    fig = os.path.join(resultspath, 'stage_6_figs', 'scans_2', 'single_patient_values.png')
    caption = f"Rifampicin effect on imaging markers of liver function."
    doc.figure(fig, width='6in', caption=caption)

    fig = os.path.join(resultspath, 'stage_6_figs', 'patients_reference_effects.png')
    caption = f"Rifampicin effect on non-imaging markers for comparison."
    doc.figure(fig, width='6in', caption=caption)

    doc.chapter('Numerical outcomes')

    doc.section('Rate constants')

    for study in STUDIES:
        table = os.path.join(resultspath, 'stage_5_tables', 'scans_2', study, 'outcomes.csv')
        caption = f"Primary outcomes for the study {study}."
        doc.table(table, caption=caption)

    doc.section('Changes during the visit', clearpage=True)

    for study in STUDIES:
        table = os.path.join(resultspath, 'stage_5_tables', 'scans_2', study, 'outcomes_diurnal.csv')
        caption = f"Secondary outcomes for the study {study}."
        doc.table(table, caption=caption) 

    doc.section('Constants', clearpage=True)

    table = os.path.join(resultspath, 'stage_5_tables', 'scans_2', 'healthy', 'constants.csv')
    caption = f"Constants for the healthy volunteer studies."
    doc.table(table, caption=caption)

    for study in STUDIES:
        table = os.path.join(resultspath, 'stage_5_tables', 'scans_2', study, 'constants.csv')
        caption = f"Constants for the study {study}."
        doc.table(table, caption=caption) 

    doc.chapter('Plots of outcomes')

    doc.section('Effect plots', clearpage=True)

    for study in STUDIES:
        fig = os.path.join(resultspath, 'stage_6_figs', 'scans_2', study, '_effect_plot.png')
        caption = f"Effect of the study {study}"
        doc.figure(fig, width='6in', caption=caption)

    doc.section('Diurnal variations', clearpage=True)

    for study in STUDIES:
        fig = os.path.join(resultspath, 'stage_6_figs', 'scans_2', study, '_diurnal_function.png')
        caption = f"Effect of the study {study}"
        doc.figure(fig, width='7in', caption=caption)

    doc.chapter('Case reports')

    plot_folder = os.path.join(resultspath, 'stage_2_plotdata', 'scans_2', 'Plots')
    cov_folder = os.path.join(resultspath, 'stage_2_plotdata', 'scans_2', 'Cov')
    studies_per_subj = dc.load_tristan_human_subjects()
    for study in STUDIES:
        doc.section(study, clearpage=True)

        for subj, subj_study in studies_per_subj.items():
            if subj_study != f"tristan_humans_{study}":
                continue

            doc.subsection(subj, clearpage=True)

            fig = os.path.join(plot_folder, f"{subj}.png")
            caption = f"Volunteer {subj}"
            doc.figure(fig, width='7in', caption=caption)

            fig = os.path.join(plot_folder, f"{subj}_first_pass.png")
            caption = f"Volunteer {subj} (first pass, first scan)"
            doc.figure(fig, width='7in', caption=caption)

            fig = os.path.join(plot_folder, f"{subj}_second_pass.png")
            caption = f"Volunteer {subj} (first pass, second scan)"
            doc.figure(fig, width='7in', caption=caption)

            fig = os.path.join(cov_folder, f"{subj}.png")
            caption = f"Volunteer {subj} (Covariance matrix)"
            doc.figure(fig, width='3in', caption=caption)

    doc.build()


def one_scan(        
        resultspath, 
        outputpath,
        title = 'Liver-mediated DDI study',
        subtitle = 'One scan',
        subject = 'Internal report'
    ):

    print('Creating report..')

    doc = miblab.Report(
        outputpath,
        'one_scan',
        title = title,
        subtitle = subtitle,
        subject = subject,
    )

    output_dir = 'scans_1'

    doc.chapter('Study summaries')

    doc.section('Patient study')

    fig = os.path.join(resultspath, 'stage_6_figs', output_dir, 'patients_baseline.png')
    caption = f"Chronic effect: baseline function in patients and controls"
    doc.figure(fig, width='6in', caption=caption)

    fig = os.path.join(resultspath, 'stage_6_figs', output_dir, 'patients_rifampicin_effect.png')
    caption = f"Acute effect: rifampicin effect sizes in patients and controls"
    doc.figure(fig, width='6in', caption=caption)

    doc.chapter('Numerical outcomes')

    doc.section('Rate constants')

    for study in STUDIES:
        table = os.path.join(resultspath, 'stage_5_tables', output_dir, study, 'outcomes.csv')
        caption = f"Primary outcomes for the study {study}."
        doc.table(table, caption=caption) 

    doc.section('Constants', clearpage=True)

    table = os.path.join(resultspath, 'stage_5_tables', output_dir, 'healthy', 'constants.csv')
    caption = f"Constants for the healthy volunteer studies."
    doc.table(table, caption=caption)

    for study in STUDIES:
        table = os.path.join(resultspath, 'stage_5_tables', output_dir, study, 'constants.csv')
        caption = f"Constants for the study {study}."
        doc.table(table, caption=caption) 

    doc.chapter('Plots of outcomes')

    doc.section('Effect plots', clearpage=True)

    for study in STUDIES:
        fig = os.path.join(resultspath, 'stage_6_figs', output_dir, study, '_effect_plot.png')
        caption = f"Effect of the study {study}"
        doc.figure(fig, width='6in', caption=caption)

    doc.chapter('Case reports')

    plot_folder = os.path.join(resultspath, 'stage_2_plotdata', output_dir, 'Plots')
    cov_folder = os.path.join(resultspath, 'stage_2_plotdata', output_dir, 'Cov')
    studies_per_subj = dc.load_tristan_human_subjects()
    for study in STUDIES:
        doc.section(study, clearpage=True)

        for subj, subj_study in studies_per_subj.items():
            if subj_study != f"tristan_humans_{study}":
                continue

            doc.subsection(subj, clearpage=True)

            fig = os.path.join(plot_folder, f"{subj}.png")
            caption = f"Volunteer {subj}"
            doc.figure(fig, width='7in', caption=caption)

            fig = os.path.join(plot_folder, f"{subj}_first_pass.png")
            caption = f"Volunteer {subj} (first pass)"
            doc.figure(fig, width='7in', caption=caption)

            fig = os.path.join(cov_folder, f"{subj}.png")
            caption = f"Volunteer {subj} (Covariance matrix)"
            doc.figure(fig, width='3in', caption=caption)

    doc.build()
