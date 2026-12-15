# tmd_symptom_association_analysis

Analysis code and aggregate results for:

> Neck pain links muscular symptoms, headache and disability in degenerative temporomandibular joint disease: a cross-sectional study.

The study analyses structured features extracted by a locally run language model from the initial consultation notes of 1,323 patients with degenerative temporomandibular joint disease. Random seeds are fixed in all scripts.

## Data

The de-identified clinical notes cannot be shared, and the structured patient-level feature table will be deposited separately on acceptance (see the paper's Availability of data and materials). **No patient-level data are included in this repository.** Scripts that need the private inputs read them from the folder given by the environment variable `TMD_ROOT` (default `data/`), laid out as:

```
TMD_ROOT/
  tmd_audit/holdout/Table_ModelOutput_1401patients_46features.xlsx   structured features, one row per patient
  tmd_audit/holdout/pronoun_screen.csv                                pronoun counts used to derive sex
  output_1600_raw/, inter_evaluator/                                  expert annotations (validation only)
```

## Contents

| Paper item | Script | Results |
|---|---|---|
| Association matrix, Figs 2–4, Supplementary Table S1, power and FDR | `tmd_analysis.py`, `fdr_power.py` | `cramers_v_*.csv`, `Supplementary_Data_1.xlsx`, `key_results.*` |
| Supplementary Tables S2–S3 (prevalence by sex and age; airway obstruction not reported, see Methods) | `tmd_analysis.py` | `supplementary_S2_by_sex.csv`, `supplementary_S3_by_age.csv` |
| Table 1 (Firth models for neck pain; sex × otologic interactions), Supplementary Tables S4–S8 | `revision_stats/revision_analyses.py` (uses `stats_lib.py`) | `revision_stats/output/B*`, `C_*`, `results_B1_B2_B3_B4_C.txt` |
| Undocumented neck pain: conservative scenario and inverse probability weighting (Supplementary Table S11) | `revision_stats/documentation_bias.py` | `revision_stats/output/D_documentation_bias.csv`, `results_D.txt` |
| Undocumented neck pain: proportional scenarios (Table S11) | `revision_stats/D5_proportional_scenarios.py` | `revision_stats/output/D5_proportional_scenarios.csv` |
| Undocumented neck pain: tipping point, same proportion (Table S11) | `revision_stats/tipping_point.py` | `revision_stats/output/D3_*`, `results_D3.txt` |
| Undocumented neck pain: two-dimensional tipping point (Supplementary Fig. S1) | `revision_stats/tipping_point_2d.py` | `revision_stats/output/D4_*`, `results_D4.txt` |
| Extraction accuracy (Supplementary Table S9) | `extraction_accuracy/per_feature_accuracy.py` | `extraction_accuracy/Supplementary_extraction_accuracy.csv`, `all46_value_F1.csv` |
| Kappa, CIs and documentation agreement (Supplementary Table S9b; Results, Feature extraction accuracy) | `extraction_accuracy/validation_kappa_ci.py` | `extraction_accuracy/validation_kappa_ci.csv` |
| Figures 5 and 6 | `revision_figures/make_figure5.py`, `make_figure6.py` | |
| Supplementary table documents | `revision_stats/build_tables.py`, `build_jhp_supplement.py` | |
| Check of otologic codes against note text (Supplementary Table S7 legend; needs the notes) | `revision_stats/audit_ear_negation.py` | patient-level output, not distributed |

## Running

```
pip install -r requirements.txt
export TMD_ROOT=/path/to/private/inputs
python tmd_analysis.py
cd revision_stats
python revision_analyses.py --data $TMD_ROOT/tmd_audit/holdout/Table_ModelOutput_1401patients_46features.xlsx \
    --pronouns $TMD_ROOT/tmd_audit/holdout/pronoun_screen.csv --out output --nboot 2000 --nperm 2000 --nimp 20
python documentation_bias.py --data <same xlsx> --pronouns <same csv> --out output --nboot 2000
python tipping_point.py      --data <same xlsx> --pronouns <same csv> --out output
python tipping_point_2d.py   --data <same xlsx> --pronouns <same csv> --out output
python D5_proportional_scenarios.py
```

Firth penalized logistic regression (profile penalized-likelihood CIs, penalized likelihood-ratio tests, optional case weights) is implemented in `revision_stats/stats_lib.py`.

## Versions

- v2.0.0: analyses of the revised manuscript (Firth models, sex interactions, cluster stability, documentation sensitivity analyses, validation kappas); S2–S3 as reported.
- v1.1.0 / v1.0.0: original association analysis.
