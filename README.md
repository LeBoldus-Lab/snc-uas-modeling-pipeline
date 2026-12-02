# Multi-Sensor UAS Modeling of Swiss Needle Cast Severity in Coastal Douglas-Fir

Companion repository for the Master of Forestry (MF) capstone project at Oregon State University (OSU), conducted in collaboration with the Swiss Needle Cast Cooperative (SNCC) and Roseburg Forest Products.

## Project Overview

This repository contains the complete R analytical pipeline (`v21.0`) and tabular model outputs used to quantify Swiss Needle Cast (*Nothophaeocryptopus gaeumannii*) severity—measured as cohort foliage retention (years)—in commercial coastal Douglas-fir plantations. 

Using dual-sensor Uncrewed Aerial System (UAS) data (DJI Matrice 300 RTK with Zenmuse L1 LiDAR and YuSense 6-band multispectral imagery) paired with climbed ground-truth reference trees ($N = 48$ trees across 11 stands spanning a 1.8–42.8 km coastal gradient), this pipeline evaluates 90 domain-binned predictor triplets ($6\text{ Spectral} \times 5\text{ LiDAR} \times 3\text{ Site/Topographic}$) across six parametric and non-parametric modeling frameworks under 11-fold Leave-One-Plot-Out Cross-Validation (LOPO CV).

### Key Findings
* **Non-Parametric Performance:** Top-ranked Random Forest (LOPO RMSE = 0.563 yrs, $R^2 = 0.395$) and radial-kernel Support Vector Machine (LOPO RMSE = 0.574 yrs, $R^2 = 0.371$) models using Triplet 19 (`Crown_Mean_NDVI + Intensity_Mean + Dist_Coast_km`) substantially outperformed Linear Mixed-Effects (LME) and Ordinary Least Squares (OLS) baselines.
* **Multi-Sensor Synergy:** Five-scope ablation analysis demonstrated that Drone-Only fusion (`Crown_Mean_NDVI + Intensity_Mean`) matched full-triplet accuracy and outperformed Geography-Only baselines.
* **Operational Silvicultural Triage:** At the 2.0-year foliage retention management threshold, SVM achieved 83.33% overall accuracy ($\kappa = 0.557$, 61.54% sensitivity) and RF achieved 81.25% accuracy ($\kappa = 0.488$).

---

## Repository Structure

```text
├── Masters_Project_Machine_Learning_Pipeline-v21.R   # Complete R analytical & plotting pipeline
├── 00_Metadata/
│   └── master_ground_truth.csv                       # Climbed reference tree foliage retention & plot metadata
├── 03_Outputs/
│   ├── master_features_pooled.csv                    # Cached tree-level extracted features (N = 48)
│   ├── feature_spearman_rankings_pooled.csv          # Bivariate screening & Tukey transformation diagnostics
│   ├── parallel_model_comparison_summary.csv         # 6-framework LOPO CV benchmark summary
│   ├── model_ablation_coast_vs_drone.csv             # 5-scope model-specific feature ablation results
│   ├── parametric_biometric_summary.csv              # OLS & LME fixed-effect parameters, LRT, and VIF
│   ├── operational_confusion_matrix_summary.csv      # 2.0-year threshold triage metrics
│   ├── Exploratory_Scatterplots/                     # Bivariate LOESS screening figures
│   └── ML_Evaluation_Plots/                          # 1:1 validation, PDP, permutation, and ablation figures
└── README.md
