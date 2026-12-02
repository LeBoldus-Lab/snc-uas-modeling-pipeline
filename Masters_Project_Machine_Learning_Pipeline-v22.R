# ==============================================================================
# MASTER'S THESIS RESEARCH PIPELINE (v22.0 - JOURNAL MULTIPANEL & GITHUB RELEASE)
# Title: Predicting Swiss Needle Cast Foliage Retention through UAS Multispectral and LiDAR Data Fusion
# Target Variable: Ground Truth Foliage Retention (2026) [Years]
# Author: Ben Campbell (Master of Forestry Candidate, Oregon State University)
# Committee: Dr. Jared LeBoldus, Dr. Carlos Gonzalez-Benecke, Dr. Bogdan Strimbu
# ==============================================================================

suppressPackageStartupMessages({
  library(lidR)          # 3D Point Cloud Processing & Crown Segmentation
  library(terra)         # Spatially Explicit Raster Extraction & Focal TPI
  library(sf)            # Vector Spatial Operations & Geodesic Distances
  library(sp)            # Spatial Geometry Conversions
  library(dplyr)         # Tabular Data Manipulation & Joins
  library(ggplot2)       # Publication Graphics Engine
  library(gridExtra)     # Multi-Panel Figure Alignment
  library(grid)          # Low-Level Graphical Object Manipulation
  library(randomForest)  # Random Forest Non-Parametric Regression
  library(e1071)         # Support Vector Regression (Radial Basis Kernel)
  library(lme4)          # Linear Mixed-Effects Models (GLMM / LME)
  library(car)           # Box-Cox PowerTransform & VIF Diagnostics
  library(pdp)           # Partial Dependence Plots for Machine Learning Models
})

# ------------------------------------------------------------------------------
# 1. Environment, Directory Hierarchy, & Centralized Parameter Configuration
# ------------------------------------------------------------------------------
# Portable base directory: defaults to local workspace if present, otherwise uses
# environment variable SNC_PROJECT_DIR or current working directory for GitHub users
default_local_dir <- "D:/Masters_Project/Model Training Workspace"
base_dir <- Sys.getenv(
  "SNC_PROJECT_DIR",
  unset = ifelse(dir.exists(default_local_dir), default_local_dir, getwd())
)

meta_dir         <- file.path(base_dir, "00_Metadata")
las_dir_pooled   <- file.path(base_dir, "01_LiDAR_LAS")
ortho_dir_pooled <- file.path(base_dir, "02_Orthos_Resampled")
out_dir          <- file.path(base_dir, "03_Outputs")
plot_dir         <- file.path(out_dir, "Exploratory_Scatterplots")
ml_eval_dir      <- file.path(out_dir, "ML_Evaluation_Plots")
diag_plot_dir    <- file.path(out_dir, "Transformation_Diagnostics")

for (d in c(out_dir, plot_dir, ml_eval_dir, diag_plot_dir)) {
  if (!dir.exists(d)) dir.create(d, recursive = TRUE)
}

# Input & Output Artifact File Paths (Tables 1-8 & Figures 1-5)
master_gt_path       <- file.path(meta_dir, "master_ground_truth.csv")
output_table1_csv    <- file.path(out_dir, "Plot_Summary_Table1_Biometrics.csv")
output_train_csv     <- file.path(out_dir, "training_features_master.csv")
output_test_csv      <- file.path(out_dir, "test_features_master.csv")
output_feat_csv      <- file.path(out_dir, "master_features_pooled.csv")
output_feat_tr_csv   <- file.path(out_dir, "master_features_pooled_transformed.csv")
output_rank_csv      <- file.path(out_dir, "feature_spearman_rankings_pooled.csv")
output_diag_csv      <- file.path(out_dir, "normality_transformation_diagnostics.csv")
output_skew_csv      <- file.path(diag_plot_dir, "predictor_skewness_comparison.csv")
output_parallel_csv  <- file.path(out_dir, "parallel_model_comparison_summary.csv")
output_biom_csv      <- file.path(out_dir, "parametric_biometric_summary.csv")
output_perm_csv      <- file.path(out_dir, "top_ranked_permutation_feature_importance.csv")
output_pdp_csv       <- file.path(out_dir, "top_ranked_partial_dependence_curves.csv")
output_ablation_csv  <- file.path(out_dir, "model_ablation_coast_vs_drone.csv")
output_cm_2x2_csv    <- file.path(out_dir, "operational_contingency_matrix_2x2_long.csv")
output_cm_csv        <- file.path(out_dir, "operational_confusion_matrix_summary.csv")

# Biophysical Extraction & Masking Constants
chm_resolution       <- 0.2    # Canopy Height Model raster resolution (m)
fixed_window_size    <- 1.2    # Local Maxima Filter circular search window (m)
hmin_threshold       <- 3.0    # Minimum height threshold for treetop detection (m)
th_tree_threshold    <- 3.0    # Minimum crown height for Dalponte 2D region growing (m)
ndvi_threshold       <- 0.40   # Non-photosynthetic background NDVI mask cutoff
nir_threshold        <- 0.12   # Deep canopy shadow 800 nm NIR reflectance cutoff
buffer_distance      <- -0.3   # Inward polygon buffer (m) to remove 2D edge mixels
min_crown_area_m2    <- 0.05   # Minimum valid buffered polygon area (m^2)
voxel_size           <- 0.5    # 3D volumetric crown voxel resolution (m)
min_ht_cutoff        <- 2.0    # Vertical 3D point-cloud ground/understory cutoff (m)
min_valid_returns    <- 10L    # Minimum 3D LiDAR returns (>= 2.0 m) required per crown
core_radius_frac     <- 0.50   # Radial fraction separating inner core vs. outer shell
tpi_radius_m         <- 200.0  # Circular neighborhood radius for DTM TPI (m)

# Statistical Screening, Modeling Hyperparameters, & Reproducibility Seeds
skew_threshold       <- 0.40   # Symmetry threshold (|g1| <= 0.40 retained on raw scale)
min_skew_improvement <- 0.05   # Minimum |g1| reduction required to adopt transformation
boxcox_unity_tol     <- 0.25   # Maximum |lambda - 1.0| tolerance for identity response
cooks_d_thresh       <- 0.50   # Cook's distance threshold for influential outlier screening
rf_ntree             <- 300L   # Number of bootstrap regression trees in Random Forest
rf_mtry_triplet      <- 2L     # RF mtry for 3-predictor triplets in 90-triplet benchmark (Table 4)
rf_mtry_ablation     <- 1L     # Standardized RF mtry across all 5 ablation scopes (Table 6)
svm_kernel           <- "radial" # Support Vector Regression kernel type
svm_cost             <- 1.0    # SVR regularization cost penalty (C)
svm_epsilon          <- 0.1    # SVR epsilon-insensitive loss tube width
svm_scale            <- TRUE   # Within-fold z-score predictor standardization for SVR
pdp_grid_res         <- 50L    # Evaluation grid resolution per predictor for PDPs (Figure 4)
triage_threshold_yrs <- 2.0    # Operational silvicultural foliage retention cutoff (years)
fr_plot_lims         <- c(0.8, 4.2) # Axis limits for 1:1 validation plots (years)

seed_grid_base       <- 42L    # Base random seed for 90-triplet LOPO CV grid search
seed_ablation        <- 123L   # Random seed for 5-scope feature ablation study
seed_permutation     <- 99L    # Random seed for predictor permutation shuffling

# Study Network Stand Identifiers (11 Oregon Coast Range Stands; N = 48 Reference Trees)
all_plots   <- c("CB05", "F52", "F55", "G54", "CB153", "CB253", "F255", "F03", "F54", "F155", "F256")
# Archive partition vectors used strictly for cache reconstruction if pooled CSV is absent
archive_set_a <- c("CB05", "F52", "F55", "G54", "CB153", "CB253", "F255")
archive_set_b <- c("F03", "F54", "F155", "F256")

# Candidate Predictor Domains (14 Predictors -> 6 x 5 x 3 = 90 Domain-Binned Triplets)
domain1_spectral <- c("Crown_Mean_NDVI", "Crown_Mean_GNDVI", "Crown_Mean_CIG",
                      "Crown_Mean_NDRE750", "Crown_Mean_NGRDI", "Crown_Mean_OSAVI")
domain2_lidar    <- c("Voxel_Core_Shell_Ratio", "Lower_Upper_Voxel_Ratio",
                      "P50_HMax_Ratio", "Intensity_Mean", "H_Max")
domain3_site     <- c("Dist_Coast_km", "Elevation_m", "TPI")

# Publication Graphics Theme
pub_theme <- theme_minimal(base_size = 11.5) +
  theme(
    plot.title        = element_text(face = "bold", size = 12, hjust = 0, color = "#2c3e50"),
    plot.subtitle     = element_text(size = 9, color = "grey35", margin = ggplot2::margin(b = 8)),
    plot.caption      = element_text(size = 8, color = "grey50", hjust = 0),
    axis.title        = element_text(face = "bold", size = 10.5, color = "#2c3e50"),
    axis.text         = element_text(size = 9, color = "grey20"),
    panel.grid.minor  = element_blank(),
    panel.grid.major  = element_line(color = "grey90", linewidth = 0.35),
    panel.border      = element_rect(color = "grey75", fill = NA, linewidth = 0.65),
    legend.position   = "right",
    legend.title      = element_text(face = "bold", size = 9),
    legend.text       = element_text(size = 8),
    legend.background = element_rect(fill = alpha("grey98", 0.95), color = "grey80", linewidth = 0.35),
    legend.margin     = ggplot2::margin(t = 5, r = 6, b = 5, l = 6)
  )

#' Format Individual ggplot Object as a Clean Journal Multipanel Subfigure
#' @param p ggplot object
#' @param tag_label Character panel tag in parentheses, e.g., "(a)"
#' @param legend_pos Character legend position ("none", "bottom", "right")
format_journal_panel <- function(p, tag_label, legend_pos = "none") {
  p +
    labs(tag = tag_label, title = NULL, subtitle = NULL, caption = NULL) +
    theme(
      legend.position   = legend_pos,
      plot.tag          = element_text(face = "bold", size = 12, color = "#2c3e50"),
      plot.tag.position = "topleft",
      plot.margin       = ggplot2::margin(6, 10, 6, 6)
    )
}

# ------------------------------------------------------------------------------
# 2. Upstream LiDAR, 6-Band Multispectral, & 200 m TPI Extraction Functions
# ------------------------------------------------------------------------------

#' Compute Circular Topographic Position Index (TPI) from Bare-Earth DTM
#' @param dtm_rast SpatRaster bare-earth Digital Terrain Model
#' @param radius_m Numeric focal neighborhood radius in meters (default = 200 m)
compute_tpi_200m <- function(dtm_rast, radius_m = tpi_radius_m) {
  if (is.null(dtm_rast)) return(NULL)
  ext_w <- terra::xmax(dtm_rast) - terra::xmin(dtm_rast)
  ext_h <- terra::ymax(dtm_rast) - terra::ymin(dtm_rast)
  max_possible_r <- floor(min(ext_w, ext_h) / 2.2)
  eff_radius <- max(min(radius_m, max_possible_r), chm_resolution * 3)
  
  w_mat <- terra::focalMat(dtm_rast, d = eff_radius, type = "circle")
  w_mat[w_mat > 0] <- 1
  mean_elev <- terra::focal(dtm_rast, w = w_mat, fun = mean, na.rm = TRUE)
  tpi_rast  <- dtm_rast - mean_elev
  names(tpi_rast) <- "TPI"
  return(tpi_rast)
}

#' Compute Six-Band Multispectral Vegetation Index Raster Stack
#' @param ortho_path File path to 6-band radiometrically calibrated orthomosaic
build_spectral_raster_list <- function(ortho_path) {
  if (!file.exists(ortho_path)) return(NULL)
  ms <- terra::rast(ortho_path)
  if (terra::nlyr(ms) < 6) stop("Orthomosaic requires 6 spectral bands: ", ortho_path)
  
  r570 <- ms[[1]]; r680 <- ms[[2]]; r750 <- ms[[3]]
  r800 <- ms[[4]]; r840 <- ms[[5]]; r900 <- ms[[6]]
  
  max_val <- suppressWarnings(max(terra::minmax(r800), na.rm = TRUE))
  if (!is.na(max_val) && max_val > 10.0) {
    scale_f <- ifelse(max_val > 1000, 10000.0, 100.0)
    r570 <- r570 / scale_f; r680 <- r680 / scale_f; r750 <- r750 / scale_f
    r800 <- r800 / scale_f; r840 <- r840 / scale_f; r900 <- r900 / scale_f
  }
  
  ndvi    <- (r800 - r680) / (r800 + r680 + 1e-6)
  gndvi   <- (r800 - r570) / (r800 + r570 + 1e-6)
  ngrdi   <- (r570 - r680) / (r570 + r680 + 1e-6)
  cig     <- (r800 / (r570 + 1e-6)) - 1.0
  ndre750 <- (r800 - r750) / (r800 + r750 + 1e-6)
  osavi   <- 1.16 * (r800 - r680) / (r800 + r680 + 0.16)
  sr      <- r800 / (r680 + 1e-6)
  nir_rat <- r900 / (r800 + 1e-6)
  
  list(
    NDVI = ndvi, GNDVI = gndvi, NGRDI = ngrdi, CIG = cig,
    NDRE750 = ndre750, OSAVI = osavi, SR = sr, NIRRatio_900_800 = nir_rat,
    NIR = r800, Refl_570nm = r570, Refl_680nm = r680, Refl_750nm = r750,
    Refl_800nm = r800, Refl_840nm = r840, Refl_900nm = r900
  )
}

#' Extract Radiometrically Masked Zonal Crown Statistics (NDVI >= 0.40 & NIR >= 0.12)
get_zonal_stat_masked <- function(rast_layer, crown_geom, ndvi_layer = NULL, nir_layer = NULL, stat_fun = "mean") {
  if (is.null(rast_layer)) return(NA_real_)
  val <- NA_real_
  try({
    cr_poly <- terra::vect(crown_geom)
    cr_crop <- terra::crop(rast_layer, cr_poly)
    cr_mask <- terra::mask(cr_crop, cr_poly)
    
    if (!is.null(ndvi_layer) && !is.null(nir_layer)) {
      ndvi_sub <- terra::mask(terra::crop(ndvi_layer, cr_poly), cr_poly)
      nir_sub  <- terra::mask(terra::crop(nir_layer, cr_poly), cr_poly)
      valid_px <- (ndvi_sub >= ndvi_threshold) & (nir_sub >= nir_threshold)
      cr_mask[!valid_px] <- NA
    }
    vals <- terra::values(cr_mask, na.rm = TRUE)
    if (length(vals) > 0) {
      val <- if (stat_fun == "sd") sd(vals) else mean(vals)
    }
  }, silent = TRUE)
  if (is.nan(val) || is.infinite(val)) val <- NA_real_
  round(val, 4)
}

#' Extract Individual-Tree 3D LiDAR Voxel, Intensity, Spectral, and Topographic Features
extract_single_tree_features <- function(tree_las, single_crown_buff, tree_id, raster_list) {
  z         <- tree_las$Z
  intensity <- tree_las$Intensity
  x         <- tree_las$X
  y         <- tree_las$Y
  
  valid_mask <- (z >= min_ht_cutoff)
  if (sum(valid_mask) < min_valid_returns) return(NULL)
  
  z_veg   <- z[valid_mask]
  int_veg <- intensity[valid_mask]
  x_veg   <- x[valid_mask]
  y_veg   <- y[valid_mask]
  
  h_max <- max(z_veg)
  qs    <- as.numeric(quantile(z_veg, probs = c(0.10, 0.25, 0.50, 0.75, 0.90, 0.95)))
  p50_hmax_ratio <- qs[3] / h_max
  
  cx <- mean(x_veg); cy <- mean(y_veg)
  dist_center <- sqrt((x_veg - cx)^2 + (y_veg - cy)^2)
  max_r       <- max(dist_center)
  inner_mask  <- dist_center <= (core_radius_frac * max_r)
  
  vx <- floor(x_veg / voxel_size)
  vy <- floor(y_veg / voxel_size)
  vz <- floor(z_veg / voxel_size)
  
  inner_voxels <- length(unique(paste(vx[inner_mask], vy[inner_mask], vz[inner_mask])))
  outer_voxels <- length(unique(paste(vx[!inner_mask], vy[!inner_mask], vz[!inner_mask])))
  voxel_core_shell_ratio <- ifelse(outer_voxels > 0, inner_voxels / outer_voxels, NA_real_)
  
  mid_ht <- (h_max + min(z_veg)) / 2
  lower_mask   <- z_veg < mid_ht
  lower_voxels <- length(unique(paste(vx[lower_mask], vy[lower_mask], vz[lower_mask])))
  upper_voxels <- length(unique(paste(vx[!lower_mask], vy[!lower_mask], vz[!lower_mask])))
  voxel_lower_upper_ratio <- ifelse(upper_voxels > 0, lower_voxels / upper_voxels, NA_real_)
  
  ndvi_rast <- raster_list$NDVI
  nir_rast  <- raster_list$NIR
  tpi_layer <- if (!is.null(raster_list$DTM)) compute_tpi_200m(raster_list$DTM, tpi_radius_m) else raster_list$TPI
  
  data.frame(
    Tree_ID                     = as.character(tree_id),
    H_Max                       = round(h_max, 2),
    P10                         = round(qs[1], 2),
    P25                         = round(qs[2], 2),
    P50                         = round(qs[3], 2),
    P75                         = round(qs[4], 2),
    P90                         = round(qs[5], 2),
    P95                         = round(qs[6], 2),
    P50_HMax_Ratio              = round(p50_hmax_ratio, 3),
    Inner_Voxel_Count           = inner_voxels,
    Outer_Voxel_Count           = outer_voxels,
    Voxel_Core_Shell_Ratio      = round(voxel_core_shell_ratio, 3),
    Lower_Upper_Voxel_Ratio     = round(voxel_lower_upper_ratio, 3),
    Intensity_Mean              = round(mean(int_veg), 2),
    Intensity_SD                = round(sd(int_veg), 2),
    Crown_Mean_NDVI             = get_zonal_stat_masked(raster_list$NDVI, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_SD_NDVI               = get_zonal_stat_masked(raster_list$NDVI, single_crown_buff, ndvi_rast, nir_rast, "sd"),
    Crown_Mean_GNDVI            = get_zonal_stat_masked(raster_list$GNDVI, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_Mean_NGRDI            = get_zonal_stat_masked(raster_list$NGRDI, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_Mean_CIG              = get_zonal_stat_masked(raster_list$CIG, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_Mean_NDRE750          = get_zonal_stat_masked(raster_list$NDRE750, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_Mean_OSAVI            = get_zonal_stat_masked(raster_list$OSAVI, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_Mean_SR               = get_zonal_stat_masked(raster_list$SR, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_Mean_NIRRatio_900_800 = get_zonal_stat_masked(raster_list$NIRRatio_900_800, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_Mean_Refl_570nm       = get_zonal_stat_masked(raster_list$Refl_570nm, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_Mean_Refl_680nm       = get_zonal_stat_masked(raster_list$Refl_680nm, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_Mean_Refl_750nm       = get_zonal_stat_masked(raster_list$Refl_750nm, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_Mean_Refl_800nm       = get_zonal_stat_masked(raster_list$Refl_800nm, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_Mean_Refl_840nm       = get_zonal_stat_masked(raster_list$Refl_840nm, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    Crown_Mean_Refl_900nm       = get_zonal_stat_masked(raster_list$Refl_900nm, single_crown_buff, ndvi_rast, nir_rast, "mean"),
    TPI                         = get_zonal_stat_masked(tpi_layer, single_crown_buff),
    stringsAsFactors            = FALSE
  )
}

#' Execute Full Raw Point-Cloud and Orthomosaic Extraction Across All 11 Study Stands
process_all_stands_from_raw <- function(gt_df, las_dir, ortho_dir) {
  out_rows <- list()
  for (pl in all_plots) {
    las_files   <- list.files(las_dir, pattern = paste0("^", pl, ".*\\.(las|laz)$"), full.names = TRUE, ignore.case = TRUE)
    ortho_files <- list.files(ortho_dir, pattern = paste0("^", pl, ".*\\.tif$"), full.names = TRUE, ignore.case = TRUE)
    if (length(las_files) == 0 || length(ortho_files) == 0) next
    
    cat(sprintf("  -> [RAW EXTRACTION] Processing Stand %s LiDAR & 6-Band Orthomosaic...\n", pl))
    las <- lidR::readLAS(las_files[1])
    if (lidR::is.empty(las)) next
    
    las <- lidR::classify_noise(las, lidR::ivf(res = 2, n = 6))
    las <- lidR::filter_poi(las, Classification != lidR::LASNOISE)
    if (!any(las$Classification == lidR::LASGROUND)) {
      las <- lidR::classify_ground(las, lidR::csf())
    }
    dtm  <- lidR::rasterize_terrain(las, res = chm_resolution, algorithm = lidR::tin())
    nlas <- lidR::normalize_height(las, lidR::tin())
    chm  <- lidR::rasterize_canopy(nlas, res = chm_resolution, algorithm = lidR::pitfree(thresholds = c(0, 2, 5, 10, 15), max_edge = c(0, 1.5)))
    
    ttops     <- lidR::locate_trees(chm, lidR::lmf(ws = fixed_window_size, hmin = hmin_threshold))
    nlas      <- lidR::segment_trees(nlas, lidR::dalponte2016(chm = chm, treetops = ttops, th_tree = th_tree_threshold))
    crowns    <- lidR::crown_metrics(nlas, func = ~list(ZTOP = max(Z)), geom = "convex")
    crowns_sf <- sf::st_as_sf(crowns)
    
    spec_list     <- build_spectral_raster_list(ortho_files[1])
    spec_list$DTM <- dtm
    
    gt_pl <- gt_df %>% filter(Plot == pl)
    if (nrow(gt_pl) == 0) next
    gt_sf   <- sf::st_as_sf(gt_pl, coords = c("Longitude_WGS84", "Latitude_WGS84"), crs = 4326, remove = FALSE)
    gt_proj <- sf::st_transform(gt_sf, sf::st_crs(crowns_sf))
    
    nearest_idx <- sf::st_nearest_feature(gt_proj, crowns_sf)
    for (i in seq_len(nrow(gt_proj))) {
      cid   <- crowns_sf$treeID[nearest_idx[i]]
      cgeom <- crowns_sf[nearest_idx[i], ]
      cbuff <- sf::st_buffer(cgeom, dist = buffer_distance)
      if (sf::st_is_empty(cbuff) || as.numeric(sf::st_area(cbuff)) <= min_crown_area_m2) cbuff <- cgeom
      
      # Standardized sampling geometry: 2D orthomosaics use the -0.3 m buffered polygon (cbuff),
      # whereas 3D LiDAR metrics use the unbuffered Dalponte crown cylinder (treeID == cid)
      t_las <- lidR::filter_poi(nlas, treeID == cid)
      if (lidR::is.empty(t_las)) next
      
      feat_row <- extract_single_tree_features(t_las, cbuff, gt_proj$Tree_ID[i], spec_list)
      if (!is.null(feat_row)) {
        meta_row <- sf::st_drop_geometry(gt_proj[i, ])
        meta_row$treeID <- cid
        out_rows[[length(out_rows) + 1]] <- cbind(meta_row, feat_row[, setdiff(names(feat_row), names(meta_row))])
      }
    }
  }
  if (length(out_rows) == 0) return(NULL)
  do.call(rbind, out_rows)
}

# ------------------------------------------------------------------------------
# 3. Feature Ingestion, Geodesic Coastal Distance, & Table 1 Generation
# ------------------------------------------------------------------------------
cat("[MODULE 1/8] Ingesting reference tree dataset & generating Stand Summary (Table 1)...\n")

master_features <- NULL
if (file.exists(output_feat_csv)) {
  cached_pooled <- read.csv(output_feat_csv, stringsAsFactors = FALSE)
  if (all(all_plots %in% unique(cached_pooled$Plot))) {
    master_features <- cached_pooled
    cat(sprintf("  -> Loaded verified pooled feature dataset (%d total segmented crowns; N = %d reference trees with 2026 foliage retention).\n",
                nrow(master_features), sum(!is.na(master_features$Foliage_Retention_2026))))
  }
}

if (is.null(master_features)) {
  if (file.exists(output_train_csv) && file.exists(output_test_csv)) {
    cat("  -> Reconstructing master_features_pooled.csv from archive feature partitions...\n")
    df_tr <- read.csv(output_train_csv, stringsAsFactors = FALSE)
    df_te <- read.csv(output_test_csv, stringsAsFactors = FALSE)
    com_cols <- intersect(names(df_tr), names(df_te))
    master_features <- rbind(df_tr[, com_cols], df_te[, com_cols])
    master_features <- master_features[!duplicated(paste(master_features$Plot, master_features$Tree_ID)), ]
  } else if (file.exists(master_gt_path)) {
    cat("  -> Executing raw 3D LiDAR and 6-band multispectral feature extraction...\n")
    master_gt <- read.csv(master_gt_path, stringsAsFactors = FALSE)
    master_features <- process_all_stands_from_raw(master_gt, las_dir_pooled, ortho_dir_pooled)
    if (is.null(master_features)) stop("Raw LAS/Ortho files not found in 01_LiDAR_LAS or 02_Orthos_Resampled.")
  } else {
    stop("Neither cached feature CSVs nor raw LAS/Ortho inputs were found in workspace.")
  }
}

# Compute minimum geodesic distance to the Pacific coastline (WGS 84 / EPSG:4326) if absent
if (!"Dist_Coast_km" %in% names(master_features) && all(c("Longitude_WGS84", "Latitude_WGS84") %in% names(master_features))) {
  oregon_coastline_wgs84 <- matrix(c(
    -124.21, 42.00, -124.35, 42.50, -124.42, 42.80, -124.45, 43.00,
    -124.42, 43.30, -124.22, 43.50, -124.12, 43.70, -124.10, 44.00,
    -124.08, 44.50, -124.02, 45.00, -123.97, 45.50, -124.00, 46.25
  ), ncol = 2, byrow = TRUE)
  coast_sf <- sf::st_sfc(sf::st_linestring(oregon_coastline_wgs84), crs = 4326)
  trees_sf <- sf::st_as_sf(master_features, coords = c("Longitude_WGS84", "Latitude_WGS84"), crs = 4326, remove = FALSE)
  master_features$Dist_Coast_km <- round(as.numeric(sf::st_distance(trees_sf, coast_sf)) / 1000.0, 2)
}

write.csv(master_features %>% filter(Plot %in% archive_set_a), output_train_csv, row.names = FALSE)
write.csv(master_features %>% filter(Plot %in% archive_set_b), output_test_csv,  row.names = FALSE)
write.csv(master_features, output_feat_csv, row.names = FALSE)

# Export Table 1: Stand-Level Geographic, Topographic, & Biometric Summary
table1_df <- master_features %>%
  group_by(Plot) %>%
  summarise(
    N_2026_Trees                     = sum(!is.na(Foliage_Retention_2026)),
    N_Total_Crowns                   = n(),
    Sampled_Trees_Ratio              = paste0(sum(!is.na(Foliage_Retention_2026)), " / ", n()),
    Latitude_DegN                    = round(mean(Latitude_WGS84, na.rm = TRUE), 4),
    Longitude_DegW                   = round(mean(Longitude_WGS84, na.rm = TRUE), 4),
    Mean_Elevation_m                 = round(mean(Elevation_m, na.rm = TRUE), 1),
    Coastal_Distance_km              = round(mean(Dist_Coast_km, na.rm = TRUE), 2),
    Mean_LiDAR_Canopy_Height_H_Max_m = round(mean(H_Max, na.rm = TRUE), 2),
    FR2026_Mean                      = round(mean(Foliage_Retention_2026, na.rm = TRUE), 2),
    FR2026_SD                        = round(sd(Foliage_Retention_2026, na.rm = TRUE), 2),
    FR2026_Min                       = round(min(Foliage_Retention_2026, na.rm = TRUE), 2),
    FR2026_Max                       = round(max(Foliage_Retention_2026, na.rm = TRUE), 2),
    FR2026_Formatted                 = sprintf("%.2f +/- %.2f (%.2f to %.2f)",
                                               mean(Foliage_Retention_2026, na.rm = TRUE),
                                               sd(Foliage_Retention_2026, na.rm = TRUE),
                                               min(Foliage_Retention_2026, na.rm = TRUE),
                                               max(Foliage_Retention_2026, na.rm = TRUE)),
    .groups = "drop"
  ) %>%
  arrange(Coastal_Distance_km)
write.csv(table1_df, output_table1_csv, row.names = FALSE)

# ------------------------------------------------------------------------------
# 4. Exploratory Screening (Table 3, Figure 1) & Tukey Power Transformations
# ------------------------------------------------------------------------------
cat("[MODULE 2/8] Executing Spearman rank screening (Table 3, Figure 1) & Tukey power transformations...\n")

valid_candidates <- intersect(c(domain1_spectral, domain2_lidar, domain3_site), names(master_features))

calc_skewness <- function(x) {
  x <- x[!is.na(x) & is.finite(x)]
  n <- length(x)
  if (n < 3 || sd(x) == 0) return(NA_real_)
  (sum((x - mean(x))^3) / n) / ((sum((x - mean(x))^2) / n)^(3/2))
}

calc_shapiro_p <- function(x) {
  x <- x[!is.na(x) & is.finite(x)]
  if (length(x) < 3 || length(unique(x)) < 3) return(NA_real_)
  tryCatch(shapiro.test(x)$p.value, error = function(e) NA_real_)
}

# Reference domain transformations for archival compatibility
master_features$log_Crown_Mean_CIG   <- log(pmax(master_features$Crown_Mean_CIG, 0.1))
master_features$log_Crown_Mean_GNDVI <- log(pmax(master_features$Crown_Mean_GNDVI, 0.01))
master_features$log_Crown_Mean_NDVI  <- log(pmax(master_features$Crown_Mean_NDVI, 0.01))
master_features$log_Intensity_Mean   <- log(pmax(master_features$Intensity_Mean, 1.0))
master_features$sqrt_H_Max           <- sqrt(pmax(master_features$H_Max, 0.0))
master_features$log_Dist_Coast_km    <- log(pmax(master_features$Dist_Coast_km, 0.001))
master_features$sqrt_Elevation_m     <- sqrt(pmax(master_features$Elevation_m, 0.0))

#' Screen Candidate Predictors Across Tukey's Ladder of Powers to Minimize Skewness
optimize_predictor_transformations <- function(df_full, df_ref, features, sym_thresh = skew_threshold) {
  skew_rows      <- list()
  hist_grobs     <- list()
  validated_map  <- list()
  
  for (feat in features) {
    x_ref  <- df_ref[[feat]]
    x_full <- df_full[[feat]]
    
    sk_raw <- calc_skewness(x_ref)
    sw_raw <- calc_shapiro_p(x_ref)
    
    min_val <- min(x_full, na.rm = TRUE)
    shift_c <- ifelse(min_val <= 0, abs(min_val) + 0.01, 0.0)
    
    xp_ref  <- x_ref + shift_c
    xp_full <- x_full + shift_c
    
    bc_fam <- ifelse(min_val <= 0, "yjPower", "bcPower")
    mle_lambda <- tryCatch({
      as.numeric(car::powerTransform(x_ref ~ 1, family = bc_fam)$lambda)
    }, error = function(e) NA_real_)
    
    cands_ref <- list(
      "Identity"  = x_ref,
      "ln"        = log(xp_ref),
      "sqrt"      = sqrt(xp_ref),
      "cuberoot"  = xp_ref^(1/3),
      "square"    = xp_ref^2,
      "cube"      = xp_ref^3
    )
    cands_full <- list(
      "Identity"  = x_full,
      "ln"        = log(xp_full),
      "sqrt"      = sqrt(xp_full),
      "cuberoot"  = xp_full^(1/3),
      "square"    = xp_full^2,
      "cube"      = xp_full^3
    )
    cand_labels <- c(
      "Identity"  = "Identity (Raw)",
      "ln"        = ifelse(shift_c > 0, sprintf("ln(x + %.2f)", shift_c), "ln(x)"),
      "sqrt"      = ifelse(shift_c > 0, sprintf("sqrt(x + %.2f)", shift_c), "sqrt(x)"),
      "cuberoot"  = ifelse(shift_c > 0, sprintf("(x + %.2f)^(1/3)", shift_c), "x^(1/3)"),
      "square"    = ifelse(shift_c > 0, sprintf("(x + %.2f)^2", shift_c), "x^2"),
      "cube"      = ifelse(shift_c > 0, sprintf("(x + %.2f)^3", shift_c), "x^3")
    )
    
    cand_skews   <- sapply(cands_ref, calc_skewness)
    non_id_names <- setdiff(names(cand_skews), "Identity")
    best_non_id  <- non_id_names[which.min(abs(cand_skews[non_id_names]))]
    best_sk_trn  <- cand_skews[[best_non_id]]
    best_sw_trn  <- calc_shapiro_p(cands_ref[[best_non_id]])
    
    if (abs(sk_raw) <= sym_thresh) {
      chosen_key <- "Identity"
      decision   <- sprintf("Kept Raw Identity (Already Symmetric: |g1| <= %.2f)", sym_thresh)
      col_name   <- feat
    } else if ((abs(sk_raw) - abs(best_sk_trn)) >= min_skew_improvement) {
      chosen_key <- best_non_id
      decision   <- sprintf("Retained %s (Reduced |Skew| %.3f -> %.3f)", cand_labels[[best_non_id]], abs(sk_raw), abs(best_sk_trn))
      col_name   <- paste0(best_non_id, "_", feat)
      df_full[[col_name]] <- cands_full[[best_non_id]]
    } else {
      chosen_key <- "Identity"
      decision   <- "Kept Raw Identity (No Transform Improved Symmetry)"
      col_name   <- feat
    }
    
    validated_map[[feat]] <- list(
      ColName       = col_name,
      Selected_Form = cand_labels[[chosen_key]],
      Best_Alt_Form = cand_labels[[best_non_id]],
      Raw_Skew      = round(sk_raw, 3),
      Best_Alt_Skew = round(best_sk_trn, 3),
      Final_Skew    = round(cand_skews[[chosen_key]], 3),
      MLE_Lambda    = round(mle_lambda, 2),
      Decision      = decision
    )
    
    skew_rows[[feat]] <- data.frame(
      Feature                 = feat,
      Raw_Skewness            = round(sk_raw, 3),
      Raw_Shapiro_p           = round(sw_raw, 4),
      MLE_Power_Lambda        = round(mle_lambda, 2),
      Best_Tukey_Candidate    = cand_labels[[best_non_id]],
      Candidate_Skewness      = round(best_sk_trn, 3),
      Candidate_Shapiro_p     = round(best_sw_trn, 4),
      Selected_Parametric_Var = col_name,
      Selected_Formula        = cand_labels[[chosen_key]],
      Final_Model_Skewness    = round(cand_skews[[chosen_key]], 3),
      Retention_Decision      = decision,
      stringsAsFactors        = FALSE
    )
    
    if (abs(sk_raw) > sym_thresh || feat %in% c("Intensity_Mean", "Dist_Coast_km", "Elevation_m")) {
      df_p <- data.frame(Raw = x_ref, Trn = cands_ref[[best_non_id]])
      is_retained <- (chosen_key != "Identity")
      
      p_r <- ggplot(df_p, aes(x = Raw)) +
        geom_histogram(bins = 12, fill = "#2b8cbe", color = "white", alpha = 0.85) + pub_theme +
        labs(title = paste("Raw:", feat),
             subtitle = sprintf("Skewness = %.2f | MLE Lambda = %.2f", sk_raw, mle_lambda),
             x = feat, y = "Count")
      
      p_t <- ggplot(df_p, aes(x = Trn)) +
        geom_histogram(bins = 12, fill = ifelse(is_retained, "#2ca25f", "#756bb1"), color = "white", alpha = 0.85) + pub_theme +
        labs(title = paste("Best Tukey Power:", cand_labels[[best_non_id]]),
             subtitle = sprintf("Skewness = %.2f (%s)", best_sk_trn, ifelse(is_retained, "Retained", "Raw Kept: Already Symmetric")),
             x = paste(cand_labels[[best_non_id]], "of", feat), y = "Count")
      
      hist_grobs[[length(hist_grobs) + 1]] <- p_r
      hist_grobs[[length(hist_grobs) + 1]] <- p_t
    }
  }
  
  list(
    Updated_DF    = df_full,
    Skew_Table    = do.call(rbind, skew_rows),
    Validated_Map = validated_map,
    Hist_Grobs    = hist_grobs
  )
}

df_valid_diag <- master_features %>% filter(!is.na(Foliage_Retention_2026))
opt_trans     <- optimize_predictor_transformations(master_features, df_valid_diag, valid_candidates, skew_threshold)

master_features         <- opt_trans$Updated_DF
df_valid_diag           <- master_features %>% filter(!is.na(Foliage_Retention_2026))
validated_transform_map <- opt_trans$Validated_Map

write.csv(master_features, output_feat_tr_csv, row.names = FALSE)
write.csv(opt_trans$Skew_Table, output_skew_csv, row.names = FALSE)

p_hist_grid <- gridExtra::marrangeGrob(grobs = opt_trans$Hist_Grobs, nrow = 4, ncol = 2,
                                       top = "Dynamic Tukey Power Transformation Screening (Green = Retained; Purple = Already Symmetric)")
ggsave(file.path(diag_plot_dir, "Predictor_Histograms_Raw_vs_Transformed.pdf"), p_hist_grid, width = 10.5, height = 12.0)

# Build Unified Table 3 (Spearman Rank Correlations & Transformation Diagnostics)
rank_list   <- list()
loess_plots <- list()
df_valid_diag$Plot <- factor(df_valid_diag$Plot, levels = sort(unique(as.character(df_valid_diag$Plot))))

for (feat in valid_candidates) {
  x_v <- df_valid_diag[[feat]]
  y_v <- df_valid_diag$Foliage_Retention_2026
  ok  <- which(!is.na(x_v) & !is.na(y_v))
  
  ct    <- suppressWarnings(cor.test(x_v[ok], y_v[ok], method = "spearman", exact = FALSE))
  r_val <- round(as.numeric(ct$estimate), 3)
  p_num <- ct$p.value
  p_fmt <- ifelse(p_num < 0.001, "< 0.001", as.character(round(p_num, 5)))
  
  dom_label <- case_when(
    feat %in% domain1_spectral ~ "Domain 1: Spectral",
    feat %in% domain2_lidar    ~ "Domain 2: 3D LiDAR",
    TRUE                       ~ "Domain 3: Site / Topo"
  )
  
  vm <- validated_transform_map[[feat]]
  
  rank_list[[feat]] <- data.frame(
    Feature                 = feat,
    Domain                  = dom_label,
    Spearman_r_FR2026       = r_val,
    Abs_r_FR2026            = abs(r_val),
    p_value                 = p_fmt,
    Raw_Skewness            = vm$Raw_Skew,
    MLE_Power_Lambda        = vm$MLE_Lambda,
    Best_Tukey_Transform    = vm$Best_Alt_Form,
    Best_Tukey_Skewness     = vm$Best_Alt_Skew,
    Selected_Parametric_Var = vm$ColName,
    Selected_Formula        = vm$Selected_Form,
    Final_Model_Skewness    = vm$Final_Skew,
    Retention_Decision      = vm$Decision,
    stringsAsFactors        = FALSE
  )
  
  clean_f <- gsub("_", " ", feat)
  p_str   <- ifelse(p_num < 0.001, "p < 0.001", paste0("p = ", round(p_num, 4)))
  p_loess <- ggplot(df_valid_diag, aes(x = .data[[feat]], y = Foliage_Retention_2026, color = Plot)) +
    geom_point(size = 3.0, alpha = 0.85) +
    geom_smooth(method = "loess", se = TRUE, color = "black", fill = "grey75", alpha = 0.35, linewidth = 0.9) +
    scale_color_brewer(palette = "Set3") +
    pub_theme +
    labs(title = paste("Foliage Retention vs.", clean_f),
         subtitle = sprintf("Spearman r = %.3f (%s) | LOESS 95%% CI", r_val, p_str),
         x = clean_f, y = "Foliage Retention (years)")
  loess_plots[[feat]] <- p_loess
  ggsave(file.path(plot_dir, paste0("FR2026_vs_", feat, ".png")), p_loess, width = 7.8, height = 5.5, dpi = 300, bg = "white")
}

ranking_df <- do.call(rbind, rank_list) %>% arrange(desc(Abs_r_FR2026))
write.csv(ranking_df, output_rank_csv, row.names = FALSE)

# Export Figure 1: 6-Panel Multi-Domain LOESS Functional Screening Grid (Journal Style: Panels a-f)
fig1_feats <- c("Crown_Mean_NDVI", "Crown_Mean_GNDVI", "Intensity_Mean", "Voxel_Core_Shell_Ratio", "Dist_Coast_km", "Elevation_m")
if (all(fig1_feats %in% names(loess_plots))) {
  p_fig1 <- gridExtra::grid.arrange(
    format_journal_panel(loess_plots[["Crown_Mean_NDVI"]],        "(a)", "none"),
    format_journal_panel(loess_plots[["Crown_Mean_GNDVI"]],       "(b)", "none"),
    format_journal_panel(loess_plots[["Intensity_Mean"]],         "(c)", "none"),
    format_journal_panel(loess_plots[["Voxel_Core_Shell_Ratio"]], "(d)", "none"),
    format_journal_panel(loess_plots[["Dist_Coast_km"]],          "(e)", "none"),
    format_journal_panel(loess_plots[["Elevation_m"]],            "(f)", "none"),
    ncol = 2
  )
  ggsave(file.path(plot_dir, "Multi_Domain_LOESS_Grid_6Panel.png"), p_fig1, width = 12.0, height = 13.0, dpi = 300, bg = "white")
}

# Box-Cox & Four-Panel OLS Residual Diagnostics on Response Variable
top_spec <- ranking_df %>% filter(Feature %in% domain1_spectral) %>% slice(1) %>% pull(Feature)
top_lid  <- ranking_df %>% filter(Feature %in% domain2_lidar)    %>% slice(1) %>% pull(Feature)
top_site <- ranking_df %>% filter(Feature %in% domain3_site)     %>% slice(1) %>% pull(Feature)

base_lm    <- lm(as.formula(paste("Foliage_Retention_2026 ~", paste(c(top_spec, top_lid, top_site), collapse = " + "))), data = df_valid_diag)
pt_res     <- tryCatch({ car::powerTransform(base_lm) }, error = function(e) NULL)
lambda_est <- if (!is.null(pt_res)) as.numeric(pt_res$lambda) else NA_real_

png(file.path(diag_plot_dir, "OLS_Residual_Normality_Diagnostics.png"), width = 2400, height = 2200, res = 300)
par(mfrow = c(2, 2))
plot(base_lm, main = "Baseline Triplet OLS Residual Diagnostics")
par(mfrow = c(1, 1))
dev.off()

write.csv(data.frame(
  Response_Variable     = "Foliage_Retention_2026",
  Tested_Predictors     = paste(c(top_spec, top_lid, top_site), collapse = " + "),
  BoxCox_Lambda         = round(lambda_est, 3),
  Abs_Diff_From_Unity   = round(abs(lambda_est - 1.0), 3),
  Max_Cooks_Distance    = round(max(cooks.distance(base_lm), na.rm = TRUE), 3),
  Recommended_Transform = if (is.na(lambda_est) || abs(lambda_est - 1.0) < boxcox_unity_tol) "No Transform Needed (Identity)" else "Transform Recommended",
  stringsAsFactors      = FALSE
), output_diag_csv, row.names = FALSE)

# ------------------------------------------------------------------------------
# 5. Parallel 11-Fold LOPO CV Grid Search Across 90 Domain Triplets (Table 4)
# ------------------------------------------------------------------------------
cat("[MODULE 3/8] Running 11-fold LOPO CV & in-sample benchmark across 90 triplets (Table 4)...\n")

triplet_grid <- expand.grid(Spectral = domain1_spectral, LiDAR = domain2_lidar, Topography = domain3_site, stringsAsFactors = FALSE)

compute_aicc <- function(fit) {
  if (is.null(fit)) return(NA_real_)
  n <- tryCatch(nobs(fit), error = function(e) length(residuals(fit)))
  k <- tryCatch(length(coef(fit)) + 1, error = function(e) length(lme4::fixef(fit)) + 2)
  if (n - k - 1 <= 0) return(NA_real_)
  aic_val <- tryCatch(AIC(fit), error = function(e) NA_real_)
  if (is.na(aic_val)) return(NA_real_)
  round(aic_val + (2 * k * (k + 1)) / (n - k - 1), 2)
}

compute_max_vif <- function(fit) {
  vif_vals <- tryCatch({ car::vif(fit) }, error = function(e) NA)
  if (all(is.na(vif_vals))) return(NA_real_)
  if (is.matrix(vif_vals)) vif_vals <- vif_vals[, 1]
  round(max(vif_vals, na.rm = TRUE), 2)
}

compute_glmm_r2 <- function(fit) {
  if (is.null(fit)) return(list(R2_m = NA_real_, R2_c = NA_real_))
  tryCatch({
    fix_pred <- predict(fit, re.form = NA)
    var_f    <- var(fix_pred)
    vc       <- as.data.frame(lme4::VarCorr(fit))
    var_a    <- sum(vc$vcov[vc$grp != "Residual"])
    var_e    <- sum(vc$vcov[vc$grp == "Residual"])
    den      <- var_f + var_a + var_e
    if (den <= 0) return(list(R2_m = NA_real_, R2_c = NA_real_))
    list(R2_m = round(var_f / den, 3), R2_c = round((var_f + var_a) / den, 3))
  }, error = function(e) list(R2_m = NA_real_, R2_c = NA_real_))
}

calc_insample_metrics <- function(act, prd) {
  v <- which(!is.na(prd) & !is.na(act))
  if (length(v) == 0) return(list(InSample_RMSE = NA_real_, InSample_R2 = NA_real_))
  a <- act[v]; p <- prd[v]
  rmse <- sqrt(mean((a - p)^2))
  r2   <- 1 - (sum((a - p)^2) / sum((a - mean(a))^2))
  list(InSample_RMSE = round(rmse, 3), InSample_R2 = round(r2, 3))
}

#' Evaluate All 90 Domain-Binned Triplets Across Six Modeling Frameworks Under 11-Fold LOPO CV
run_parallel_lopo_grid <- function(df, target_col, grid_df) {
  valid_df <- df %>% filter(!is.na(.data[[target_col]])) %>% filter(Plot %in% all_plots)
  plots    <- unique(valid_df$Plot)
  n_grid   <- nrow(grid_df)
  
  rf_res  <- vector("list", n_grid); svm_res    <- vector("list", n_grid)
  lme_res <- vector("list", n_grid); lme_th_res <- vector("list", n_grid)
  ols_res <- vector("list", n_grid); ols_th_res <- vector("list", n_grid)
  
  pb <- txtProgressBar(min = 0, max = n_grid, style = 3)
  
  for (k in seq_len(n_grid)) {
    spec_v <- grid_df$Spectral[k]
    lid_v  <- grid_df$LiDAR[k]
    topo_v <- grid_df$Topography[k]
    feats  <- c(spec_v, lid_v, topo_v)
    
    spec_th  <- validated_transform_map[[spec_v]]$ColName
    lid_th   <- validated_transform_map[[lid_v]]$ColName
    topo_th  <- validated_transform_map[[topo_v]]$ColName
    feats_th <- c(spec_th, lid_th, topo_th)
    
    sub_df <- valid_df %>% filter(if_all(all_of(unique(c(feats, feats_th))), ~ !is.na(.)))
    
    oof_act    <- sub_df[[target_col]]
    oof_rf     <- rep(NA_real_, nrow(sub_df))
    oof_svm    <- rep(NA_real_, nrow(sub_df))
    oof_lme    <- rep(NA_real_, nrow(sub_df))
    oof_lme_th <- rep(NA_real_, nrow(sub_df))
    oof_ols    <- rep(NA_real_, nrow(sub_df))
    oof_ols_th <- rep(NA_real_, nrow(sub_df))
    
    f_str        <- paste(target_col, "~", paste(feats, collapse = " + "))
    f_th_ols_str <- paste(target_col, "~", paste(feats_th, collapse = " + "))
    f_lme_str    <- paste(target_col, "~", paste(feats, collapse = " + "), "+ (1|Plot)")
    f_lme_th_str <- paste(target_col, "~", paste(feats_th, collapse = " + "), "+ (1|Plot)")
    
    set.seed(seed_grid_base + k)
    fit_rf_full     <- tryCatch(randomForest::randomForest(x = sub_df[, feats, drop = FALSE], y = oof_act, ntree = rf_ntree, mtry = rf_mtry_triplet), error = function(e) NULL)
    ins_rf          <- if (!is.null(fit_rf_full)) calc_insample_metrics(oof_act, as.numeric(predict(fit_rf_full, newdata = sub_df[, feats, drop = FALSE]))) else list(InSample_RMSE = NA_real_, InSample_R2 = NA_real_)
    
    fit_svm_full    <- tryCatch(e1071::svm(as.formula(f_str), data = sub_df, kernel = svm_kernel, cost = svm_cost, epsilon = svm_epsilon, scale = svm_scale), error = function(e) NULL)
    ins_svm         <- if (!is.null(fit_svm_full)) calc_insample_metrics(oof_act, as.numeric(predict(fit_svm_full, newdata = sub_df[, feats, drop = FALSE]))) else list(InSample_RMSE = NA_real_, InSample_R2 = NA_real_)
    
    fit_ols_full    <- tryCatch(lm(as.formula(f_str), data = sub_df), error = function(e) NULL)
    aicc_ols_val    <- compute_aicc(fit_ols_full)
    vif_ols_val     <- compute_max_vif(fit_ols_full)
    ins_ols         <- if (!is.null(fit_ols_full)) calc_insample_metrics(oof_act, as.numeric(fitted(fit_ols_full))) else list(InSample_RMSE = NA_real_, InSample_R2 = NA_real_)
    
    fit_olsth_full  <- tryCatch(lm(as.formula(f_th_ols_str), data = sub_df), error = function(e) NULL)
    aicc_olsth_val  <- compute_aicc(fit_olsth_full)
    vif_olsth_val   <- compute_max_vif(fit_olsth_full)
    ins_olsth       <- if (!is.null(fit_olsth_full)) calc_insample_metrics(oof_act, as.numeric(fitted(fit_olsth_full))) else list(InSample_RMSE = NA_real_, InSample_R2 = NA_real_)
    
    fit_lme_full    <- tryCatch(lme4::lmer(as.formula(f_lme_str), data = sub_df, REML = FALSE), error = function(e) NULL)
    aicc_lme_val    <- compute_aicc(fit_lme_full)
    r2_lme_full     <- compute_glmm_r2(fit_lme_full)
    ins_lme         <- if (!is.null(fit_lme_full)) calc_insample_metrics(oof_act, as.numeric(fitted(fit_lme_full))) else list(InSample_RMSE = NA_real_, InSample_R2 = NA_real_)
    
    fit_lmeth_full  <- tryCatch(lme4::lmer(as.formula(f_lme_th_str), data = sub_df, REML = FALSE), error = function(e) NULL)
    aicc_lmeth_val  <- compute_aicc(fit_lmeth_full)
    r2_lmeth_full   <- compute_glmm_r2(fit_lmeth_full)
    ins_lmeth       <- if (!is.null(fit_lmeth_full)) calc_insample_metrics(oof_act, as.numeric(fitted(fit_lmeth_full))) else list(InSample_RMSE = NA_real_, InSample_R2 = NA_real_)
    
    for (p in plots) {
      tr_idx <- which(sub_df$Plot != p)
      te_idx <- which(sub_df$Plot == p)
      if (length(te_idx) == 0 || length(tr_idx) < (length(feats) + 1)) next
      
      tr_d <- droplevels(sub_df[tr_idx, , drop = FALSE])
      te_d <- droplevels(sub_df[te_idx, , drop = FALSE])
      
      set.seed(seed_grid_base + k)
      rf_m <- tryCatch(randomForest::randomForest(x = tr_d[, feats, drop = FALSE], y = tr_d[[target_col]], ntree = rf_ntree, mtry = rf_mtry_triplet), error = function(e) NULL)
      if (!is.null(rf_m)) oof_rf[te_idx] <- as.numeric(predict(rf_m, newdata = te_d[, feats, drop = FALSE]))
      
      svm_m <- tryCatch(e1071::svm(as.formula(f_str), data = tr_d, kernel = svm_kernel, cost = svm_cost, epsilon = svm_epsilon, scale = svm_scale), error = function(e) NULL)
      if (!is.null(svm_m)) oof_svm[te_idx] <- as.numeric(predict(svm_m, newdata = te_d[, feats, drop = FALSE]))
      
      lme_m <- tryCatch(lme4::lmer(as.formula(f_lme_str), data = tr_d, REML = FALSE), error = function(e) NULL)
      if (!is.null(lme_m)) oof_lme[te_idx] <- as.numeric(predict(lme_m, newdata = te_d[, feats, drop = FALSE], re.form = NA))
      
      lmeth_m <- tryCatch(lme4::lmer(as.formula(f_lme_th_str), data = tr_d, REML = FALSE), error = function(e) NULL)
      if (!is.null(lmeth_m)) oof_lme_th[te_idx] <- as.numeric(predict(lmeth_m, newdata = te_d[, feats_th, drop = FALSE], re.form = NA))
      
      ols_m <- tryCatch(lm(as.formula(f_str), data = tr_d), error = function(e) NULL)
      if (!is.null(ols_m)) oof_ols[te_idx] <- as.numeric(predict(ols_m, newdata = te_d[, feats, drop = FALSE]))
      
      olsth_m <- tryCatch(lm(as.formula(f_th_ols_str), data = tr_d), error = function(e) NULL)
      if (!is.null(olsth_m)) oof_ols_th[te_idx] <- as.numeric(predict(olsth_m, newdata = te_d[, feats_th, drop = FALSE]))
    }
    
    calc_m <- function(act, prd) {
      v <- which(!is.na(prd))
      if (length(v) == 0) return(data.frame(RMSE = NA_real_, MAE = NA_real_, R2 = NA_real_, Spearman_r = NA_real_, Slope_Beta1 = NA_real_, Var_Retained_Pct = NA_real_))
      a <- act[v]; p <- prd[v]
      rmse  <- sqrt(mean((a - p)^2))
      mae   <- mean(abs(a - p))
      r_val <- suppressWarnings(cor(a, p, method = "spearman"))
      r2    <- 1 - (sum((a - p)^2) / sum((a - mean(a))^2))
      b1    <- as.numeric(coef(lm(p ~ a))[2])
      v_ret <- (var(p, na.rm = TRUE) / var(a, na.rm = TRUE)) * 100
      data.frame(RMSE = round(rmse, 3), MAE = round(mae, 3), R2 = round(r2, 3), Spearman_r = round(r_val, 3),
                 Slope_Beta1 = round(b1, 2), Var_Retained_Pct = round(v_ret, 1))
    }
    
    b_info <- data.frame(Triplet_ID = k, Spectral = spec_v, LiDAR = lid_v, Topography = topo_v, Features_Formula = paste(feats, collapse = " + "), stringsAsFactors = FALSE)
    b_th   <- data.frame(Triplet_ID = k, Spectral = spec_th, LiDAR = lid_th, Topography = topo_th, Features_Formula = paste(feats_th, collapse = " + "), stringsAsFactors = FALSE)
    
    rf_res[[k]]     <- cbind(b_info, Model_Type = "Random Forest", calc_m(oof_act, oof_rf), InSample_RMSE = ins_rf$InSample_RMSE, InSample_R2 = ins_rf$InSample_R2)
    svm_res[[k]]    <- cbind(b_info, Model_Type = "Support Vector Machine", calc_m(oof_act, oof_svm), InSample_RMSE = ins_svm$InSample_RMSE, InSample_R2 = ins_svm$InSample_R2)
    lme_res[[k]]    <- cbind(b_info, Model_Type = "Linear Mixed-Effects (Raw)", calc_m(oof_act, oof_lme), InSample_RMSE = ins_lme$InSample_RMSE, InSample_R2 = ins_lme$InSample_R2, AICc = aicc_lme_val, R2_m = r2_lme_full$R2_m, R2_c = r2_lme_full$R2_c, Max_VIF = vif_ols_val)
    lme_th_res[[k]] <- cbind(b_th,   Model_Type = "LME Transformed", calc_m(oof_act, oof_lme_th), InSample_RMSE = ins_lmeth$InSample_RMSE, InSample_R2 = ins_lmeth$InSample_R2, AICc = aicc_lmeth_val, R2_m = r2_lmeth_full$R2_m, R2_c = r2_lmeth_full$R2_c, Max_VIF = vif_olsth_val)
    ols_res[[k]]    <- cbind(b_info, Model_Type = "OLS Linear (Raw)", calc_m(oof_act, oof_ols), InSample_RMSE = ins_ols$InSample_RMSE, InSample_R2 = ins_ols$InSample_R2, AICc = aicc_ols_val, Max_VIF = vif_ols_val)
    ols_th_res[[k]] <- cbind(b_th,   Model_Type = "OLS Transformed", calc_m(oof_act, oof_ols_th), InSample_RMSE = ins_olsth$InSample_RMSE, InSample_R2 = ins_olsth$InSample_R2, AICc = aicc_olsth_val, Max_VIF = vif_olsth_val)
    
    setTxtProgressBar(pb, k)
  }
  close(pb)
  
  list(
    RF        = do.call(rbind, rf_res)     %>% arrange(RMSE),
    SVM       = do.call(rbind, svm_res)    %>% arrange(RMSE),
    LME       = do.call(rbind, lme_res)    %>% arrange(RMSE),
    LME_TRANS = do.call(rbind, lme_th_res) %>% arrange(RMSE),
    OLS       = do.call(rbind, ols_res)    %>% arrange(RMSE),
    OLS_TRANS = do.call(rbind, ols_th_res) %>% arrange(RMSE)
  )
}

lopo_all <- run_parallel_lopo_grid(master_features, "Foliage_Retention_2026", triplet_grid)

write.csv(lopo_all$RF,        file.path(out_dir, "grid_search_Random_Forest.csv"), row.names = FALSE)
write.csv(lopo_all$SVM,       file.path(out_dir, "grid_search_SVM.csv"), row.names = FALSE)
write.csv(lopo_all$LME,       file.path(out_dir, "grid_search_LME_Raw.csv"), row.names = FALSE)
write.csv(lopo_all$LME_TRANS, file.path(out_dir, "grid_search_LME_Transformed.csv"), row.names = FALSE)
write.csv(lopo_all$OLS,       file.path(out_dir, "grid_search_OLS_Linear.csv"), row.names = FALSE)
write.csv(lopo_all$OLS_TRANS, file.path(out_dir, "grid_search_OLS_Transformed.csv"), row.names = FALSE)

# Compile Table 4: Multi-Framework Out-of-Fold & In-Sample Benchmark Summary
c_rf   <- lopo_all$RF[1, ]
c_svm  <- lopo_all$SVM[1, ]
c_lme  <- lopo_all$LME[1, ]
c_lmtr <- lopo_all$LME_TRANS[1, ]
c_ols  <- lopo_all$OLS[1, ]
c_oltr <- lopo_all$OLS_TRANS[1, ]

parallel_summary <- data.frame(
  Model_Framework    = c("Random Forest (RF)", "Support Vector Machine (SVM)", "Linear Mixed-Effects (LME Raw)", "LME Transformed", "OLS Linear Regression (Raw)", "OLS Transformed"),
  Top_Ranked_Triplet = c(c_rf$Features_Formula, c_svm$Features_Formula, c_lme$Features_Formula, c_lmtr$Features_Formula, c_ols$Features_Formula, c_oltr$Features_Formula),
  LOPO_RMSE_Years    = c(c_rf$RMSE, c_svm$RMSE, c_lme$RMSE, c_lmtr$RMSE, c_ols$RMSE, c_oltr$RMSE),
  LOPO_MAE_Years     = c(c_rf$MAE, c_svm$MAE, c_lme$MAE, c_lmtr$MAE, c_ols$MAE, c_oltr$MAE),
  LOPO_R2            = c(c_rf$R2, c_svm$R2, c_lme$R2, c_lmtr$R2, c_ols$R2, c_oltr$R2),
  Spearman_r         = c(c_rf$Spearman_r, c_svm$Spearman_r, c_lme$Spearman_r, c_lmtr$Spearman_r, c_ols$Spearman_r, c_oltr$Spearman_r),
  Slope_Beta1        = c(c_rf$Slope_Beta1, c_svm$Slope_Beta1, c_lme$Slope_Beta1, c_lmtr$Slope_Beta1, c_ols$Slope_Beta1, c_oltr$Slope_Beta1),
  Var_Retained_Pct   = c(c_rf$Var_Retained_Pct, c_svm$Var_Retained_Pct, c_lme$Var_Retained_Pct, c_lmtr$Var_Retained_Pct, c_ols$Var_Retained_Pct, c_oltr$Var_Retained_Pct),
  InSample_RMSE      = c(c_rf$InSample_RMSE, c_svm$InSample_RMSE, c_lme$InSample_RMSE, c_lmtr$InSample_RMSE, c_ols$InSample_RMSE, c_oltr$InSample_RMSE),
  InSample_R2        = c(c_rf$InSample_R2, c_svm$InSample_R2, c_lme$InSample_R2, c_lmtr$InSample_R2, c_ols$InSample_R2, c_oltr$InSample_R2),
  Marginal_R2_m      = c("N/A", "N/A", as.character(c_lme$R2_m), as.character(c_lmtr$R2_m), "N/A", "N/A"),
  Conditional_R2_c   = c("N/A", "N/A", as.character(c_lme$R2_c), as.character(c_lmtr$R2_c), "N/A", "N/A"),
  AICc               = c("N/A", "N/A", as.character(c_lme$AICc), as.character(c_lmtr$AICc), as.character(c_ols$AICc), as.character(c_oltr$AICc)),
  Max_VIF            = c("N/A", "N/A", as.character(c_lme$Max_VIF), as.character(c_lmtr$Max_VIF), as.character(c_ols$Max_VIF), as.character(c_oltr$Max_VIF)),
  stringsAsFactors   = FALSE
)
write.csv(parallel_summary, output_parallel_csv, row.names = FALSE)

# ------------------------------------------------------------------------------
# 6. Parametric Biometrics (Table 5), Permutation Importance (Figure 3), & PDPs (Figure 4)
# ------------------------------------------------------------------------------
cat("[MODULE 4/8] Computing parametric biometrics (Table 5) & top-ranked permutation importance (Figure 3)...\n")

safe_extract_drop1 <- function(d_tab, pred_names) {
  if (is.null(d_tab)) return(rep("N/A", length(pred_names)))
  p_col <- grep("Pr", colnames(d_tab), value = TRUE)
  if (length(p_col) == 0) return(rep("N/A", length(pred_names)))
  p_col <- p_col[1]
  sapply(pred_names, function(pn) {
    if (pn %in% rownames(d_tab) && !is.na(d_tab[pn, p_col])) {
      format.pval(d_tab[pn, p_col], digits = 3, eps = 0.001)
    } else { "N/A" }
  }, USE.NAMES = FALSE)
}

compute_biometric_table <- function(df, target_col) {
  valid_sub <- df %>% filter(!is.na(.data[[target_col]]))
  
  build_ols_block <- function(formula_str, label_str) {
    f_o <- as.formula(paste(target_col, "~", formula_str))
    m_o <- lm(f_o, data = valid_sub); s_o <- summary(m_o)
    d_o <- tryCatch(drop1(m_o, test = "F"), error = function(e) NULL)
    p_names <- rownames(s_o$coefficients)
    data.frame(
      Model_Type       = label_str,
      Predictor        = p_names,
      Beta             = round(s_o$coefficients[, "Estimate"], 4),
      SE               = round(s_o$coefficients[, "Std. Error"], 4),
      t_or_z_value     = round(s_o$coefficients[, "t value"], 3),
      p_value          = format.pval(s_o$coefficients[, "Pr(>|t|)"], digits = 3, eps = 0.001),
      Deletion_p_value = safe_extract_drop1(d_o, p_names),
      Max_VIF          = ifelse(p_names == "(Intercept)", "N/A", as.character(compute_max_vif(m_o))),
      stringsAsFactors = FALSE
    )
  }
  
  build_lme_block <- function(formula_str, label_str) {
    f_l <- as.formula(paste(target_col, "~", formula_str, "+ (1|Plot)"))
    m_l <- lme4::lmer(f_l, data = valid_sub, REML = FALSE); s_l <- summary(m_l)
    d_l <- tryCatch(drop1(m_l, test = "Chisq"), error = function(e) NULL)
    p_names <- rownames(s_l$coefficients)
    vif_val <- compute_max_vif(lm(as.formula(paste(target_col, "~", formula_str)), data = valid_sub))
    data.frame(
      Model_Type       = label_str,
      Predictor        = p_names,
      Beta             = round(s_l$coefficients[, "Estimate"], 4),
      SE               = round(s_l$coefficients[, "Std. Error"], 4),
      t_or_z_value     = round(s_l$coefficients[, "t value"], 3),
      p_value          = "N/A (LME)",
      Deletion_p_value = safe_extract_drop1(d_l, p_names),
      Max_VIF          = ifelse(p_names == "(Intercept)", "N/A", as.character(vif_val)),
      stringsAsFactors = FALSE
    )
  }
  
  rbind(
    build_ols_block(c_ols$Features_Formula,  "OLS Linear (Raw)"),
    build_ols_block(c_oltr$Features_Formula, "OLS Transformed"),
    build_lme_block(c_lme$Features_Formula,  "Linear Mixed-Effects (Raw)"),
    build_lme_block(c_lmtr$Features_Formula, "LME Transformed")
  )
}
write.csv(compute_biometric_table(master_features, "Foliage_Retention_2026"), output_biom_csv, row.names = FALSE)

#' Compute Synchronized In-Sample and Out-of-Fold LOPO CV Permutation Feature Importance
calc_perm_importance <- function(df, target_col, feats, m_type, triplet_id) {
  v_sub <- df %>% filter(!is.na(.data[[target_col]])) %>% filter(if_all(all_of(feats), ~ !is.na(.)))
  plots <- unique(v_sub$Plot)
  f_s   <- paste(target_col, "~", paste(feats, collapse = " + "))
  
  fit_ins <- if (m_type == "RF") {
    set.seed(seed_grid_base + triplet_id)
    randomForest::randomForest(x = v_sub[, feats, drop = FALSE], y = v_sub[[target_col]], ntree = rf_ntree, mtry = rf_mtry_triplet)
  } else {
    e1071::svm(as.formula(f_s), data = v_sub, kernel = svm_kernel, cost = svm_cost, epsilon = svm_epsilon, scale = svm_scale)
  }
  base_rmse_ins <- sqrt(mean((v_sub[[target_col]] - as.numeric(predict(fit_ins, newdata = v_sub[, feats, drop = FALSE])))^2))
  
  oof_base_pred <- rep(NA_real_, nrow(v_sub))
  for (p in plots) {
    tr_i <- which(v_sub$Plot != p); te_i <- which(v_sub$Plot == p)
    tr_d <- droplevels(v_sub[tr_i, , drop = FALSE]); te_d <- droplevels(v_sub[te_i, , drop = FALSE])
    if (m_type == "RF") {
      set.seed(seed_grid_base + triplet_id)
      m_oof <- randomForest::randomForest(x = tr_d[, feats, drop = FALSE], y = tr_d[[target_col]], ntree = rf_ntree, mtry = rf_mtry_triplet)
      oof_base_pred[te_i] <- as.numeric(predict(m_oof, newdata = te_d[, feats, drop = FALSE]))
    } else {
      m_oof <- e1071::svm(as.formula(f_s), data = tr_d, kernel = svm_kernel, cost = svm_cost, epsilon = svm_epsilon, scale = svm_scale)
      oof_base_pred[te_i] <- as.numeric(predict(m_oof, newdata = te_d[, feats, drop = FALSE]))
    }
  }
  lopo_base_rmse <- sqrt(mean((v_sub[[target_col]] - oof_base_pred)^2, na.rm = TRUE))
  
  imp <- list()
  for (f in feats) {
    set.seed(seed_permutation)
    perm_sub <- v_sub; perm_sub[[f]] <- sample(perm_sub[[f]])
    
    perm_rmse_ins <- sqrt(mean((v_sub[[target_col]] - as.numeric(predict(fit_ins, newdata = perm_sub[, feats, drop = FALSE])))^2))
    diff_ins      <- perm_rmse_ins - base_rmse_ins
    
    oof_perm_pred <- rep(NA_real_, nrow(v_sub))
    for (p in plots) {
      tr_i <- which(v_sub$Plot != p); te_i <- which(v_sub$Plot == p)
      tr_d <- droplevels(v_sub[tr_i, , drop = FALSE]); te_d <- droplevels(perm_sub[te_i, , drop = FALSE])
      if (m_type == "RF") {
        set.seed(seed_grid_base + triplet_id)
        m_oof <- randomForest::randomForest(x = tr_d[, feats, drop = FALSE], y = tr_d[[target_col]], ntree = rf_ntree, mtry = rf_mtry_triplet)
        oof_perm_pred[te_i] <- as.numeric(predict(m_oof, newdata = te_d[, feats, drop = FALSE]))
      } else {
        m_oof <- e1071::svm(as.formula(f_s), data = tr_d, kernel = svm_kernel, cost = svm_cost, epsilon = svm_epsilon, scale = svm_scale)
        oof_perm_pred[te_i] <- as.numeric(predict(m_oof, newdata = te_d[, feats, drop = FALSE]))
      }
    }
    lopo_perm_rmse <- sqrt(mean((v_sub[[target_col]] - oof_perm_pred)^2, na.rm = TRUE))
    lopo_diff      <- lopo_perm_rmse - lopo_base_rmse
    
    imp[[f]] <- data.frame(
      Model              = m_type,
      Feature            = f,
      Baseline_RMSE      = round(base_rmse_ins, 3),
      Permuted_RMSE      = round(perm_rmse_ins, 3),
      RMSE_Increase      = round(diff_ins, 3),
      Pct_Inc_RMSE       = round((diff_ins / base_rmse_ins) * 100, 2),
      LOPO_Baseline_RMSE = round(lopo_base_rmse, 3),
      LOPO_Permuted_RMSE = round(lopo_perm_rmse, 3),
      LOPO_RMSE_Increase = round(lopo_diff, 3),
      LOPO_Pct_Inc_RMSE  = round((lopo_diff / lopo_base_rmse) * 100, 2),
      stringsAsFactors   = FALSE
    )
  }
  do.call(rbind, imp)
}

rf_feats_c  <- unlist(strsplit(c_rf$Features_Formula, " + ", fixed = TRUE))
svm_feats_c <- unlist(strsplit(c_svm$Features_Formula, " + ", fixed = TRUE))

perm_summary <- rbind(
  calc_perm_importance(master_features, "Foliage_Retention_2026", rf_feats_c,  "RF",  c_rf$Triplet_ID),
  calc_perm_importance(master_features, "Foliage_Retention_2026", svm_feats_c, "SVM", c_svm$Triplet_ID)
)
write.csv(perm_summary, output_perm_csv, row.names = FALSE)

perm_plot_df <- perm_summary
perm_plot_df$Clean_Feature <- gsub("_", " ", perm_plot_df$Feature)

p_perm_bar <- ggplot(perm_plot_df, aes(x = reorder(Clean_Feature, LOPO_Pct_Inc_RMSE), y = LOPO_Pct_Inc_RMSE, fill = Model)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.65, alpha = 0.88) +
  scale_fill_manual(values = c("RF" = "#2b8cbe", "SVM" = "#e6550d")) +
  coord_flip() + pub_theme +
  labs(title = NULL, subtitle = NULL,
       x = "Predictor Variable", y = "Out-of-Fold LOPO % Increase in RMSE when Feature Permuted", fill = "Modeling Framework")
ggsave(file.path(ml_eval_dir, "Top_Ranked_Permutation_Feature_Importance.png"), p_perm_bar, width = 8.5, height = 4.5, dpi = 300, bg = "white")

# ------------------------------------------------------------------------------
# 7. Partial Dependence Plots (Figure 4) via `pdp::partial` (Journal Style: a-c)
# ------------------------------------------------------------------------------
cat("[MODULE 5/8] Generating Partial Dependence Plots (Figure 4) via pdp::partial...\n")

#' Extract Full-Sample and 11-Fold LOPO CV Partial Dependence Curves Using `pdp::partial`
compute_top_ranked_pdp <- function(df, target_col, feats, rf_id, svm_id, grid_res = pdp_grid_res) {
  v_sub <- df %>% filter(!is.na(.data[[target_col]])) %>% filter(if_all(all_of(feats), ~ !is.na(.)))
  plots <- unique(v_sub$Plot)
  f_s   <- paste(target_col, "~", paste(feats, collapse = " + "))
  
  set.seed(seed_grid_base + rf_id)
  fit_rf <- randomForest::randomForest(x = v_sub[, feats, drop = FALSE], y = v_sub[[target_col]],
                                       ntree = rf_ntree, mtry = rf_mtry_triplet)
  fit_svm <- e1071::svm(as.formula(f_s), data = v_sub, kernel = svm_kernel,
                        cost = svm_cost, epsilon = svm_epsilon, scale = svm_scale)
  
  pdp_rows  <- list()
  pdp_plots <- list()
  
  for (f in feats) {
    grid_vals <- seq(min(v_sub[[f]], na.rm = TRUE), max(v_sub[[f]], na.rm = TRUE), length.out = grid_res)
    pred_grid <- data.frame(grid_vals); names(pred_grid) <- f
    
    # Full-sample PDP curves via pdp::partial()
    pdp_rf_full  <- pdp::partial(fit_rf,  pred.var = f, pred.grid = pred_grid, train = v_sub[, feats, drop = FALSE], progress = "none")
    pdp_svm_full <- pdp::partial(fit_svm, pred.var = f, pred.grid = pred_grid, train = v_sub, progress = "none")
    
    # 11-Fold LOPO CV PDP curves to quantify cross-stand functional stability
    rf_fold_mat  <- matrix(NA_real_, nrow = grid_res, ncol = length(plots))
    svm_fold_mat <- matrix(NA_real_, nrow = grid_res, ncol = length(plots))
    
    for (idx in seq_along(plots)) {
      p <- plots[idx]
      tr_d <- droplevels(v_sub[v_sub$Plot != p, , drop = FALSE])
      
      set.seed(seed_grid_base + rf_id)
      m_rf_f <- randomForest::randomForest(x = tr_d[, feats, drop = FALSE], y = tr_d[[target_col]],
                                           ntree = rf_ntree, mtry = rf_mtry_triplet)
      m_svm_f <- e1071::svm(as.formula(f_s), data = tr_d, kernel = svm_kernel,
                            cost = svm_cost, epsilon = svm_epsilon, scale = svm_scale)
      
      rf_fold_mat[, idx]  <- pdp::partial(m_rf_f,  pred.var = f, pred.grid = pred_grid, train = tr_d[, feats, drop = FALSE], progress = "none")$yhat
      svm_fold_mat[, idx] <- pdp::partial(m_svm_f, pred.var = f, pred.grid = pred_grid, train = tr_d, progress = "none")$yhat
    }
    
    df_f <- rbind(
      data.frame(
        Feature        = f,
        Model          = "Random Forest (RF)",
        Grid_Value     = grid_vals,
        PDP_Full       = round(pdp_rf_full$yhat, 4),
        PDP_LOPO_Mean  = round(rowMeans(rf_fold_mat, na.rm = TRUE), 4),
        PDP_LOPO_SD    = round(apply(rf_fold_mat, 1, sd, na.rm = TRUE), 4),
        stringsAsFactors = FALSE
      ),
      data.frame(
        Feature        = f,
        Model          = "Support Vector Machine (SVM)",
        Grid_Value     = grid_vals,
        PDP_Full       = round(pdp_svm_full$yhat, 4),
        PDP_LOPO_Mean  = round(rowMeans(svm_fold_mat, na.rm = TRUE), 4),
        PDP_LOPO_SD    = round(apply(svm_fold_mat, 1, sd, na.rm = TRUE), 4),
        stringsAsFactors = FALSE
      )
    )
    pdp_rows[[f]] <- df_f
    
    rug_df <- data.frame(x_obs = v_sub[[f]])
    
    pdp_plots[[f]] <- ggplot(df_f, aes(x = Grid_Value, y = PDP_Full, color = Model, fill = Model)) +
      geom_hline(yintercept = triage_threshold_yrs, linetype = "dotted", color = "grey35", linewidth = 0.65) +
      geom_ribbon(aes(ymin = PDP_LOPO_Mean - PDP_LOPO_SD, ymax = PDP_LOPO_Mean + PDP_LOPO_SD),
                  alpha = 0.18, color = NA) +
      geom_line(aes(y = PDP_LOPO_Mean), linetype = "dashed", linewidth = 0.75, alpha = 0.85) +
      geom_line(linewidth = 1.15) +
      geom_rug(data = rug_df, aes(x = x_obs), inherit.aes = FALSE, sides = "b", color = "grey25", alpha = 0.65) +
      scale_color_manual(values = c("Random Forest (RF)" = "#2b8cbe", "Support Vector Machine (SVM)" = "#e6550d")) +
      scale_fill_manual(values  = c("Random Forest (RF)" = "#2b8cbe", "Support Vector Machine (SVM)" = "#e6550d")) +
      coord_cartesian(ylim = c(1.6, 3.2)) +
      pub_theme +
      labs(
        title    = NULL,
        subtitle = NULL,
        x        = gsub("_", " ", f),
        y        = "Marginal Predicted Retention (years)",
        color    = "Modeling Framework",
        fill     = "Modeling Framework"
      )
  }
  
  list(PDP_Table = do.call(rbind, pdp_rows), PDP_Plots = pdp_plots)
}

pdp_res <- compute_top_ranked_pdp(master_features, "Foliage_Retention_2026", rf_feats_c, c_rf$Triplet_ID, c_svm$Triplet_ID)
write.csv(pdp_res$PDP_Table, output_pdp_csv, row.names = FALSE)

p_pdp_grid <- gridExtra::grid.arrange(
  format_journal_panel(pdp_res$PDP_Plots[[1]], "(a)", "none"),
  format_journal_panel(pdp_res$PDP_Plots[[2]], "(b)", "none"),
  format_journal_panel(pdp_res$PDP_Plots[[3]], "(c)", "bottom"),
  ncol = 1
)
ggsave(file.path(ml_eval_dir, "Top_Ranked_Partial_Dependence_Plots.png"), p_pdp_grid, width = 8.5, height = 10.8, dpi = 300, bg = "white")

# ------------------------------------------------------------------------------
# 8. Five-Scope Model-Specific Feature Ablation Engine (Table 6 & Figure 5)
# ------------------------------------------------------------------------------
cat("[MODULE 6/8] Running 5-scope model-specific ablation study (Table 6 & Figure 5)...\n")

run_ablation_engine <- function(df, target_col) {
  valid_df <- df %>% filter(!is.na(.data[[target_col]])) %>% filter(Plot %in% all_plots)
  plots    <- unique(valid_df$Plot)
  
  configs <- list(
    list(Type = "RF",  Name = "Random Forest",              Feats = unlist(strsplit(c_rf$Features_Formula, " + ", fixed = TRUE))),
    list(Type = "SVM", Name = "Support Vector Machine",     Feats = unlist(strsplit(c_svm$Features_Formula, " + ", fixed = TRUE))),
    list(Type = "LME", Name = "Linear Mixed-Effects (Raw)", Feats = unlist(strsplit(c_lme$Features_Formula, " + ", fixed = TRUE))),
    list(Type = "OLS", Name = "OLS Linear Regression",      Feats = unlist(strsplit(c_ols$Features_Formula, " + ", fixed = TRUE)))
  )
  
  res <- list()
  for (cfg in configs) {
    m_t <- cfg$Type; m_n <- cfg$Name; m_f <- cfg$Feats
    scopes <- list(
      list(Name = "Full Triplet (Drone + Geography)", Feats = m_f),
      list(Name = "Drone-Only (No Geography)",        Feats = m_f[1:2]),
      list(Name = "Spectral-Only (Optical Only)",     Feats = m_f[1]),
      list(Name = "LiDAR-Only",                       Feats = m_f[2]),
      list(Name = "Geography-Only",                   Feats = m_f[3])
    )
    
    for (sc in scopes) {
      s_n <- sc$Name; s_f <- sc$Feats
      sub_d <- valid_df %>% filter(if_all(all_of(s_f), ~ !is.na(.)))
      oof_p <- rep(NA_real_, nrow(sub_d))
      oof_a <- sub_d[[target_col]]
      
      f_s    <- paste(target_col, "~", paste(s_f, collapse = " + "))
      f_lm_s <- paste(target_col, "~", paste(s_f, collapse = " + "), "+ (1|Plot)")
      
      for (p in plots) {
        tr_i <- which(sub_d$Plot != p); te_i <- which(sub_d$Plot == p)
        if (length(te_i) == 0 || length(tr_i) < (length(s_f) + 1)) next
        tr_sub <- droplevels(sub_d[tr_i, , drop = FALSE]); te_sub <- droplevels(sub_d[te_i, , drop = FALSE])
        
        if (m_t == "RF") {
          set.seed(seed_ablation)
          fit <- tryCatch(randomForest::randomForest(x = tr_sub[, s_f, drop = FALSE], y = tr_sub[[target_col]], ntree = rf_ntree, mtry = rf_mtry_ablation), error = function(e) NULL)
          if (!is.null(fit)) oof_p[te_i] <- as.numeric(predict(fit, newdata = te_sub[, s_f, drop = FALSE]))
        } else if (m_t == "SVM") {
          fit <- tryCatch(e1071::svm(as.formula(f_s), data = tr_sub, kernel = svm_kernel, cost = svm_cost, epsilon = svm_epsilon, scale = svm_scale), error = function(e) NULL)
          if (!is.null(fit)) oof_p[te_i] <- as.numeric(predict(fit, newdata = te_sub[, s_f, drop = FALSE]))
        } else if (m_t == "OLS") {
          fit <- tryCatch(lm(as.formula(f_s), data = tr_sub), error = function(e) NULL)
          if (!is.null(fit)) oof_p[te_i] <- as.numeric(predict(fit, newdata = te_sub[, s_f, drop = FALSE]))
        } else if (m_t == "LME") {
          fit <- tryCatch(lme4::lmer(as.formula(f_lm_s), data = tr_sub, REML = FALSE), error = function(e) NULL)
          if (!is.null(fit)) oof_p[te_i] <- as.numeric(predict(fit, newdata = te_sub[, s_f, drop = FALSE], re.form = NA))
        }
      }
      
      v <- which(!is.na(oof_p))
      a <- oof_a[v]; pr <- oof_p[v]
      res[[length(res) + 1]] <- data.frame(
        Model = m_n, Feature_Scope = s_n, Top_Ranked_Formula = paste(s_f, collapse = " + "),
        LOPO_RMSE = round(sqrt(mean((a - pr)^2)), 3), LOPO_MAE = round(mean(abs(a - pr)), 3),
        LOPO_R2 = round(1 - (sum((a - pr)^2) / sum((a - mean(a))^2)), 3),
        Spearman_r = round(cor(a, pr, method = "spearman"), 3), stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, res)
}
ablation_df <- run_ablation_engine(master_features, "Foliage_Retention_2026")
write.csv(ablation_df, output_ablation_csv, row.names = FALSE)

ablation_plot_df <- ablation_df
ablation_plot_df$Feature_Scope <- factor(
  ablation_plot_df$Feature_Scope,
  levels = c("Full Triplet (Drone + Geography)",
             "Drone-Only (No Geography)",
             "Spectral-Only (Optical Only)",
             "LiDAR-Only",
             "Geography-Only")
)

p_ablation <- ggplot(ablation_plot_df, aes(x = Model, y = LOPO_RMSE, fill = Feature_Scope)) +
  geom_col(position = position_dodge(width = 0.85), width = 0.16, alpha = 0.90) +
  geom_text(aes(label = sprintf("%.3f\n(R²=%.2f)", LOPO_RMSE, LOPO_R2)),
            position = position_dodge(width = 0.85), vjust = -0.35, size = 2.2, fontface = "bold") +
  scale_fill_manual(values = c(
    "Full Triplet (Drone + Geography)" = "#2b8cbe",
    "Drone-Only (No Geography)"        = "#2ca25f",
    "Spectral-Only (Optical Only)"     = "#fe9929",
    "LiDAR-Only"                       = "#756bb1",
    "Geography-Only"                   = "#de2d26"
  )) +
  coord_cartesian(ylim = c(0, 0.95)) + pub_theme +
  labs(title = NULL, subtitle = NULL,
       x = "Modeling Framework", y = "Out-of-Fold LOPO RMSE (years)", fill = "Feature Scope")
ggsave(file.path(ml_eval_dir, "Model_Ablation_Comparison_Plot.png"), p_ablation, width = 11.5, height = 5.6, dpi = 300, bg = "white")

# ------------------------------------------------------------------------------
# 9. Operational Triage Contingency Matrices (Tables 7 & 8) & 1:1 Plots (Figure 2)
# ------------------------------------------------------------------------------
cat("[MODULE 7/8] Generating operational triage matrices (Tables 7 & 8) & 1:1 plots (Figure 2)...\n")

get_oof_predictions <- function(df, model_type, feat_cols, triplet_id) {
  valid_sub <- df %>% filter(!is.na(Foliage_Retention_2026)) %>% filter(if_all(all_of(feat_cols), ~ !is.na(.)))
  plots     <- unique(valid_sub$Plot)
  oof_pred  <- rep(NA_real_, nrow(valid_sub))
  
  f_s   <- paste("Foliage_Retention_2026 ~", paste(feat_cols, collapse = " + "))
  f_lme <- paste("Foliage_Retention_2026 ~", paste(feat_cols, collapse = " + "), "+ (1|Plot)")
  
  for (p in plots) {
    tr_i <- which(valid_sub$Plot != p); te_i <- which(valid_sub$Plot == p)
    if (length(te_i) == 0 || length(tr_i) < (length(feat_cols) + 1)) next
    tr_d <- droplevels(valid_sub[tr_i, , drop = FALSE]); te_d <- droplevels(valid_sub[te_i, , drop = FALSE])
    
    if (model_type == "RF") {
      set.seed(seed_grid_base + triplet_id)
      m <- randomForest::randomForest(x = tr_d[, feat_cols, drop = FALSE], y = tr_d$Foliage_Retention_2026, ntree = rf_ntree, mtry = rf_mtry_triplet)
      oof_pred[te_i] <- as.numeric(predict(m, newdata = te_d[, feat_cols, drop = FALSE]))
    } else if (model_type == "SVM") {
      m <- e1071::svm(as.formula(f_s), data = tr_d, kernel = svm_kernel, cost = svm_cost, epsilon = svm_epsilon, scale = svm_scale)
      oof_pred[te_i] <- as.numeric(predict(m, newdata = te_d[, feat_cols, drop = FALSE]))
    } else if (model_type == "LME") {
      m <- lme4::lmer(as.formula(f_lme), data = tr_d, REML = FALSE)
      oof_pred[te_i] <- as.numeric(predict(m, newdata = te_d[, feat_cols, drop = FALSE], re.form = NA))
    } else if (model_type == "OLS") {
      m <- lm(as.formula(f_s), data = tr_d)
      oof_pred[te_i] <- as.numeric(predict(m, newdata = te_d[, feat_cols, drop = FALSE]))
    }
  }
  data.frame(Plot = valid_sub$Plot, Tree_ID = valid_sub$Tree_ID, Actual = valid_sub$Foliage_Retention_2026, Predicted = oof_pred, stringsAsFactors = FALSE)
}

df_clean <- master_features %>% filter(!is.na(Foliage_Retention_2026))

oof_rf   <- get_oof_predictions(df_clean, "RF",  rf_feats_c,  c_rf$Triplet_ID)
oof_svm  <- get_oof_predictions(df_clean, "SVM", svm_feats_c, c_svm$Triplet_ID)
oof_lme  <- get_oof_predictions(df_clean, "LME", unlist(strsplit(c_lme$Features_Formula,  " + ", fixed = TRUE)), c_lme$Triplet_ID)
oof_ols  <- get_oof_predictions(df_clean, "OLS", unlist(strsplit(c_ols$Features_Formula,  " + ", fixed = TRUE)), c_ols$Triplet_ID)
oof_oltr <- get_oof_predictions(df_clean, "OLS", unlist(strsplit(c_oltr$Features_Formula, " + ", fixed = TRUE)), c_oltr$Triplet_ID)

compute_operational_metrics <- function(oof_df, model_name, threshold = triage_threshold_yrs) {
  act_class  <- factor(ifelse(oof_df$Actual < threshold, "Severe (<2.0y)", "Tolerable (>=2.0y)"), levels = c("Severe (<2.0y)", "Tolerable (>=2.0y)"))
  pred_class <- factor(ifelse(oof_df$Predicted < threshold, "Severe (<2.0y)", "Tolerable (>=2.0y)"), levels = c("Severe (<2.0y)", "Tolerable (>=2.0y)"))
  
  cm <- table(Predicted = pred_class, Actual = act_class)
  
  tp <- cm["Severe (<2.0y)", "Severe (<2.0y)"]
  fp <- cm["Severe (<2.0y)", "Tolerable (>=2.0y)"]
  fn <- cm["Tolerable (>=2.0y)", "Severe (<2.0y)"]
  tn <- cm["Tolerable (>=2.0y)", "Tolerable (>=2.0y)"]
  
  n_total <- sum(cm)
  oa      <- (tp + tn) / n_total
  sens    <- ifelse((tp + fn) > 0, tp / (tp + fn), NA_real_)
  spec    <- ifelse((tn + fp) > 0, tn / (tn + fp), NA_real_)
  prec    <- ifelse((tp + fp) > 0, tp / (tp + fp), NA_real_)
  
  pe <- (((tp + fp) * (tp + fn)) + ((fn + tn) * (fp + tn))) / (n_total^2)
  kappa_val <- ifelse((1 - pe) != 0, (oa - pe) / (1 - pe), NA_real_)
  
  data.frame(
    Model                    = model_name,
    Threshold_Years          = threshold,
    Total_Trees              = n_total,
    True_Severe_TP           = tp,
    False_Severe_FP          = fp,
    False_Tolerable_FN       = fn,
    True_Tolerable_TN        = tn,
    Overall_Accuracy_Pct     = round(oa * 100, 2),
    Producers_Acc_Severe_Pct = round(sens * 100, 2),
    Users_Acc_Severe_Pct     = round(prec * 100, 2),
    Specificity_Pct          = round(spec * 100, 2),
    Cohens_Kappa             = round(kappa_val, 3),
    stringsAsFactors         = FALSE
  )
}

# Table 8: Operational Silvicultural Triage Classification Accuracy Summary
cm_summary <- rbind(
  compute_operational_metrics(oof_rf,  "Random Forest"),
  compute_operational_metrics(oof_svm, "Support Vector Machine"),
  compute_operational_metrics(oof_lme, "Linear Mixed-Effects (Raw)"),
  compute_operational_metrics(oof_ols, "OLS Linear (Raw)")
)
write.csv(cm_summary, output_cm_csv, row.names = FALSE)

# Table 7: Out-of-Fold 2 x 2 Operational Triage Contingency Matrix
cm_2x2_long <- do.call(rbind, lapply(seq_len(nrow(cm_summary)), function(i) {
  r <- cm_summary[i, ]
  data.frame(
    Model                  = c(r$Model, r$Model),
    Predicted_Class        = c("Predicted Severe (< 2.0 yrs)", "Predicted Tolerable (>= 2.0 yrs)"),
    Actual_Severe_lt2.0    = c(paste0(r$True_Severe_TP, " (TP)"), paste0(r$False_Tolerable_FN, " (FN)")),
    Actual_Tolerable_ge2.0 = c(paste0(r$False_Severe_FP, " (FP)"), paste0(r$True_Tolerable_TN, " (TN)")),
    Row_Total              = c(r$True_Severe_TP + r$False_Severe_FP, r$False_Tolerable_FN + r$True_Tolerable_TN),
    stringsAsFactors       = FALSE
  )
}))
write.csv(cm_2x2_long, output_cm_2x2_csv, row.names = FALSE)

build_annotated_1to1_plot <- function(oof_df, title_str, hex_col) {
  fit_lm    <- lm(Predicted ~ Actual, data = oof_df)
  slope_val <- as.numeric(coef(fit_lm)[2])
  var_ratio <- (var(oof_df$Predicted, na.rm = TRUE) / var(oof_df$Actual, na.rm = TRUE)) * 100
  rmse_val  <- sqrt(mean((oof_df$Actual - oof_df$Predicted)^2))
  r2_val    <- 1 - (sum((oof_df$Actual - oof_df$Predicted)^2) / sum((oof_df$Actual - mean(oof_df$Actual))^2))
  
  sub_str <- sprintf("LOPO RMSE: %.3f yrs | R²: %.3f | Fitted Slope (β₁): %.2f | Var Retained: %.1f%%",
                     rmse_val, r2_val, slope_val, var_ratio)
  
  ggplot(oof_df, aes(x = Actual, y = Predicted, color = Plot)) +
    geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey40", linewidth = 0.8) +
    geom_point(size = 3.2, alpha = 0.88) +
    geom_smooth(method = "lm", se = FALSE, color = hex_col, linewidth = 1.1) +
    scale_color_brewer(palette = "Set3") +
    coord_fixed(ratio = 1, xlim = fr_plot_lims, ylim = fr_plot_lims, expand = FALSE) +
    pub_theme +
    labs(
      title    = title_str,
      subtitle = sub_str,
      x        = "Ground Truth Foliage Retention (years)",
      y        = "Out-of-Fold Predicted (years)",
      caption  = NULL
    )
}

p1 <- build_annotated_1to1_plot(oof_rf,   "Top-Ranked Random Forest",              "#2b8cbe")
p2 <- build_annotated_1to1_plot(oof_svm,  "Top-Ranked Support Vector Machine",     "#e6550d")
p3 <- build_annotated_1to1_plot(oof_lme,  "Top-Ranked Linear Mixed-Effects (Raw)", "#7570b3")
p4 <- build_annotated_1to1_plot(oof_oltr, "Top-Ranked OLS Transformed",            "#2ca25f")

# Export standalone 1:1 validation plots with stand legends (Appendix Figures 3-6)
ggsave(file.path(ml_eval_dir, "LOPO_1to1_Random_Forest.png"), p1 + labs(title = NULL, subtitle = NULL), width = 7.8, height = 6.0, dpi = 300, bg = "white")
ggsave(file.path(ml_eval_dir, "LOPO_1to1_SVM.png"),           p2 + labs(title = NULL, subtitle = NULL), width = 7.8, height = 6.0, dpi = 300, bg = "white")
ggsave(file.path(ml_eval_dir, "LOPO_1to1_LME.png"),           p3 + labs(title = NULL, subtitle = NULL), width = 7.8, height = 6.0, dpi = 300, bg = "white")
ggsave(file.path(ml_eval_dir, "LOPO_1to1_OLS.png"),           p4 + labs(title = NULL, subtitle = NULL), width = 7.8, height = 6.0, dpi = 300, bg = "white")

# Export Figure 2: 4-Panel Out-of-Fold 1:1 Validation Grid (Journal Style: Panels a-d)
p_grid <- gridExtra::grid.arrange(
  format_journal_panel(p1, "(a)", "none"),
  format_journal_panel(p2, "(b)", "none"),
  format_journal_panel(p3, "(c)", "none"),
  format_journal_panel(p4, "(d)", "none"),
  ncol = 2
)

ggsave(file.path(ml_eval_dir, "RF_vs_OLS_vs_SVM_LOPO_Clean.png"), p_grid, width = 11.5, height = 10.5, dpi = 300, bg = "white")

cat("\n==============================================================================\n")
cat(" [PIPELINE v22.0 COMPLETE] All Tables (1-8) and Figures (1-5) exported.\n")
cat("==============================================================================\n")