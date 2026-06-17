"""
SHAP Engine for Geo AI Explainable AI Dashboard.
Provides efficient model loading, data loading with on-demand caching,
and SHAP value calculations (with caching for rapid reload).
"""

import os
import glob
import json
import time
import pickle
import joblib
import pandas as pd
import numpy as np
import shap

# Constants
WORKSPACE_DIR = r"c:\Users\hpvic\OneDrive\Documents\Geo AI"
DATA_DIR = os.path.join(WORKSPACE_DIR, "data")
MODELS_DIR = os.path.join(WORKSPACE_DIR, "models")
WELLS_CACHE_DIR = os.path.join(DATA_DIR, "wells_cache")
SHAP_CACHE_DIR = os.path.join(DATA_DIR, "shap_cache")

# Ensure cache directories exist
os.makedirs(WELLS_CACHE_DIR, exist_ok=True)
os.makedirs(SHAP_CACHE_DIR, exist_ok=True)


def get_available_models():
    """
    Finds all trained models in the models/ directory.
    Returns a dictionary of model name to absolute path.
    """
    model_paths = {}
    model_dirs = glob.glob(os.path.join(MODELS_DIR, "*"))
    for m_dir in model_dirs:
        dir_name = os.path.basename(m_dir)
        pkl_files = glob.glob(os.path.join(m_dir, "*.pkl"))
        if pkl_files:
            model_paths[dir_name] = pkl_files[0]
    return model_paths


def load_trainer_model(model_path):
    """
    Loads the custom Trainer object containing ensemble estimators.
    """
    print(f"Loading model trainer from: {model_path}")
    return joblib.load(model_path)


def get_feature_names(model):
    """
    Extracts the feature names expected by the model.
    """
    est = model.estimators[0]
    if hasattr(est, "feature_name_"):
        return list(est.feature_name_)
    elif hasattr(est, "feature_names_"):
        return list(est.feature_names_)
    else:
        raise ValueError("Cannot extract feature names from the estimator.")


def get_unique_wells(csv_path=os.path.join(DATA_DIR, "train.csv")):
    """
    Gets the list of unique well IDs. Caches it to avoid reading the 7.4GB CSV repeatedly.
    """
    wells_list_file = os.path.join(DATA_DIR, "unique_wells.json")
    if os.path.exists(wells_list_file):
        with open(wells_list_file, "r") as f:
            return json.load(f)

    print("First run: Parsing unique well IDs from train.csv (this may take ~30 seconds)...")
    df_wells = pd.read_csv(csv_path, usecols=["well"])
    unique_wells = sorted(df_wells["well"].astype(str).unique().tolist())
    
    with open(wells_list_file, "w") as f:
        json.dump(unique_wells, f)
    
    print(f"Parsed {len(unique_wells)} unique wells and cached the list.")
    return unique_wells


def get_well_data(well_id, csv_path=os.path.join(DATA_DIR, "train.csv")):
    """
    Loads data for a specific well.
    Uses on-demand caching to split the large CSV into fast-loading files.
    """
    well_file = os.path.join(WELLS_CACHE_DIR, f"{well_id}.csv")
    if os.path.exists(well_file):
        return pd.read_csv(well_file)

    print(f"Cache miss: Extracting well {well_id} from main CSV (this may take ~20 seconds)...")
    chunks = []
    # Read CSV in chunks to keep memory usage low
    for chunk in pd.read_csv(csv_path, chunksize=200000, low_memory=False):
        well_chunk = chunk[chunk['well'].astype(str) == str(well_id)]
        if not well_chunk.empty:
            chunks.append(well_chunk)
            
    if chunks:
        df_well = pd.concat(chunks).reset_index(drop=True)
        df_well.to_csv(well_file, index=False)
        print(f"Cached data for well {well_id} ({len(df_well)} rows).")
        return df_well
    else:
        raise ValueError(f"Well {well_id} not found in dataset.")


def get_shap_cache_path(well_id, model_name):
    """
    Constructs the filepath for the cached SHAP values.
    """
    return os.path.join(SHAP_CACHE_DIR, f"shap_{well_id}_{model_name}.pkl")


def calculate_well_shap(model, model_name, well_id, df_well, feature_names, downsample_factor=1):
    """
    Calculates SHAP values for the given well.
    Caches the results locally to avoid redundant heavy calculations.
    Uses the first estimator in the ensemble for speed, or averages if needed.
    """
    cache_path = get_shap_cache_path(well_id, model_name)
    
    # Check cache (only valid if not downsampled)
    if downsample_factor == 1 and os.path.exists(cache_path):
        print(f"Loading SHAP values for well {well_id} and model {model_name} from cache...")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    print(f"Calculating SHAP values for well {well_id} using model {model_name}...")
    X = df_well[feature_names]
    
    # Apply downsampling if requested
    if downsample_factor > 1:
        X = X.iloc[::downsample_factor]
        print(f"Downsampled for SHAP calculation: {X.shape[0]} rows (factor {downsample_factor})")

    # Use first estimator for faster calculation
    est = model.estimators[0]
    
    start_time = time.time()
    explainer = shap.TreeExplainer(est)
    shap_explanation = explainer(X)
    print(f"SHAP calculation completed in {time.time() - start_time:.2f} seconds.")

    # Cache if not downsampled
    if downsample_factor == 1:
        with open(cache_path, "wb") as f:
            pickle.dump(shap_explanation, f)
        print(f"SHAP values cached at {cache_path}")

    return shap_explanation
