"""
Gradio Web Application for Geo AI Explainable AI Dashboard.
Provides a premium user interface to select models, load wells (cached or uploaded),
and explore model predictions and SHAP explanations.

Updated to use interactive Plotly subplots for well logs and dynamic model performance metrics in the sidebar.
"""

import os
import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap
import shap_engine

# Set matplotlib backend to non-interactive to avoid GUI thread issues
import matplotlib
matplotlib.use('Agg')

# Initialize available models and unique wells
AVAILABLE_MODELS = shap_engine.get_available_models()
if not AVAILABLE_MODELS:
    raise ValueError("No models found in the 'models/' directory. Please verify training output.")

UNIQUE_WELLS = shap_engine.get_unique_wells()

# Default initial model and well
DEFAULT_MODEL_NAME = list(AVAILABLE_MODELS.keys())[0]
DEFAULT_WELL_ID = UNIQUE_WELLS[0]


def load_model_and_features(model_name):
    """
    Helper to load model and get features.
    """
    model_path = AVAILABLE_MODELS[model_name]
    model = shap_engine.load_trainer_model(model_path)
    features = shap_engine.get_feature_names(model)
    return model, features


# Initial load
CURRENT_MODEL, FEATURE_NAMES = load_model_and_features(DEFAULT_MODEL_NAME)
CURRENT_WELL_DF = shap_engine.get_well_data(DEFAULT_WELL_ID).reset_index(drop=True)


def get_model_metrics_html(model):
    """
    Generates an HTML card representing the model cross-validation performance.
    """
    if not hasattr(model, "overall_score") or model.overall_score is None:
        return "<p style='color: gray;'>No metrics available for this model.</p>"
        
    metric_name = getattr(model, "metric_name", "Score")
    metric_display = metric_name.replace("_", " ").title()
    
    overall_val = model.overall_score
    fold_vals = model.fold_scores
    
    html = f"""
    <div style="background-color: #f7fafc; padding: 15px; border-radius: 8px; border-left: 4px solid #3182ce; margin-top: 15px; font-family: sans-serif;">
        <h4 style="margin: 0 0 10px 0; color: #2d3748; font-size: 0.95rem; font-weight: bold; letter-spacing: 0.3px;">📊 MODEL PERFORMANCE (CV)</h4>
        <div style="font-size: 0.85rem; color: #4a5568;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
                <span style="color: #718096;">Evaluation Metric:</span>
                <strong>{metric_display}</strong>
            </div>
            <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
                <span style="color: #718096;">Overall CV Score:</span>
                <strong style="color: #2c5282; font-size: 0.9rem;">{overall_val:.4f}</strong>
            </div>
            <div style="margin-top: 10px; font-size: 0.8rem; border-top: 1px solid #e2e8f0; padding-top: 10px;">
                <span style="font-weight: 600; color: #4a5568; display: block; margin-bottom: 6px;">Fold-by-Fold Breakdown:</span>
                <div style="display: flex; justify-content: space-between; gap: 5px; text-align: center;">
    """
    
    for idx, val in enumerate(fold_vals):
        html += f"""
                    <div style="flex: 1; background: white; padding: 4px 2px; border-radius: 4px; border: 1px solid #edf2f7;">
                        <span style="font-size: 0.7rem; color: #a0aec0; display: block;">Fold {idx+1}</span>
                        <strong style="font-size: 0.8rem; color: #2d3748;">{val:.3f}</strong>
                    </div>
        """
        
    html += """
                </div>
            </div>
        </div>
    </div>
    """
    return html


def handle_model_change(model_name, well_id, well_mode, file_upload, downsample_factor):
    """
    Updates the active model and recalculates SHAP values.
    """
    global CURRENT_MODEL, FEATURE_NAMES, CURRENT_WELL_DF
    
    # Load model
    CURRENT_MODEL, FEATURE_NAMES = load_model_and_features(model_name)
    
    # Load well data based on mode
    if well_mode == "Select Existing Well":
        CURRENT_WELL_DF = shap_engine.get_well_data(well_id)
        status = f"Successfully loaded model '{model_name}' and well '{well_id}'."
    else:
        if file_upload is None:
            return None, None, gr.Slider(), gr.Markdown("Please upload a CSV file or switch to 'Select Existing Well'."), None, None, ""
        
        CURRENT_WELL_DF, missing = process_uploaded_file(file_upload.name)
        status = f"Successfully loaded model '{model_name}' and uploaded well."
        if missing:
            status += f" Warning: {len(missing)} features were missing and filled with 0.0."

    # Always reset index to avoid NumPy/Pandas offset bounds errors
    CURRENT_WELL_DF = CURRENT_WELL_DF.reset_index(drop=True)

    # Compute predictions
    X = CURRENT_WELL_DF[FEATURE_NAMES]
    predictions = CURRENT_MODEL.predict(X)
    
    # Compute SHAP
    shap_exp = shap_engine.calculate_well_shap(
        CURRENT_MODEL, model_name, well_id if well_mode == "Select Existing Well" else "uploaded",
        CURRENT_WELL_DF, FEATURE_NAMES, downsample_factor=downsample_factor
    )
    
    # Prepare depth slider
    z_min = float(CURRENT_WELL_DF["z"].min())
    z_max = float(CURRENT_WELL_DF["z"].max())
    z_mean = float(CURRENT_WELL_DF["z"].mean())
    slider_update = gr.Slider(minimum=z_min, maximum=z_max, value=z_mean, step=0.1, label=f"Explore Depth ({z_min:.2f} - {z_max:.2f})")
    
    # Generate plots
    log_plot = generate_log_plots(CURRENT_WELL_DF, predictions, shap_exp, FEATURE_NAMES)
    global_importance_plot = generate_global_importance_plot(shap_exp, FEATURE_NAMES)
    local_plot = generate_local_waterfall(CURRENT_WELL_DF, shap_exp, z_mean)
    metrics_html = get_model_metrics_html(CURRENT_MODEL)
    
    return log_plot, global_importance_plot, slider_update, gr.Markdown(status), local_plot, shap_exp, metrics_html


def process_uploaded_file(file_path):
    """
    Aligns the uploaded DataFrame columns with the expected feature list.
    """
    df = pd.read_csv(file_path)
    # Standardize depth column
    if "z" not in df.columns:
        if "depth" in df.columns:
            df = df.rename(columns={"depth": "z"})
        elif "DEPTH" in df.columns:
            df = df.rename(columns={"DEPTH": "z"})
        else:
            df["z"] = np.arange(len(df))
            
    # Check for missing features
    missing_features = []
    for feat in FEATURE_NAMES:
        if feat not in df.columns:
            df[feat] = 0.0
            missing_features.append(feat)
            
    return df, missing_features


def handle_depth_change(selected_depth, shap_exp):
    """
    Generates a new SHAP Waterfall Plot for the closest available depth.
    """
    if shap_exp is None or CURRENT_WELL_DF is None:
        return None
    return generate_local_waterfall(CURRENT_WELL_DF, shap_exp, selected_depth)


# --- PLOTTING FUNCTIONS ---

def generate_log_plots(df_well, predictions, shap_exp, feature_names):
    """
    Generates interactive 3-track geological log curves using Plotly.
    Tracks have a shared Y-axis so zooming and panning scroll together.
    """
    # Sort data by depth (z) for correct plotting lines
    df_sorted = df_well.sort_values(by="z").copy()
    sort_indices = df_sorted.index
    
    # Align predictions with sorted depths
    preds_sorted = predictions[sort_indices]
    
    # Align SHAP indices
    shap_indices = np.arange(len(shap_exp.values))
    shap_df = df_well.iloc[shap_indices].copy()
    shap_df_sorted = shap_df.sort_values(by="z")
    shap_sort_indices = shap_df_sorted.index
    
    # Create subplots (1 row, 3 columns) with shared Y axis
    fig = make_subplots(
        rows=1, cols=3, 
        shared_yaxes=True,
        horizontal_spacing=0.04,
        subplot_titles=("1. Well Log Curve", "2. Prediction Profile", "3. SHAP Depth Track")
    )
    
    # Track 1: Gamma Ray Log (gr)
    if "gr" in df_sorted.columns:
        fig.add_trace(
            go.Scatter(
                x=df_sorted["gr"], 
                y=df_sorted["z"], 
                mode="lines", 
                name="Gamma Ray (GR)", 
                line=dict(color="#2c7a7b", width=1.5),
                fill="tozerox",
                fillcolor="rgba(44, 122, 123, 0.15)"
            ),
            row=1, col=1
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=[0], y=[df_sorted["z"].mean()],
                mode="text", text=["gr (Gamma Ray) column not found"],
                name="Warning"
            ),
            row=1, col=1
        )
        
    # Track 2: Predictions vs Target
    if "target" in df_sorted.columns:
        fig.add_trace(
            go.Scatter(
                x=df_sorted["target"], 
                y=df_sorted["z"], 
                mode="lines", 
                name="Actual Target", 
                line=dict(color="#1a365d", width=1.5)
            ),
            row=1, col=2
        )
    fig.add_trace(
        go.Scatter(
            x=preds_sorted, 
            y=df_sorted["z"], 
            mode="lines", 
            name="Model Prediction", 
            line=dict(color="#e53e3e", width=1.5, dash="dash")
        ),
        row=1, col=2
    )
    
    # Track 3: Top Feature SHAP Profiles
    # Filter features used in SHAP values calculation
    mean_abs_shap = np.abs(shap_exp.values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[-3:][::-1]
    
    colors = ["#dd6b20", "#805ad5", "#3182ce"]
    for i, idx in enumerate(top_indices):
        feat_name = feature_names[idx]
        feat_shap = shap_exp.values[:, idx]
        # Align with sorted indices
        feat_shap_sorted = [feat_shap[shap_df.index.get_loc(pos)] for pos in shap_sort_indices]
        
        fig.add_trace(
            go.Scatter(
                x=feat_shap_sorted, 
                y=shap_df_sorted["z"], 
                mode="lines", 
                name=f"SHAP: {feat_name}", 
                line=dict(color=colors[i % len(colors)], width=1.5)
            ),
            row=1, col=3
        )
        
    # Layout styling: Invert Y-axis for depth (deeper is down)
    fig.update_yaxes(autorange="reversed", title_text="Depth (z)", row=1, col=1)
    
    # Set titles for X-axes
    fig.update_xaxes(title_text="Gamma Ray (API)", row=1, col=1)
    fig.update_xaxes(title_text="Value", row=1, col=2)
    fig.update_xaxes(title_text="SHAP Value (Impact)", row=1, col=3)
    
    fig.update_layout(
        height=720,
        margin=dict(l=60, r=40, t=60, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="center",
            x=0.5
        ),
        hovermode="y unified",
        template="plotly_white"
    )
    
    return fig


def generate_global_importance_plot(shap_exp, feature_names):
    """
    Generates a SHAP Global Feature Importance horizontal bar chart.
    """
    mean_abs_shap = np.abs(shap_exp.values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[-10:]  # Get top 10 features
    
    y_labels = [feature_names[idx] for idx in top_indices]
    x_values = [mean_abs_shap[idx] for idx in top_indices]
    
    fig = go.Figure(go.Bar(
        x=x_values,
        y=y_labels,
        orientation="h",
        marker=dict(
            color="#3182ce",
            line=dict(color="#2b6cb0", width=1)
        )
    ))
    
    fig.update_layout(
        title="Global Feature Importance (Top 10 Features)",
        xaxis_title="Mean Absolute SHAP Value (Impact on Prediction)",
        yaxis_title="Feature Names",
        height=450,
        margin=dict(l=150, r=40, t=50, b=40),
        template="plotly_white"
    )
    return fig


def generate_local_waterfall(df_well, shap_exp, selected_depth):
    """
    Finds the closest depth row in the df_well dataframe,
    and returns the SHAP Waterfall Plot for that row.
    Uses Matplotlib as the best native renderer for SHAP waterfall visuals.
    """
    shap_indices = np.arange(len(shap_exp.values))
    df_shap_aligned = df_well.iloc[shap_indices].copy()
    
    closest_idx = (df_shap_aligned["z"] - selected_depth).abs().idxmin()
    pos = df_shap_aligned.index.get_loc(closest_idx)
    actual_depth = df_shap_aligned.loc[closest_idx, "z"]
    
    fig, ax = plt.subplots(figsize=(11, 4.5))
    shap.plots.waterfall(shap_exp[pos], max_display=10, show=False)
    plt.title(f"Local Explanation at Depth: {actual_depth:.2f} meters", fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    return fig


# --- GRADIO INTERFACE BUILD ---

with gr.Blocks(title="Geo AI Explainable AI Dashboard") as demo:
    
    # App State
    shap_values_state = gr.State()
    
    # Custom Header CSS/HTML
    gr.HTML("""
        <div style="background-color: #1a365d; padding: 25px; border-radius: 10px; margin-bottom: 20px; color: white; text-align: center;">
            <h1 style="margin: 0; font-size: 2.2rem; font-weight: 800; letter-spacing: 0.5px; font-family: 'Outfit', sans-serif;">
                GEOPHYSICAL & GEOLOGICAL AI EXPLAINER
            </h1>
            <p style="margin: 8px 0 0 0; font-size: 1.1rem; opacity: 0.9; font-weight: 300;">
                Interpreting Machine Learning Predictions for Critical Geological Decisions
            </p>
        </div>
    """)
    
    with gr.Row():
        # Left Panel (Controls)
        with gr.Column(scale=1):
            gr.Markdown("### 🛠️ CONFIGURATION")
            
            model_selector = gr.Dropdown(
                choices=list(AVAILABLE_MODELS.keys()),
                value=DEFAULT_MODEL_NAME,
                label="Select Trained Model",
                interactive=True
            )
            
            # Model metrics widget
            model_metrics_widget = gr.HTML(get_model_metrics_html(CURRENT_MODEL))
            
            well_mode_selector = gr.Radio(
                choices=["Select Existing Well", "Upload Well Log (CSV)"],
                value="Select Existing Well",
                label="Well Input Mode",
                interactive=True
            )
            
            # Sub-mode: dropdown for selecting well
            with gr.Group() as existing_well_group:
                well_selector = gr.Dropdown(
                    choices=UNIQUE_WELLS,
                    value=DEFAULT_WELL_ID,
                    label="Select Well ID",
                    interactive=True
                )
            
            # Sub-mode: file upload
            with gr.Group(visible=False) as upload_well_group:
                file_uploader = gr.File(
                    file_types=[".csv"],
                    label="Upload Well CSV File"
                )
                gr.Markdown(
                    "💡 *Note: The file must contain a 'z' column (depth) and columns for well log features.*"
                )
                
            downsample_slider = gr.Slider(
                minimum=1,
                maximum=20,
                value=5,
                step=1,
                label="SHAP Downsampling Factor",
                info="Higher values speed up SHAP computations on-the-fly."
            )
            
            load_btn = gr.Button("🔄 Run Analysis & Explain", variant="primary")
            
            status_box = gr.Markdown("Status: Ready.")

        # Right Panel (Visualizations)
        with gr.Column(scale=3):
            with gr.Tabs():
                with gr.TabItem("📊 Well Log Interpretation"):
                    log_curves_plot = gr.Plot(label="Well Log Curves and SHAP Profiles")
                    
                    gr.Markdown("### 🔍 Depth Explorer (Local Feature Contributions)")
                    depth_slider = gr.Slider(
                        minimum=float(CURRENT_WELL_DF["z"].min()),
                        maximum=float(CURRENT_WELL_DF["z"].max()),
                        value=float(CURRENT_WELL_DF["z"].mean()),
                        step=0.1,
                        label="Explore Depth"
                    )
                    
                    local_waterfall_plot = gr.Plot(label="Local SHAP Waterfall Explanation")
                    
                with gr.TabItem("📈 Global Model Behavior"):
                    global_importance_chart = gr.Plot(label="Global Feature Importance")
                    
    # Toggle sub-modes based on Radio button
    def toggle_well_input(mode):
        if mode == "Select Existing Well":
            return gr.Group(visible=True), gr.Group(visible=False)
        else:
            return gr.Group(visible=False), gr.Group(visible=True)
            
    well_mode_selector.change(
        toggle_well_input, 
        inputs=[well_mode_selector], 
        outputs=[existing_well_group, upload_well_group]
    )

    # Event handlers
    load_btn.click(
        handle_model_change,
        inputs=[model_selector, well_selector, well_mode_selector, file_uploader, downsample_slider],
        outputs=[log_curves_plot, global_importance_chart, depth_slider, status_box, local_waterfall_plot, shap_values_state, model_metrics_widget]
    )
    
    depth_slider.change(
        handle_depth_change,
        inputs=[depth_slider, shap_values_state],
        outputs=[local_waterfall_plot]
    )
    
    # Initialize the dashboard values upon loading/running
    demo.load(
        fn=lambda: handle_model_change(DEFAULT_MODEL_NAME, DEFAULT_WELL_ID, "Select Existing Well", None, 5),
        outputs=[log_curves_plot, global_importance_chart, depth_slider, status_box, local_waterfall_plot, shap_values_state, model_metrics_widget]
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
