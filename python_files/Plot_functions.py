# Author: Youba Abed
import pandas as pd
import os, sys
import numpy as np
import itertools
import matplotlib.pyplot as plt
import sys

##################################################################################################################################################################
def plot_correlation_matrix(corr_matrix, title="Correlation Matrix", ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    num_vars = len(corr_matrix.columns)
    corr_values = corr_matrix.values
    abs_corr = np.abs(corr_values)  # Absolute values for bubble size scaling

    # Scatter plot for each correlation value
    for i in range(num_vars):
        for j in range(num_vars):
            ax.scatter(j, i, s=abs_corr[i, j] * 500,  # Bubble size
                       c=corr_values[i, j], cmap="RdYlGn", edgecolors="black", alpha=0.8,
                       vmin=-1, vmax=1)  # Fix color scale from -1 to 1

    # Formatting
    ax.set_xticks(range(num_vars))
    ax.set_yticks(range(num_vars))
    ax.set_xticklabels(corr_matrix.columns, rotation=90)
    ax.set_yticklabels(corr_matrix.index)

    # Add color bar
    norm = plt.Normalize(vmin=-1, vmax=1)
    sm = plt.cm.ScalarMappable(cmap="RdYlGn", norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.set_label("Correlation Coefficient", fontsize=12)

    ax.set_title(title, fontsize=14)

##################################################################################################################################################################
# Function to compute the overlap matrix
def compute_overlap_matrix(files_dict):
    overlap_matrix = pd.DataFrame(index=files_dict.keys(), columns=files_dict.keys(), dtype=int)

    # Compare each pair of datasets
    for file1 in files_dict:
        df1 = pd.read_csv(files_dict[file1])
        for file2 in files_dict:
            df2 = pd.read_csv(files_dict[file2])
            # Get the common samples between df1 and df2
            common_samples = pd.merge(df1, df2, how='inner')  # Assuming common columns for merging
            overlap_matrix.loc[file1, file2] = common_samples.shape[0]
            
    return overlap_matrix


##################################################################################################################################################################
def plot_parity(df, params, nte=False, target_col="N_simul", title=None, 
                figsize=(8, 6), save_path=None, color_by=None):
    """
    Create parity plot for a single dataset with optional coloring by categorical column
    
    Parameters:
    -----------
    df : pandas DataFrame
        The dataset to plot
    params : your parameter object
        Parameters for the output_data function  
    nte : bool
        Flag for output_data function
    target_col : str
        Target column name
    title : str or None
        Plot title
    figsize : tuple
        Figure size
    save_path : str or None
        Path to save the plot
    color_by : str or None
        Column name to color points by (treated as categories)
    
    Returns:
    --------
    fig, ax : matplotlib objects
    metrics : dict
        Dictionary of calculated metrics
    """
    
    # Get predictions
    y_true = df[target_col]
    y_pred = output_data(df, params, nte=nte)[target_col]
    
    # Calculate metrics
    RMSE_error = mean_squared_error(y_true, y_pred, squared=False)
    MAE_error = mean_absolute_error(y_true, y_pred)
    Rel_MAE = np.mean(np.abs(y_true - y_pred) / y_true)
    ME_error = np.mean(y_true - y_pred)
    
    metrics = {
        'RMSE': RMSE_error,
        'MAE': MAE_error,
        'Rel_MAE': Rel_MAE,
        'ME': ME_error,
        'n_points': len(y_true)
    }
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Handle coloring
    if color_by is not None and color_by in df.columns:
        # Get unique values and assign colors
        unique_values = df[color_by].unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_values)))
        
        # Plot each category separately for legend
        for i, value in enumerate(unique_values):
            mask = df[color_by] == value
            ax.scatter(y_true[mask], y_pred[mask], 
                      color=colors[i], label=f'{color_by}: {value}',
                      alpha=0.7, s=60, edgecolors='black', linewidth=0.5)
        
        # Add legend
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
    else:
        # Single color
        ax.scatter(y_true, y_pred, alpha=0.7, color='blue', s=60, 
                  edgecolors='black', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, linewidth=1)
    
    # Formatting
    ax.set_xlabel(f'True {target_col}', fontsize=12)
    ax.set_ylabel(f'Predicted {target_col}', fontsize=12)
    
    if title:
        ax.set_title(title, fontsize=14)
    
    # Add metrics text
    metrics_text = f'RMSE: {RMSE_error:.3f}\nMAE: {MAE_error:.3f}\nRel_MAE: {Rel_MAE:.3f}\nME: {ME_error:.3f}'
    ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, ax, metrics



# Create temperature intervals in steps of 5 degrees
def create_temp_intervals(temp_series, interval=5):
    """
    Crée des intervalles de température espacés de 'interval' degrés
    """
    min_temp = temp_series.min()
    max_temp = temp_series.max()
    
    # Round min_temp down and max_temp up to multiples of 5
    min_bound = (min_temp // interval) * interval
    max_bound = ((max_temp // interval) + 1) * interval
    
    # Create the bins
    bins = np.arange(min_bound, max_bound + interval, interval)
    
    # Create the labels for the intervals
    labels = [f"{int(bins[i])}-{int(bins[i+1])}" for i in range(len(bins)-1)]
    
    # Assign each temperature to its interval
    temp_intervals = pd.cut(temp_series, bins=bins, labels=labels, include_lowest=True)
    
    return temp_intervals
##################################################################################################################################################################

def generate_density_parity_plot_bayes_unified(target_data_path, base_folder_path, base_indices, params_nte, 
                                             train_size=20, model_name="Model", real_data=True, target_base_mapping=None, 
                                             fold_indices=None, train=False, val=False, zoom=None, save_path=None, dpi=300, bbox_inches='tight', 
                                             format='png', show_model_name=True, show_base_info=True, 
                                             show_data_type=True, show_fold_info=True, show_mae=True, **save_kwargs):
    """
    Generate density-based parity plots for HBTL/MCMC models (real or simulated data).
    Can also generate individual fold parity plots if fold_indices is specified.
    
    Parameters:
    - target_data_path: str, path to the real dataset CSV file OR base path for simulated datasets
    - base_folder_path: str, path to the main folder containing base_X subfolders
    - base_indices: list, indices of bases to include (e.g., [0, 9, 10])
    - params_nte: DataFrame, parameter initialization data for output_data function
    - train_size: int, training size used (default=20)
    - model_name: str, name for plot title
    - real_data: bool, True for real data, False for simulated data
    - target_base_mapping: dict, mapping of base_idx to target file number for simulated data
    - fold_indices: list or int, specific fold indices to plot. 
                   If None, creates density plots. If int, uses same fold for all bases.
                   If list, must match length of base_indices.
    - train: bool, whether to plot training points (only for individual fold plots) (default=False)
    - val: bool, whether to plot validation points (only for individual fold plots) (default=False)
    - zoom: int or None, if specified, creates a second zoomed plot to [0, zoom] range (only works with single base) (default=None)
    - save_path: str, path to save the plot. If None, plot is only displayed.
    - dpi: int, resolution for raster formats (default=300)
    - bbox_inches: str or Bbox, bounding box in inches (default='tight')
    - format: str, file format ('png', 'pdf', 'svg', 'eps', 'jpg', etc.) - auto-detected from save_path if not specified
    - show_model_name: bool, whether to show model name in title (default=True)
    - show_base_info: bool, whether to show base index in title (default=True)
    - show_data_type: bool, whether to show (Real)/(Simulated) in title (default=True)
    - show_fold_info: bool, whether to show fold information in title (default=True)
    - show_mae: bool, whether to show MAE values in title (default=True)
    - **save_kwargs: additional arguments passed to plt.savefig()
    
    Returns:
    - Dictionary containing all predictions and actual values for each base
    """
    
    from sklearn.model_selection import KFold
    
    # Check zoom compatibility
    if zoom is not None and len(base_indices) > 1:
        raise ValueError("zoom parameter only works with a single base (len(base_indices) must be 1)")
    
    # Handle fold_indices input
    if fold_indices is not None:
        if isinstance(fold_indices, int):
            # Single fold for all bases
            fold_indices = [fold_indices] * len(base_indices)
        elif isinstance(fold_indices, list) and len(fold_indices) != len(base_indices):
            raise ValueError("fold_indices list must have the same length as base_indices")
    
    # Store all predictions 
    all_predictions = {}
    
    for i, base_idx in enumerate(base_indices):
        print(f"Processing base_{base_idx}...")
        
        # Load target data based on real_data flag
        if real_data:
            target_data = pd.read_csv(target_data_path)
        else:
            # For simulated data, construct path using target_base_mapping
            if target_base_mapping is None:
                target_file_num = base_idx
            else:
                target_file_num = target_base_mapping[base_idx]
            
            target_file_path = target_data_path + str(target_file_num) + ".csv"
            target_data = pd.read_csv(target_file_path)
            print(f"  Using target file: target_base{target_file_num}.csv")
            
            # Add noise to N_simul column ONLY for simulated data
            target_data["N_simul"] = add_subtract_random(target_data["N_simul"], 0.15, seed=0)
        
        if fold_indices is None:
            # DENSITY PLOT MODE: Collect predictions from all folds
            y_true_list = []
            y_pred_list = []
            
            # Calculate number of folds based on train_size and fold_size
            fold_size = size_fold(train_size)
            k_folds = int(train_size / fold_size)
            
            for fold_idx in range(k_folds):
                try:
                    # Path to MCMC CSV file for this fold
                    csv_path = os.path.join(base_folder_path, f"base_{base_idx}", f"train={train_size}", 
                                          f"fold={fold_idx}", "params", "param_estim_MCMC_target_20000it.csv")
                    
                    # Check if file exists
                    if not os.path.exists(csv_path):
                        print(f"    File not found: {csv_path}")
                        continue
                    
                    # Get predictions for this fold
                    y_true_fold, y_pred_fold = get_fold_predictions_bayes_unified(
                        target_data=target_data,
                        csv_path=csv_path,
                        train_size=train_size,
                        params_nte=params_nte,
                        random_seed=base_idx if real_data else None,
                        real_data=real_data
                    )
                    
                    y_true_list.extend(y_true_fold)
                    y_pred_list.extend(y_pred_fold)
                    print(f"    Successfully processed fold {fold_idx}: {len(y_true_fold)} predictions")
                    
                except Exception as e:
                    print(f"  Warning: Could not process fold {fold_idx}: {e}")
                    continue
            
            # Store results for this base
            all_predictions[f'base_{base_idx}'] = {
                'y_true': np.array(y_true_list),
                'y_pred': np.array(y_pred_list),
                'fold_idx': None  # Indicates density plot
            }
            
            print(f"  Collected {len(y_true_list)} prediction pairs")
            
        else:
            # INDIVIDUAL FOLD PLOT MODE: Get predictions for specific fold
            fold_idx = fold_indices[i]
            try:
                # Path to MCMC CSV file for this specific fold
                csv_path = os.path.join(base_folder_path, f"base_{base_idx}", f"train={train_size}", 
                                      f"fold={fold_idx}", "params", "param_estim_MCMC_target_20000it.csv")
                
                # Check if file exists
                if not os.path.exists(csv_path):
                    print(f"    File not found: {csv_path}")
                    continue
                
                # Get predictions for this specific fold (test data)
                y_true_fold, y_pred_fold = get_fold_predictions_bayes_unified(
                    target_data=target_data,
                    csv_path=csv_path,
                    train_size=train_size,
                    params_nte=params_nte,
                    random_seed=base_idx if real_data else None,
                    real_data=real_data
                )
                
                # Store results for test data
                results_dict = {
                    'y_true': y_true_fold,
                    'y_pred': y_pred_fold,
                    'fold_idx': fold_idx
                }
                
                # Get train and val predictions if requested
                if train or val:
                    train_val_data = get_train_val_predictions_bayes_unified(
                        target_data=target_data,
                        csv_path=csv_path,
                        train_size=train_size,
                        params_nte=params_nte,
                        random_seed=base_idx if real_data else None,
                        real_data=real_data,
                        fold_idx=fold_idx
                    )
                    
                    if train:
                        results_dict['y_true_train'] = train_val_data['y_true_train']
                        results_dict['y_pred_train'] = train_val_data['y_pred_train']
                    
                    if val:
                        results_dict['y_true_val'] = train_val_data['y_true_val']
                        results_dict['y_pred_val'] = train_val_data['y_pred_val']
                
                all_predictions[f'base_{base_idx}'] = results_dict
                
                print(f"  Processed fold {fold_idx} with {len(y_true_fold)} test prediction pairs")
                
            except Exception as e:
                print(f"  Error: Could not process base {base_idx}, fold {fold_idx}: {e}")
                continue
    
    # Create plots - determine number of subplots
    n_bases = len(base_indices)
    if zoom is not None:
        # Create 2 plots: normal + zoomed
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    else:
        # Create n_bases plots as usual
        fig, axes = plt.subplots(1, n_bases, figsize=(6*n_bases, 6))
        if n_bases == 1:
            axes = [axes]
    
    sns.set_style("whitegrid")
    
    # Function to create a single parity plot
    def create_parity_plot(ax, base_idx, y_true, y_pred, y_true_train=None, y_pred_train=None, 
                          y_true_val=None, y_pred_val=None, fold_idx=None, axis_limit=500, 
                          is_density=False, is_zoomed=False):
        """Helper function to create a parity plot on given axis"""
        
        if is_density:
            # DENSITY PLOT
            vmin = 1
            vmax = 400
            extent = [0, axis_limit, 0, axis_limit]
            
            hb = ax.hexbin(y_true, y_pred, gridsize=30, cmap='viridis', alpha=0.9, 
                          extent=extent, mincnt=1, vmin=vmin, vmax=vmax)
            plt.colorbar(hb, ax=ax, label='Point Density')
            
        else:
            # INDIVIDUAL FOLD PARITY PLOT
            # Plot test points FIRST
            ax.scatter(y_true, y_pred, alpha=0.5, s=30, label='Test', zorder=1)
            
            # Plot training points if provided
            if y_true_train is not None and len(y_true_train) > 0:
                ax.scatter(y_true_train, y_pred_train, alpha=0.9, color='red', 
                          marker='^', s=25, label='Train', zorder=3, edgecolors='darkred', linewidth=0.5)
            
            # Plot validation points if provided
            if y_true_val is not None and len(y_true_val) > 0:
                ax.scatter(y_true_val, y_pred_val, alpha=0.9, color='black', 
                          marker='^', s=25, label='Validation', zorder=4, edgecolors='gray', linewidth=0.5)
        
        # Add diagonal lines
        ax.plot([0, axis_limit], [0, axis_limit], lw=2, color="gray", label='Perfect prediction')
        ax.plot([0, axis_limit], [0, axis_limit*0.85], lw=1, linestyle='--', color="orange", label=r'$\pm$15%')
        ax.plot([0, axis_limit], [0, axis_limit*1.15], lw=1, linestyle='--', color="orange")
        ax.plot([0, axis_limit], [0, axis_limit*0.7], lw=1, linestyle='--', color="red", label=r'$\pm$30%')
        ax.plot([0, axis_limit], [0, axis_limit*1.3], lw=1, linestyle='--', color="red")
        
        # Set limits and aspect
        ax.set_xlim(0, axis_limit)
        ax.set_ylim(0, axis_limit)
        ax.set_facecolor('white')
        ax.set_aspect('equal', adjustable='box')
        
        # Calculate MAE
        mae_parts = []
        if show_mae:
            if is_density:
                if len(y_true) > 0:
                    overall_mae = mean_absolute_error(y_true, y_pred)
                    mae_parts.append(f"MAE = {overall_mae:.2f}")
            else:
                if y_true_train is not None and len(y_true_train) > 0:
                    mae_train = mean_absolute_error(y_true_train, y_pred_train)
                    mae_parts.append(f"MAE_train = {mae_train:.2f}")
                
                if y_true_val is not None and len(y_true_val) > 0:
                    mae_val = mean_absolute_error(y_true_val, y_pred_val)
                    mae_parts.append(f"MAE_val = {mae_val:.2f}")
                
                if len(y_true) > 0:
                    mae_test = mean_absolute_error(y_true, y_pred)
                    if (y_true_train is not None and len(y_true_train) > 0) or (y_true_val is not None and len(y_true_val) > 0):
                        mae_parts.append(f"MAE_test = {mae_test:.2f}")
                    else:
                        mae_parts.append(f"MAE = {mae_test:.2f}")
        
        # Build title
        title_parts = []
        
        if show_model_name and show_base_info:
            title_parts.append(f'{model_name} - Base {base_idx}')
        elif show_model_name:
            title_parts.append(f'{model_name}')
        elif show_base_info:
            title_parts.append(f'Base {base_idx}')
        
        if show_data_type:
            data_type = "Real" if real_data else "Simulated"
            title_parts.append(f'({data_type})')
        
        if fold_idx is None:
            if show_fold_info:
                title_parts.append("Density Parity Plot")
        else:
            if show_fold_info:
                title_parts.append(f"Fold {fold_idx} Parity Plot")
        
        if is_zoomed:
            title_parts.append(f"Zoom: [0, {axis_limit}]")
        
        if show_mae and len(mae_parts) > 0:
            title_parts.extend(mae_parts)
        
        if len(title_parts) > 0:
            title = '\n'.join(title_parts)
        elif len(mae_parts) > 0:
            title = '\n'.join(mae_parts)
        else:
            title = ""
        
        if title:
            ax.set_title(title)
        
        ax.set_xlabel('True value ($y$)')
        ax.set_ylabel('Predicted value ($\hat{y}$)')
        ax.legend()
    
    # Generate plots
    if zoom is not None:
        # Two plots: normal + zoomed
        base_idx = base_indices[0]
        base_key = f'base_{base_idx}'
        
        if base_key in all_predictions:
            y_true = all_predictions[base_key]['y_true']
            y_pred = all_predictions[base_key]['y_pred']
            fold_idx = all_predictions[base_key]['fold_idx']
            
            # Prepare train/val data if available
            y_true_train = all_predictions[base_key].get('y_true_train', None)
            y_pred_train = all_predictions[base_key].get('y_pred_train', None)
            y_true_val = all_predictions[base_key].get('y_true_val', None)
            y_pred_val = all_predictions[base_key].get('y_pred_val', None)
            
            is_density = (fold_indices is None)
            
            # Plot 1: Normal (full scale)
            create_parity_plot(axes[0], base_idx, y_true, y_pred, 
                             y_true_train, y_pred_train, y_true_val, y_pred_val,
                             fold_idx, axis_limit=500, is_density=is_density, is_zoomed=False)
            
            # Plot 2: Zoomed
            # Filter data for zoom
            mask = (y_true <= zoom) & (y_pred <= zoom)
            y_true_zoom = y_true[mask]
            y_pred_zoom = y_pred[mask]
            
            if y_true_train is not None and len(y_true_train) > 0:
                mask_train = (y_true_train <= zoom) & (y_pred_train <= zoom)
                y_true_train_zoom = y_true_train[mask_train]
                y_pred_train_zoom = y_pred_train[mask_train]
            else:
                y_true_train_zoom = None
                y_pred_train_zoom = None
            
            if y_true_val is not None and len(y_true_val) > 0:
                mask_val = (y_true_val <= zoom) & (y_pred_val <= zoom)
                y_true_val_zoom = y_true_val[mask_val]
                y_pred_val_zoom = y_pred_val[mask_val]
            else:
                y_true_val_zoom = None
                y_pred_val_zoom = None
            
            create_parity_plot(axes[1], base_idx, y_true_zoom, y_pred_zoom,
                             y_true_train_zoom, y_pred_train_zoom, y_true_val_zoom, y_pred_val_zoom,
                             fold_idx, axis_limit=zoom, is_density=is_density, is_zoomed=True)
    
    else:
        # Normal mode: n_bases plots
        for i, base_idx in enumerate(base_indices):
            base_key = f'base_{base_idx}'
            if base_key not in all_predictions:
                continue
            
            y_true = all_predictions[base_key]['y_true']
            y_pred = all_predictions[base_key]['y_pred']
            fold_idx = all_predictions[base_key]['fold_idx']
            
            if len(y_true) == 0 or len(y_pred) == 0:
                print(f"Warning: No data found for base {base_idx}")
                continue
            
            # Prepare train/val data if available
            y_true_train = all_predictions[base_key].get('y_true_train', None)
            y_pred_train = all_predictions[base_key].get('y_pred_train', None)
            y_true_val = all_predictions[base_key].get('y_true_val', None)
            y_pred_val = all_predictions[base_key].get('y_pred_val', None)
            
            is_density = (fold_indices is None)
            
            create_parity_plot(axes[i], base_idx, y_true, y_pred,
                             y_true_train, y_pred_train, y_true_val, y_pred_val,
                             fold_idx, axis_limit=500, is_density=is_density, is_zoomed=False)
    
    plt.tight_layout()
    
    # Save plot if save_path is provided
    if save_path is not None:
        # Auto-detect format from file extension if not explicitly provided
        if format == 'png' and save_path.lower().endswith(('.pdf', '.svg', '.eps', '.jpg', '.jpeg')):
            detected_format = save_path.split('.')[-1].lower()
            if detected_format == 'jpg':
                detected_format = 'jpeg'
            format = detected_format
        
        # Prepare save arguments
        save_args = {
            'dpi': dpi,
            'bbox_inches': bbox_inches,
            'format': format,
            **save_kwargs
        }
        
        plt.savefig(save_path, **save_args)
        print(f"Plot saved to: {save_path} (format: {format}, dpi: {dpi})")
    
    plt.show()
    
    return all_predictions


def get_fold_predictions_bayes_unified(target_data, csv_path, train_size, params_nte, random_seed, real_data=True):
    """
    Get predictions for a specific fold using MCMC parameters (handles both real and simulated data).
    Returns the actual y_true and y_pred arrays for TEST data.
    """
    # Load and process MCMC parameters (same as in evaluate_model_bayes)
    params_mcmc = pd.read_csv(csv_path)
    params_mcmc = params_mcmc.drop(params_mcmc.columns[0], axis=1)  # Drop first column
    params_mcmc = params_mcmc.drop(params_mcmc.columns[0], axis=1)  # Drop second column
    params_mcmc = params_mcmc.iloc[19000:, :]  # Take last 1000 iterations
    params_mcmc = params_mcmc.drop(params_mcmc.columns[12], axis=1)  # Drop column 12
    params_init = list(params_mcmc.mean())  # Use mean as parameter estimates
    
    # Create parameter configuration
    params_sim = params_nte.copy()
    params_sim["param init"] = params_init
    
    # Data preparation based on real_data flag
    if real_data:
        # Train/test split using provided random_seed
        df_train_, df_test = train_test_split(
            target_data, test_size=len(target_data)-train_size, random_state=int(random_seed))
        df_test = df_test.reset_index(drop=True)
    else:
        # For simulated data, use kennard_stone_split_df
        df_train, df_test, _, _ = kennard_stone_split_df(
            target_data,     
            feature_columns=["Temperature", "VVH", "ppH2", "Resines_chg", "N_eq", "Soufre_chg", "TMP_chg", "Oxygene_chg"], 
            test_size=len(target_data)-train_size)
    
    # Get true values and predictions using output_data function
    y_test = df_test["N_simul"]
    y_test_pred = output_data(df_test, params_sim, nte=True)["N_simul"]
    
    return y_test.values, y_test_pred.values


def get_train_val_predictions_bayes_unified(target_data, csv_path, train_size, params_nte, random_seed, real_data, fold_idx):
    """
    Get predictions for training and validation data for a specific fold using MCMC parameters.
    Returns dictionary with train and val predictions.
    """
    from sklearn.model_selection import KFold
    
    # Load and process MCMC parameters
    params_mcmc = pd.read_csv(csv_path)
    params_mcmc = params_mcmc.drop(params_mcmc.columns[0], axis=1)  # Drop first column
    params_mcmc = params_mcmc.drop(params_mcmc.columns[0], axis=1)  # Drop second column
    params_mcmc = params_mcmc.iloc[19000:, :]  # Take last 1000 iterations
    params_mcmc = params_mcmc.drop(params_mcmc.columns[12], axis=1)  # Drop column 12
    params_init = list(params_mcmc.mean())  # Use mean as parameter estimates
    
    # Create parameter configuration
    params_sim = params_nte.copy()
    params_sim["param init"] = params_init
    
    # Data preparation based on real_data flag
    if real_data:
        # Train/test split using provided random_seed
        df_train, df_test = train_test_split(
            target_data, test_size=len(target_data)-train_size, random_state=int(random_seed))
        df_train = df_train.reset_index(drop=True)
    else:
        # For simulated data, use kennard_stone_split_df
        df_train, df_test, _, _ = kennard_stone_split_df(
            target_data,     
            feature_columns=["Temperature", "VVH", "ppH2", "Resines_chg", "N_eq", "Soufre_chg", "TMP_chg", "Oxygene_chg"], 
            test_size=len(target_data)-train_size)
        df_train = df_train.reset_index(drop=True)
    
    # Setup KFold cross-validation
    fold_size = size_fold(train_size)
    k_folds = int(len(df_train) / fold_size)
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=0)
    
    # Get train and val indices for the specified fold
    for fold_idx_iter, (train_idx, val_idx) in enumerate(kf.split(df_train)):
        if fold_idx_iter == fold_idx:
            # Get train and val dataframes
            df_train_fold = df_train.iloc[train_idx].reset_index(drop=True)
            df_val_fold = df_train.iloc[val_idx].reset_index(drop=True)
            
            # Get predictions for training data
            y_train = df_train_fold["N_simul"]
            y_train_pred = output_data(df_train_fold, params_sim, nte=True)["N_simul"]
            
            # Get predictions for validation data
            y_val = df_val_fold["N_simul"]
            y_val_pred = output_data(df_val_fold, params_sim, nte=True)["N_simul"]
            
            return {
                'y_true_train': y_train.values,
                'y_pred_train': y_train_pred.values,
                'y_true_val': y_val.values,
                'y_pred_val': y_val_pred.values
            }
    
    # If fold not found, return empty arrays
    return {
        'y_true_train': np.array([]),
        'y_pred_train': np.array([]),
        'y_true_val': np.array([]),
        'y_pred_val': np.array([])
    }