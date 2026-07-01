"""Core data generation and preparation functions for channel model comparison.

This module provides functions for loading, preparing, and analyzing channel data
from both stochastic and ray tracing models. It includes utilities for data
configuration, matrix loading, outlier detection, and data preparation.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import deepmimo as dm  # type: ignore
import numpy as np
from tqdm import tqdm
from StochasticRTcomparison.src.original.sionna_ch_gen import SionnaChannelGenerator, TopologyConfig
import tensorflow as tf

# Constants
SUBCARRIERS_PER_PRB = 12  # Hz

# Models that are stochastic are ray tracing scenarios
STOCHASTIC_MODELS = ['CDL-A', 'CDL-B', 'CDL-C', 'CDL-D', 'CDL-E', 
                     'TDL-A', 'TDL-B', 'TDL-C', 'Rayleigh', 'UMa', 'UMi']
RT_MODELS = ['asu_campus_3p5', 'city_0_newyork_3p5', 'city_1_losangeles_3p5',
            'city_2_chicago_3p5', 'city_3_houston_3p5', 'city_4_phoenix_3p5',
            'city_5_philadelphia_3p5', 'city_6_miami_3p5', 'city_7_sandiego_3p5',
            'city_8_dallas_3p5', 'city_9_sanfrancisco_3p5', 'city_10_austin_3p5',
            'city_11_santaclara_3p5', 'city_12_fortworth_3p5', 'city_13_columbus_3p5',
            'city_14_charlotte_3p5', 'city_15_indianapolis_3p5', 'city_16_sanfrancisco_3p5',
            'city_17_seattle_3p5', 'city_18_denver_3p5', 'city_19_oklahoma_3p5',]

@dataclass
class RTConfig:
    """Configuration for a single ray tracing scenario"""
    uniform_steps: List[int] = None  # Steps for uniform sampling
    active_only: bool = True  # Whether to use only active users

@dataclass
class DataConfig:
    """Configuration for data generation"""
    n_prbs: int = 50
    n_tx: int = 10
    n_rx: int = 1
    n_samples: int = 10_000
    batch_size: int = 10
    data_folder: str = 'stochastic_data'
    relevant_mats: List[str] = None
    x_points: int = int(1e8)  # Number of points to sample from each matrix
    plot_points: int = 1000  # Number of points to plot
    seed: int = 40
    normalize: bool = True  # Whether to normalize the channels
    snr: int = 50
    freq_selection: np.ndarray = None  # Will be computed in __post_init__
    rt_uniform_steps: List[int] = None  # Steps for uniform sampling in ray tracing
    n_time_steps: int = 10 # number of time steps (for channel prediction)
    samp_freq: float = 1e3 # Hz
    rt_sample_trimming: bool = True

    def __post_init__(self):
        """Initialize derived parameters after instance creation."""
        if self.relevant_mats is None:
            self.relevant_mats = ['aoa_az', 'aoa_el', 'aod_az', 'aod_el', 
                                  'power', 'phase', 'delay', 'rx_pos', 'tx_pos', 'inter']
        
        # Compute frequency selection (one subcarrier per PRB)
        if self.freq_selection is None:
            self.freq_selection = np.arange(0, self.n_prbs * SUBCARRIERS_PER_PRB, SUBCARRIERS_PER_PRB)
            
        # Default uniform steps based on dataset size
        if self.rt_uniform_steps is None:
            self.rt_uniform_steps = [3, 3]  # Default for large datasets

def process_batch_param(dm_dataset, batch_idxs: np.ndarray, los_status: int, 
                       config: DataConfig, stochastic_model: str) -> np.ndarray:
    """Process a single batch of users with specified LoS status for parametrized models.
    
    Args:
        dm_dataset: DeepMIMO dataset containing user positions and orientations
        batch_idxs: Indices of users to process in this batch
        los_status: 1 for LoS, 0 for NLoS
        config: Configuration object
        stochastic_model: Name of the stochastic model to use
        
    Returns:
        Channel data for the batch
    """
    # Base station position and orientation
    bs_pos = dm_dataset.tx_pos.reshape((1, 1, 3))
    bs_ori = dm_dataset.tx_ori.reshape((1, 1, 3)) * np.pi / 180  # to radians
    
    # Process users
    rx_pos = dm_dataset.rx_pos[batch_idxs].reshape((1, -1, 3))
    rx_ori = np.zeros((1, len(batch_idxs), 3))
    
    topology = TopologyConfig(
        ut_loc=tf.cast(rx_pos, tf.float32),
        bs_loc=tf.cast(bs_pos, tf.float32),
        ut_orientations=tf.cast(rx_ori, tf.float32),
        bs_orientations=tf.cast(bs_ori, tf.float32),
        ut_velocities=tf.cast(rx_ori, tf.float32),
        in_state=tf.cast(np.zeros((1, len(batch_idxs)), dtype=bool), tf.bool),
        los=bool(los_status))
    
    # Create channel generator
    ch_gen_params = dict(num_prbs=config.n_prbs, channel_name=stochastic_model, 
                        batch_size=1, n_rx=config.n_rx, n_tx=config.n_tx,
                        normalize=False, seed=config.seed, n_ue=len(batch_idxs))
    
    ch_gen = SionnaChannelGenerator(**ch_gen_params, topology=topology)
    
    # Sample data
    ch_data = sample_ch(ch_gen, config.n_prbs, 1, len(batch_idxs), 
                        config.snr, config.n_rx, config.n_tx)
    
    return ch_data

def generate_parametrized_data(rt_model: str, stochastic_model: str, config: DataConfig) -> np.ndarray:
    """Generate parametrized stochastic model data based on ray tracing data.
    
    Args:
        rt_model: Name of the ray tracing model to use as reference
        stochastic_model: Name of the stochastic model to parametrize
        config: Configuration object
        
    Returns:
        Generated channel data matrix
    """
    print(f"Loading ray tracing data for {rt_model}...")
    
    # Load RT data
    load_params = dict(tx_sets=[1], rx_sets=[0], matrices=config.relevant_mats)
    dataset = dm.load(rt_model, **load_params)
    
    # Adjust uniform steps based on dataset size
    steps = config.rt_uniform_steps
    if steps is None:
        steps = [1, 1]
    print(f"Using uniform sampling steps {steps} for {dataset.n_ue} UEs")
    
    # Reduce dataset size with uniform sampling
    dataset_u = dataset.subset(dataset.get_uniform_idxs(steps))
    print(f"After uniform sampling: {dataset_u.n_ue} UEs")
    
    # Consider only active users for redundancy reduction
    dataset_a = dataset_u.subset(dataset_u.get_active_idxs())
    print(f"After active user filtering: {dataset_a.n_ue} UEs")
    
    # Final sampling to match desired size
    n_final_samples = min(config.n_samples, dataset_a.n_ue)
    usr_selection = np.random.choice(np.arange(dataset_a.n_ue), size=n_final_samples, replace=False)
    dataset_t = dataset_a.subset(usr_selection) # this is the final dataset
    print(f"After final sampling: {dataset_t.n_ue} UEs")
    
    # Get LoS & NLoS indices
    los_idxs = np.where(dataset_t.los == 1)[0]
    nlos_idxs = np.where(dataset_t.los == 0)[0]
    
    # Process users in batches
    batch_size = 200
    ch_data_list = []
    
    # Process all LoS users first, then all NLoS users
    for los_status, idxs in [(1, los_idxs), (0, nlos_idxs)]:
        # Create batches of indices
        batches = [idxs[i:i + batch_size] for i in range(0, len(idxs), batch_size)]
        status_str = "LoS" if los_status == 1 else "NLoS"
        
        # Process each batch
        for i, batch in enumerate(batches):
            print(f"Processing {status_str} batch {i + 1}/{len(batches)}...")
            ch_data = process_batch_param(dataset_t, batch, los_status, config, stochastic_model)
            ch_data_list.append(ch_data)
    
    # Concatenate results and process final matrix
    ch_data = np.concatenate(ch_data_list, axis=0)
    mat = ch_data[:, :, :, config.freq_selection].astype(np.complex64)
    print(f"Generated {mat.shape[0]} samples for parametrized {stochastic_model}")
    
    return mat

def process_rt_dataset(dataset, txrx_pair_idx: int, config: DataConfig) -> np.ndarray:
    """Process a ray tracing dataset for a specific tx-rx pair.
    
    Args:
        dataset: DeepMIMO dataset to process
        txrx_pair_idx: Index of tx-rx pair to process
        config: Configuration parameters
        
    Returns:
        Generated channel matrix for the specified tx-rx pair
    """
    # Get indices for current tx-rx pair if multiple pairs exist
    curr_dataset = dataset[txrx_pair_idx] if len(dataset.tx_pos) > 1 else dataset
    
    # Configure uniform sampling steps
    steps = config.rt_uniform_steps if config.rt_uniform_steps else [1, 1]
    print(f"Using uniform sampling steps {steps} for {curr_dataset.n_ue} UEs")
    
    # Set up channel parameters
    ch_params = dm.ChannelParameters()
    ch_params.ofdm.bandwidth = 15e3 * config.n_prbs * SUBCARRIERS_PER_PRB
    ch_params.ofdm.num_subcarriers = config.n_prbs * SUBCARRIERS_PER_PRB
    ch_params.ofdm.selected_subcarriers = config.freq_selection
    ch_params.bs_antenna.shape = np.array([config.n_tx, 1])
    ch_params.ue_antenna.shape = np.array([config.n_rx, 1])

    # Reduce dataset size with uniform sampling
    dataset_u = curr_dataset.subset(curr_dataset.get_uniform_idxs(steps))
    print(f"After uniform sampling: {dataset_u.n_ue} UEs")

    # Consider only active users for redundancy reduction
    dataset_t = dataset_u.subset(dataset_u.get_active_idxs())
    print(f"After active user filtering: {dataset_t.n_ue} UEs")

    # Final sampling to match desired size
    if config.rt_sample_trimming:
        n_final_samples = min(config.n_samples, dataset_t.n_ue)
        usr_selection = np.random.choice(np.arange(dataset_t.n_ue), size=n_final_samples, replace=False)
        dataset_t = dataset_t.subset(usr_selection)
        print(f"After final sampling: {dataset_t.n_ue} UEs")

    return dataset_t.compute_channels(ch_params)

def load_data_matrices(models: List[str], config: DataConfig) -> Dict[str, np.ndarray]:
    """Load data matrices for specified models.
    
    Args:
        models: List of model names to load. Model names can be specified as:
               • For parametrized models: 'model!param!rt_model'
                 - Example: 'UMa!param!asu_campus_3p5'
               • For ray tracing models: 'model!N' where N is transmitter ID
                 - Example: 'asu_campus_3p5!1'
        config: DataConfig instance with generation parameters
        
    Returns:
        Dictionary mapping model names to their data matrices
    """
    data_matrices = {}

    for model in models:
        model_parts = model.split('!')
        model_name = model_parts[0]
        print(f"\nProcessing {model}...")
        
        # Handle stochastic parametrized models (just UMa and UMi for now)
        if len(model_parts) > 1 and model_parts[1] == 'param':
            rt_model = model_parts[2]
            if rt_model not in RT_MODELS:
                raise ValueError(f"Invalid RT model {rt_model} for parametrization")
            if model_name not in ['UMa', 'UMi']:
                raise ValueError(f"Only UMa/UMi models can be parametrized, got {model_name}")
            
            print(f"Generating parametrized {model_name} data using {rt_model}...")
            mat = generate_parametrized_data(rt_model, model_name, config)
            
        elif model_name in STOCHASTIC_MODELS:
            print(f"Generating stochastic data for {model}...")
            ch_gen = SionnaChannelGenerator(num_prbs=config.n_prbs,
                                          channel_name=model,
                                          batch_size=config.batch_size,
                                          n_rx=config.n_rx,
                                          n_tx=config.n_tx,
                                          normalize=False,
                                          seed=config.seed)
            ch_data = sample_ch(ch_gen, config.n_prbs, config.n_samples // config.batch_size, 
                              config.batch_size, config.snr, config.n_rx, config.n_tx)
            mat = ch_data[:, :, :, config.freq_selection].astype(np.complex64)
            
        elif model_name in RT_MODELS:
            print(f"Loading ray tracing data for {model}...")
            
            dataset = dm.load(model_name, matrices=config.relevant_mats)

            # Get number of unique tx-rx pairs
            n_txrx_pairs = len(dataset.tx_pos)
            print(f"Found {n_txrx_pairs} tx-rx pairs in dataset")

            # Parse tx-rx pair selection from model string
            if len(model_parts) > 1:
                tx_rx_pair_idx = model_parts[-1]
            else:
                tx_rx_pair_idx = 'all'

            # Determine which tx-rx pairs to process
            if tx_rx_pair_idx == 'all':
                tx_rx_pair_idxs = range(n_txrx_pairs)
                print("Processing all tx-rx pairs")
            else:
                # Validate requested pair index
                requested_idx = int(tx_rx_pair_idx)
                if requested_idx < 0 or requested_idx >= n_txrx_pairs:
                    raise ValueError(f"Invalid tx-rx pair index {requested_idx}. "
                                  f"Must be between 0 and {n_txrx_pairs-1}")
                tx_rx_pair_idxs = [requested_idx]
                print(f"Processing tx-rx pair {requested_idx}")
            
            # Process selected tx-rx pairs
            mat_list = [process_rt_dataset(dataset, idx, config) for idx in tx_rx_pair_idxs]
            mat = np.concatenate(mat_list, axis=0)

        else:
            raise Exception(f'Model {model} not recognized.')

        print(f"Generated {mat.shape[0]} samples for {model}")
        data_matrices[model] = normalize_data(mat, mode=config.normalize)

    return data_matrices

def normalize_data(data: np.ndarray, mode: str = 'datapoint') -> np.ndarray:
    """Normalize the data based on the specified mode.
    
    Args:
        data: Input data matrix
        mode: Normalization mode ('datapoint' or 'dataset')
        
    Returns:
        ndarray: Normalized data matrix
    """
    # First collect all channel norms
    ch_norms = np.sqrt(np.sum(np.abs(data)**2, axis=(1,2,3), keepdims=True))
    non_zero_ues = np.where(ch_norms[:,0,0,0] > 0)[0]
    
    # if non zero is diff from the actual number of UEs, print warning
    if non_zero_ues.shape[0] != data.shape[0]:
        print(f"Warning: {data.shape[0]} UEs, "
              f"but {non_zero_ues.shape[0]} non-zero UEs")
    data = data[non_zero_ues]
    if not mode:
        return data

    if mode == 'datapoint':
        mat_norm = data[non_zero_ues] / ch_norms[non_zero_ues]
    elif mode == 'dataset-minmax':
        # Get min and max of norms
        min_norm = np.min(ch_norms[non_zero_ues])
        max_norm = np.max(ch_norms[non_zero_ues])
        
        # First normalize to unit norm
        H_unit = data[non_zero_ues] / ch_norms[non_zero_ues]
        
        # Then scale by min-max normalized norms
        norms_norm = (ch_norms[non_zero_ues] - min_norm) / (max_norm - min_norm)
        mat_norm = H_unit * norms_norm
    elif 'dataset-mean' in mode:
        # print(f'mean of not normalized data: {np.mean(np.abs(data)):.2e}')
        # print(f'var of not normalized data: {np.var(np.abs(data)):.2e}')
        
        if 'complex' in mode:
            mean = np.mean(data)
        else:
            mean = np.mean(np.abs(data))
        
        # make the mean of the data be around this order of magnitude
        if mode == 'dataset-mean-around-order':
            order_of_mag = -3 
            mat_norm = data * (10**(order_of_mag - np.floor(np.log10(mean)))) 
        elif mode == 'dataset-mean-precise':
            target_mean = 10**(-3)
            mat_norm = data * (target_mean / mean)
        
        if 'complex' in mode:
            mat_norm = data - mean

        # print(f'mean of mean-normalized data: {np.mean(np.abs(mat_norm)):.2e}')
        # print(f'var of mean-normalized data: {np.var(np.abs(mat_norm)):.2e}')
        if 'var' in mode:
            if mode == 'dataset-mean-var': # additionally, scale variance to 1
                mat_norm /= np.std(np.abs(mat_norm))
            elif mode == 'dataset-mean-var-complex':
                mat_norm = mat_norm / np.std(mat_norm)

            # print(f'mean of fully-normalized data: {np.mean(np.abs(mat_norm)):.2e}')
            # print(f'var of fully-normalized data: {np.var(np.abs(mat_norm)):.2e}')
    else:
        raise ValueError(f"Invalid normalization mode: {mode}")
    
    return mat_norm

def sample_ch(ch_gen, n_prbs: int, n_iter: int = 100, batch_size: int = 10,
              snr: float = 50, n_rx: int = 1, n_tx: int = 10):
    """Generate channel samples using the provided channel generator.
    
    Args:
        ch_gen: Channel generator instance
        n_prbs: Number of PRBs in the UE allocated bandwidth
        n_iter: Number of iterations to generate samples
        batch_size: Number of samples per iteration
        snr: Signal-to-noise ratio in dB
        n_rx: Number of receive antennas
        n_tx: Number of transmit antennas
    
    Returns:
        ndarray: Generated channel samples of shape (n_samples, n_rx, n_tx, n_sub)
    """
    n_samples = n_iter * batch_size
    n_sub = n_prbs * SUBCARRIERS_PER_PRB
    d = np.zeros((n_iter, batch_size, n_rx, n_tx, n_sub), dtype=complex)
    
    print(f'Generating channels for SNR: {snr} dB')
    for i in (pbar := tqdm(range(n_iter))):
        _, d[i] = ch_gen.gen_channel_jit(snr)
        pbar.set_description(f"Iteration {i+1}/{n_iter}")
    
    return d.reshape(n_samples, n_rx, n_tx, n_sub)

def prepare_umap_data(data_matrices: dict, model_names: list, x_points: int = 5000, 
                      seed: Optional[int] = None, release_memory: bool = True, 
                      convert_to_real: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare data matrices for UMAP analysis by sampling and concatenating.
    
    Args:
        data_matrices: Dictionary of data matrices
        model_names: List of model names
        x_points: Number of points to sample from each matrix
        release_memory: Whether to free memory after processing
    
    Returns:
        Tuple of (data_real, labels) where data_real is the concatenated real data
        and labels are the matrix indices
    """
    labels = []
    data = []
    
    if seed:
        np.random.seed(seed)
    
    for i, model in enumerate(model_names):
        matrix = data_matrices[model]
        available_points = matrix.shape[0]
        all_idxs = np.arange(available_points)
        random_idxs = np.random.choice(all_idxs, size=min(available_points, x_points), replace=False)
        data.append(matrix[random_idxs].reshape(len(random_idxs), -1))
        n_points = len(data[-1])
        labels.append(np.ones(n_points) * i)
        print(f"Loaded {n_points} points for {model}")
        
        if release_memory:
            del matrix
    
    # Concatenate all data
    data = np.concatenate(data, axis=0)
    labels = np.concatenate(labels, axis=0)
    
    if convert_to_real:
        data = data.view(np.float32).reshape(data.shape[0], -1)
    
    return data, labels

def detect_outliers(data: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    """
    Detect outliers in the data using z-score method.
    
    Args:
        data: Input data matrix
        threshold: Z-score threshold for outlier detection
        
    Returns:
        Boolean array indicating which samples are outliers
    """
    z_scores = np.abs((data - np.mean(data, axis=0)) / np.std(data, axis=0))
    return np.any(z_scores > threshold, axis=1)

def remove_outliers(data: np.ndarray, labels: np.ndarray, threshold: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove outliers from the data and corresponding labels.
    
    Args:
        data: Input data matrix
        labels: Corresponding labels
        threshold: Z-score threshold for outlier detection
        
    Returns:
        Tuple of (cleaned_data, cleaned_labels)
    """
    outlier_mask = detect_outliers(data, threshold)
    return data[~outlier_mask], labels[~outlier_mask]

def get_matrix_name(ch_model: str, n_samples: int, n_prb: int, n_tx: int = 1, n_rx: int = 1) -> str:
    """
    Generate standardized filename for data matrices.
    
    Args:
        ch_model: Channel model name
        n_samples: Number of samples
        n_prb: Number of PRBs
        n_tx: Number of TX antennas
        n_rx: Number of RX antennas
        
    Returns:
        Standardized filename string
    """
    if n_tx == 1 and n_rx == 1:
        return f'data_{ch_model}_samples_{n_samples}_n-prb_{n_prb}.npy'
    else:
        return f'data_{ch_model}_samples_{n_samples}_n-prb_{n_prb}_n-tx_{n_tx}_n-rx_{n_rx}.npy'

def find_class_outliers(embeddings: np.ndarray, labels: np.ndarray, std_threshold: float = 10) -> dict:
    """
    Find outliers for each class that are more than std_threshold standard deviations from the mean.
    
    Args:
        embeddings: UMAP embeddings of shape (n_samples, 2)
        labels: Array of labels for each point
        std_threshold: Number of standard deviations for outlier detection
        
    Returns:
        Dictionary mapping class indices to arrays of outlier indices
    """
    outliers_by_class = {}
    unique_labels = np.unique(labels)
    
    for label in unique_labels:
        # Get points for this class
        class_mask = labels == label
        class_points = embeddings[class_mask]
        
        # Calculate mean and standard deviation for this class
        mean = np.mean(class_points, axis=0)
        std = np.std(class_points, axis=0)
        
        # Calculate Mahalanobis distance for each point
        distances = np.sqrt(np.sum(((class_points - mean) / std) ** 2, axis=1))
        
        # Find outliers
        class_outlier_mask = distances > std_threshold
        class_outlier_indices = np.where(class_mask)[0][class_outlier_mask]
        
        if len(class_outlier_indices) > 0:
            outliers_by_class[int(label)] = class_outlier_indices
    
    return outliers_by_class

def get_mask_no_outliers(embedding: np.ndarray, outliers_dict: dict) -> np.ndarray:
    """
    Get a mask to remove outliers from the data.
    
    Args:
        embedding: UMAP embeddings
        outliers_dict: Dictionary of outliers by class
        
    Returns:
        Boolean mask indicating which points to keep
    """
    keep_mask = np.ones(len(embedding), dtype=bool)
    for _, outlier_indices in outliers_dict.items():
        curr_mask = ~np.isin(np.arange(len(embedding)), outlier_indices)
        keep_mask &= curr_mask
    return keep_mask

def print_outliers(outliers: dict, models: list) -> None:
    """
    Print information about outliers found in each class.
    
    Args:
        outliers: Dictionary of outliers by class
        models: List of model names
    """
    print("\nOutlier indices by class:")
    for class_idx, outlier_indices in outliers.items():
        print(f"Class {class_idx} ({models[class_idx]}): {len(outlier_indices)} outliers")
        print(f"  Indices: {outlier_indices}") 