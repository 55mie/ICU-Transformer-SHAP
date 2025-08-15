
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '7'
import argparse
import yaml
import datetime
import torch
import random
import numpy as np
import pickle
import shap
import matplotlib.pyplot as plt
from process import process_mimic

from torch.utils.data import DataLoader, Dataset
import numpy as np
from sklearn.model_selection import  train_test_split
import torch.nn as nn
from torch import optim
def get_score(x, mask):
    mask_bool = mask.astype(bool)
    x_flat = x.reshape(-1, x.shape[-1])         
    m_flat = mask_bool.reshape(-1, mask_bool.shape[-1])
    mins = np.where(m_flat, x_flat,  np.inf).min(axis=0)
    maxs = np.where(m_flat, x_flat, -np.inf).max(axis=0)
    invalid = ~np.isfinite(mins) | ~np.isfinite(maxs)
   
    mins[invalid] = 0.0
    maxs[invalid] = 0.0

    return mins, maxs

def normalize_01(x, z, mask):
    mins, maxs = z
    denom = np.maximum(maxs - mins, 1e-8)
    y = (x - mins) / denom
    y = np.where(mask.astype(bool), y, 0)
    return y



def compute_delta(X_time: np.ndarray, X_mask: np.ndarray) -> np.ndarray:
  
    delta = np.zeros_like(X_time, dtype=np.float32)
    for t in range(1, X_mask.shape[1]):               
        prev_obs = X_mask[:, t - 1, :]              
        delta[:, t, :] = 1 + (1 - prev_obs) * delta[:, t - 1, :]
       
    return delta

def process(feature, mask):
    if feature.shape != mask.shape:
        raise ValueError("shape error")

    N, T, C = feature.shape

  
    last_valid_idx = np.where(mask.astype(bool), np.arange(T)[None, :, None], -1)
    
    last_valid_idx = np.maximum.accumulate(last_valid_idx, axis=1)   # shape (N,T,C)

    
    filled = feature.copy()
    n_idx, t_idx, c_idx = np.nonzero(last_valid_idx >= 0)  
    filled[n_idx, t_idx, c_idx] = feature[n_idx,
                                          last_valid_idx[n_idx, t_idx, c_idx],
                                          c_idx]
    return filled

def get_data_mimic(records, seed):
    y = np.stack([r['info'][9] for r in records])
    blood_gas_data = np.stack([r['blood_gas'][0] for r in records])
    blood_gas_mask = np.stack([r['blood_gas'][1] for r in records])
    cbc_data = np.stack([r['cbc'][0] for r in records])
    cbc_mask = np.stack([r['cbc'][1] for r in records])
    chemistry_data = np.stack([r['chemistry'][0] for r in records])
    chemistry_mask = np.stack([r['chemistry'][1] for r in records])
    coagulation_data = np.stack([r['coagulation'][0] for r in records])
    coagulation_mask = np.stack([r['coagulation'][1] for r in records])
    enzyme_data = np.stack([r['enzyme'][0] for r in records])
    enzyme_mask = np.stack([r['enzyme'][1] for r in records])
    gcs_data = np.stack([r['gcs'][0] for r in records])
    gcs_mask = np.stack([r['gcs'][1] for r in records])
    sofa_data = np.stack([r['sofa'][0] for r in records])
    sofa_mask = np.stack([r['sofa'][1] for r in records])
    vital_data = np.stack([r['vital'][0] for r in records])
    vital_mask = np.stack([r['vital'][1] for r in records])
    treatment_data = np.stack([r['treatment'][0] for r in records])
    treatment_mask = np.stack([r['treatment'][1] for r in records])
   
    X_time = np.concatenate([blood_gas_data, cbc_data, chemistry_data, coagulation_data, enzyme_data, gcs_data, sofa_data, vital_data, treatment_data], axis=-1)
    X_mask = np.concatenate([blood_gas_mask, cbc_mask, chemistry_mask, coagulation_mask, enzyme_mask, gcs_mask, sofa_mask, vital_mask, treatment_mask], axis=-1)
        
    idx = np.arange(len(X_time))
    idx_temp, idx_test = train_test_split(
            idx,              
            test_size=0.20,
            stratify=y,  
            random_state=seed       
        )
    idx_train, idx_val = train_test_split(
            idx_temp,              
            test_size=1/8,
            stratify=y[idx_temp],   
            random_state=seed
        )
    z_data = get_score(X_time[idx_train], X_mask[idx_train])
    X_time = normalize_01(X_time, z_data, X_mask)
    Delta = compute_delta(X_time, X_mask)
    X_time= process(X_time, X_mask)
    X_train = X_time[idx_train]
    X_val = X_time[idx_val]
    X_test = X_time[idx_test]
    y_train = y[idx_train]
    y_val = y[idx_val]
    y_test = y[idx_test]
    X_mask_train = X_mask[idx_train]
    X_mask_val = X_mask[idx_val]
    X_mask_test = X_mask[idx_test]
    Delta_train = Delta[idx_train]
    Delta_val = Delta[idx_val]
    Delta_test = Delta[idx_test]
    pack_train = [X_train, X_mask_train, Delta_train]
    pack_val = [X_val, X_mask_val, Delta_val]
    pack_test = [X_test, X_mask_test, Delta_test]
    return pack_train, pack_val, pack_test, y_train, y_val, y_test

class SepesisDataset(Dataset):
    def __init__(self, pack, y):
        self.pack = [torch.as_tensor(item, dtype=torch.float32) for item in pack]
        self.y = torch.as_tensor(y, dtype=torch.float32) 

    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, index):
        return [t[index] for t in self.pack], self.y[index]
    

def get_loader_mimic(records, seed, batch_size):
    pack_train, pack_val, pack_test, y_train, y_val, y_test = get_data_mimic(records, seed)

    test_dataset = SepesisDataset(pack_test,y_test)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=4)
    
    val_dataset = SepesisDataset(pack_val, y_val)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=4)
    
    train_dataset = SepesisDataset(pack_train, y_train)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=4)
    
    return train_dataloader, val_dataloader, test_dataloader


class Transformer(nn.Module):
    def __init__(self, nc, d_model, n_head, n_layers, dropout):
        super(Transformer, self).__init__()
        
        self.input_proj = nn.Linear(nc, d_model)


        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model,
                                                   nhead=n_head,
                                                   dropout=dropout,
                                                   batch_first=True,
                                                   norm_first=True,)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.fc_out = nn.Linear(d_model, 1)

    def forward(self, pack):
        """
        x: [batch_size, seq_len, input_dim]
        src_key_padding_mask: [batch_size, seq_len] with True for padded positions
        """
        x, mask = pack[0], pack[1] # Only unpack data and mask, delta is not used
        if mask is not None:
            x = x * mask
            mask_bool = mask.to(torch.bool)
            mask = mask_bool.any(dim=-1)

        
        x = self.input_proj(x)  
        encoded = self.transformer_encoder(x, src_key_padding_mask=~mask)  # same shape

       
        out = encoded[:, 0, :]  

        preds = self.fc_out(out) # Output shape: [batch_size, 1]
        # We ensure the output is 2D [batch_size, 1] as expected by SHAP, 
        # instead of being squeezed to 1D.
        if preds.ndim == 1:
            preds = preds.unsqueeze(1)
        return preds
    
import torch.nn.functional as F


def get_model(args):
    if args.model_name == 'transformer':
        return Transformer(
            nc =args.nc,
            d_model = args.d_model,
            n_head = args.n_head,
            n_layers = args.n_layers,
            dropout = args.dropout
        )
    # elif model_name == 'model2':
    #     return GRUD(
    #         input_size = number_feature,
    #         hidden_size = 128,
    #         num_layers = 4,
    #         dropout = 0.1
    #     )

# Wrapper model to handle the way DeepExplainer passes data
class ModelWrapper(nn.Module):
    def __init__(self, model):
        super(ModelWrapper, self).__init__()
        self.model = model

    def forward(self, *args):
        # SHAP passes tensors as separate arguments, so we repack them into a list
        pack = list(args)
        return self.model(pack)

def shap_bee_swarm(model,device, feature_names,y_train,pack_train,y_test,pack_test,top_k_features):
    

    # 1. Prepare balanced background data from the training set
    print("Preparing background data...")
    y_train_labels = y_train
    indices_class_0 = np.where(y_train_labels == 0)[0]
    indices_class_1 = np.where(y_train_labels == 1)[0]
    
    # Ensure we don't sample more than available
    num_background_samples = 100
    num_samples_class_0 = min(len(indices_class_0), num_background_samples)
    num_samples_class_1 = min(len(indices_class_1), num_background_samples)

    background_indices_0 = np.random.choice(indices_class_0, num_samples_class_0, replace=False)
    background_indices_1 = np.random.choice(indices_class_1, num_samples_class_1, replace=False)
    
    background_indices = np.concatenate([background_indices_0, background_indices_1])
    np.random.shuffle(background_indices)

    # background_pack is a list of tensors for the explainer. We only pass data and mask as delta is not used in the graph.
    background_pack = [torch.from_numpy(p[background_indices]).float().to(device) for p in pack_train[:2]]

    # 2. Prepare a balanced subset of the test data to explain
    print("Preparing test data for explanation...")
    y_test_labels = y_test
    test_indices_class_0 = np.where(y_test_labels == 0)[0]
    test_indices_class_1 = np.where(y_test_labels == 1)[0]

    num_test_samples = 100
    num_test_samples_0 = min(len(test_indices_class_0), num_test_samples)
    num_test_samples_1 = min(len(test_indices_class_1), num_test_samples)

    test_subset_indices_0 = np.random.choice(test_indices_class_0, num_test_samples_0, replace=False)
    test_subset_indices_1 = np.random.choice(test_indices_class_1, num_test_samples_1, replace=False)

    test_indices = np.concatenate([test_subset_indices_0, test_subset_indices_1])
    np.random.shuffle(test_indices)
    
    # to_explain_pack is a list of tensors to be explained. We only pass data and mask.
    to_explain_pack = [torch.from_numpy(p[test_indices]).float().to(device) for p in pack_test[:2]]
    to_explain_data = to_explain_pack[0].cpu().numpy() # For plotting against feature values

    # 3. Initialize SHAP explainer and compute SHAP values
    # Using GradientExplainer as it can be more robust with complex architectures like Transformers,
    # which often cause additivity errors with DeepExplainer.
    print("Calculating SHAP values...")
    explainer = shap.GradientExplainer(model, background_pack)
    # GradientExplainer returns a list of SHAP value arrays, one for each input tensor.
    # We are interested in the SHAP values for the primary data tensor, which is the first one.
    shap_values_list = explainer.shap_values(to_explain_pack)
    shap_values = shap_values_list[0]
    
    # The explainer might return an extra dimension from the model's [N, 1] output, squeeze it.
    if shap_values.ndim == 4 and shap_values.shape[-1] == 1:
        shap_values = np.squeeze(shap_values, axis=-1)

    # shap_values have shape [N, T, C]. For a standard beeswarm plot, we need to aggregate over the time dimension (T).
    # A more accurate aggregation is to average the SHAP values and feature values only over the timesteps where the feature was actually present (mask == 1).
    to_explain_mask = to_explain_pack[1].cpu().numpy()  # Shape: [N, T, C]

    # Calculate the sum of SHAP values only for valid timesteps
    masked_shap_values = shap_values * to_explain_mask
    sum_shap_values = np.sum(masked_shap_values, axis=1)  # Shape: [N, C]

    # Count the number of valid timesteps for each feature in each sample
    valid_time_steps = np.sum(to_explain_mask, axis=1)  # Shape: [N, C]
    valid_time_steps[valid_time_steps == 0] = 1  # Avoid division by zero for features that are never present

    # Compute the mean SHAP value over valid timesteps
    shap_values_agg = sum_shap_values / valid_time_steps
    mean_abs_shap = np.abs(shap_values_agg).mean(0)
    top_k_indices = np.argsort(mean_abs_shap)[-top_k_features:][::-1]
    shap_values_agg_selected = shap_values_agg[:,top_k_indices]
    # Do the same for the feature values to ensure alignment in the plot
    masked_to_explain_data = to_explain_data * to_explain_mask
    sum_to_explain_data = np.sum(masked_to_explain_data, axis=1)
    to_explain_data_agg = sum_to_explain_data / valid_time_steps
    to_explain_data_agg_selected = to_explain_data_agg[:,top_k_indices]
    
    selected_feature_names = [feature_names[i] for i in top_k_indices]
    # 4. Generate and save the beeswarm plot
    print("Generating SHAP beeswarm plot...")
    
    # Create a SHAP Explanation object with the original (unsorted) data.
    explanation = shap.Explanation(
        values=shap_values_agg_selected,
        data=to_explain_data_agg_selected,
        feature_names=selected_feature_names
    )
    
    # Adjust figure size for the top 10 features
    plt.figure(figsize=(15, 8))

    # Generate the beeswarm plot. By default, it sorts features by mean absolute SHAP value.
    # We just need to set max_display=10 to show the top 10.
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    
    # Create a directory for plots if it doesn't exist
    plot_dir = f'/media/sda5/xsh-workspace/sepsis/compare_method/ours/experiment/shapley/plots/'
    os.makedirs(plot_dir, exist_ok=True)
    save_path = os.path.join(plot_dir, 'shap_beeswarm_plot.png')
    
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"SHAP beeswarm plot saved to {save_path}")

def shap_bar(model,
    device,
    feature_names,
    pack_train,
    y_train,
    pack_data,
    sample_idx,
    top_k_features: int = 15):
    print("Preparing background data...")

    y_train_labels = y_train
    indices_class_0 = np.where(y_train_labels == 0)[0]
    indices_class_1 = np.where(y_train_labels == 1)[0]
    
    # Ensure we don't sample more than available
    num_background_samples = 100
    num_samples_class_0 = min(len(indices_class_0), num_background_samples)
    num_samples_class_1 = min(len(indices_class_1), num_background_samples)

    background_indices_0 = np.random.choice(indices_class_0, num_samples_class_0, replace=False)
    background_indices_1 = np.random.choice(indices_class_1, num_samples_class_1, replace=False)
    
    background_indices = np.concatenate([background_indices_0, background_indices_1])
    np.random.shuffle(background_indices)

    # background_pack is a list of tensors for the explainer. We only pass data and mask as delta is not used in the graph.
    background_pack = [torch.from_numpy(p[background_indices]).float().to(device) for p in pack_train[:2]]

    # 2. Prepare a balanced subset of the test data to explain
    print("Preparing test data for explanation...")

    sample_pack = [
        torch.from_numpy(t[sample_idx : sample_idx + 1]).float().to(device)
        for t in pack_data[:2]
    ]
    sample_data_np = sample_pack[0].cpu().numpy() 
    sample_mask_np = sample_pack[1].cpu().numpy() 

    explainer = shap.GradientExplainer(model, background_pack)
    shap_values_list = explainer.shap_values(sample_pack)
  
    shap_values = shap_values_list[0]  # [1, T, C]
    if shap_values.ndim == 4 and shap_values.shape[-1] == 1:
        shap_values = np.squeeze(shap_values, axis=-1)
    masked_sv = shap_values * sample_mask_np
    sv_sum = masked_sv.sum(axis=1)
    valid_steps = sample_mask_np.sum(axis=1)  # [1, C]
    valid_steps[valid_steps == 0] = 1  # avoid division‑by‑zero
    sv_mean = (sv_sum / valid_steps).squeeze(0)  # [C]
    abs_mean = np.abs(sv_mean)
    top_idx = np.argsort(abs_mean)[-top_k_features:][::-1]
    sv_sel = sv_mean[top_idx]
    data_sum = (sample_data_np * sample_mask_np).sum(axis=1).squeeze(0)  # [C]
    data_mean = data_sum / valid_steps.squeeze(0)
    data_sel = data_mean[top_idx]
    feat_names_sel = [feature_names[i] for i in top_idx]
    print("Generating SHAP bar plot...")
    
    # Create a SHAP Explanation object with the original (unsorted) data.
    explanation = shap.Explanation(
        values=sv_sel,
     
        data=data_sel,
        feature_names=feat_names_sel
    )
    # Adjust figure size for the top 10 features
    plt.figure(figsize=(15, 8))

    # Generate the waterfall plot. By default, it sorts features by mean absolute SHAP value.
    # We just need to set max_display=10 to show the top 10.
    shap.plots.bar(explanation, max_display=15, show=False)
    
    # Create a directory for plots if it doesn't exist
    plot_dir = f'/media/sda5/xsh-workspace/sepsis/compare_method/ours/experiment/shapley/plots/'
    os.makedirs(plot_dir, exist_ok=True)
    save_path = os.path.join(plot_dir, 'shap_bar_plot.png')
    
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"SHAP bar plot saved to {save_path}")
    return 

def shap_waterfall(model,
    device,
    feature_names,
    pack_train,
    y_train,
    pack_data,
    sample_idx,
    top_k_features: int = 15):
    print("Preparing background data...")

    y_train_labels = y_train
    indices_class_0 = np.where(y_train_labels == 0)[0]
    indices_class_1 = np.where(y_train_labels == 1)[0]
    
    # Ensure we don't sample more than available
    num_background_samples = 100
    num_samples_class_0 = min(len(indices_class_0), num_background_samples)
    num_samples_class_1 = min(len(indices_class_1), num_background_samples)

    background_indices_0 = np.random.choice(indices_class_0, num_samples_class_0, replace=False)
    background_indices_1 = np.random.choice(indices_class_1, num_samples_class_1, replace=False)
    
    background_indices = np.concatenate([background_indices_0, background_indices_1])
    np.random.shuffle(background_indices)

    # background_pack is a list of tensors for the explainer. We only pass data and mask as delta is not used in the graph.
    background_pack = [torch.from_numpy(p[background_indices]).float().to(device) for p in pack_train[:2]]

    # 2. Prepare a balanced subset of the test data to explain
    print("Preparing test data for explanation...")

    sample_pack = [
        torch.from_numpy(t[sample_idx : sample_idx + 1]).float().to(device)
        for t in pack_data[:2]
    ]
    sample_data_np = sample_pack[0].cpu().numpy() 
    sample_mask_np = sample_pack[1].cpu().numpy() 

    explainer = shap.GradientExplainer(model, background_pack)
    shap_values_list = explainer.shap_values(sample_pack)
    base_value = float(model(*background_pack).mean().item())
    shap_values = shap_values_list[0]  # [1, T, C]
    if shap_values.ndim == 4 and shap_values.shape[-1] == 1:
        shap_values = np.squeeze(shap_values, axis=-1)
    masked_sv = shap_values * sample_mask_np
    sv_sum = masked_sv.sum(axis=1)
    valid_steps = sample_mask_np.sum(axis=1)  # [1, C]
    valid_steps[valid_steps == 0] = 1  # avoid division‑by‑zero
    sv_mean = (sv_sum / valid_steps).squeeze(0)  # [C]
    abs_mean = np.abs(sv_mean)
    top_idx = np.argsort(abs_mean)[-top_k_features:][::-1]
    sv_sel = sv_mean[top_idx]
    data_sum = (sample_data_np * sample_mask_np).sum(axis=1).squeeze(0)  # [C]
    data_mean = data_sum / valid_steps.squeeze(0)
    data_sel = data_mean[top_idx]
    feat_names_sel = [feature_names[i] for i in top_idx]
    print("Generating SHAP waterfall plot...")
    
    # Create a SHAP Explanation object with the original (unsorted) data.
    explanation = shap.Explanation(
        values=sv_sel,
        base_values=base_value,
        data=data_sel,
        feature_names=feat_names_sel
    )
    # Adjust figure size for the top 10 features
    plt.figure(figsize=(15, 8))

    # Generate the waterfall plot. By default, it sorts features by mean absolute SHAP value.
    # We just need to set max_display=10 to show the top 10.
    shap.plots.waterfall(explanation, max_display=15, show=False)
    
    # Create a directory for plots if it doesn't exist
    plot_dir = f'/media/sda5/xsh-workspace/sepsis/compare_method/ours/experiment/shapley/plots/'
    os.makedirs(plot_dir, exist_ok=True)
    save_path = os.path.join(plot_dir, 'shap_waterfall_plot.png')
    
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"SHAP waterfall plot saved to {save_path}")
    return 
def main(args):
    plot_stat=[[],[],[],[],[],[]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # exp_name = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
    for window in range(args.consider_hours, args.consider_hours+1):
        print('start processing window: ', window)
        data_file = f'/media/sda5/xsh-workspace/sepsis/compare_method/ours/experiment/study4/temp_data/{window}_{args.target_days}_{args.timeliness}_{args.missing_throshold}_{args.shift}_{args.all_include}.pkl'
        if os.path.exists(data_file):
            with open(data_file, 'rb') as f:
                records = pickle.load(f)  
        else:
            records = process_mimic(window, args.target_days, args.timeliness, args.missing_throshold, args.shift, args.all_include)
            with open(data_file, 'wb') as f:
                pickle.dump(records, f)
    
    # train_dataloader, val_dataloader, test_dataloader = get_loader_mimic(records, seed=args.base_seed, batch_size=args.batch_size)
    pack_train, pack_val, pack_test, y_train, y_val, y_test = get_data_mimic(records, seed=args.base_seed)
    model = get_model(args).to(device)
    load_dir = f'{args.pretrained}/{args.data_set}_all_{args.consider_hours}_{args.target_days}_{args.timeliness}_{args.missing_throshold}_{args.shift}_{args.all_include}_{args.z_normalize}/{args.model_name}_{args.d_model}_{args.n_layers}_{args.n_head}_{args.dropout}/{args.loss_fn}_{args.observe}/20250731T111738/{window}/run_{1}/checkpoints/model_best.pkl'
    state_dict = torch.load(load_dir, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Wrap the model for SHAP compatibility
    model_wrapper = ModelWrapper(model).to(device)
    model_wrapper.eval()

    feature_names = args.attribute_name
    shap_bee_swarm(model_wrapper,device, feature_names,y_train,pack_train,y_test,pack_test,args.top_k_features)
    # shap_waterfall(model_wrapper,device,feature_names,pack_train,y_train,pack_test, 0, args.top_k_features)
    shap_bar(model_wrapper,device,feature_names,pack_train,y_train,pack_test, 0, args.top_k_features)


    return
 

if __name__ == "__main__":

    with open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/experiment/shapley/config.yml', 'r') as f:
        config = yaml.safe_load(f)

    parser = argparse.ArgumentParser()
    for key, value in config.items():
        arg_type = type(value)
        if isinstance(value, bool):
            parser.add_argument(f'--{key}', default=value, action='store_true' if value else 'store_false')
        else:
            parser.add_argument(f'--{key}', type=arg_type, default=value)

    args = parser.parse_args()
    print(args)
    main(args)
