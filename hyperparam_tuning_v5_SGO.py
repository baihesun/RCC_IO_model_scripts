# =========================
# Imports
# =========================
import random
import argparse
import pandas as pd
import wandb
import tempfile
import numpy as np

import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # Makes CUDA operations synchronous for debugging

import torch
torch.multiprocessing.set_start_method('spawn', force=True)  # Fixes multiprocessing issues


from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

from pnet import pnet_loader, Pnet, ReactomeNetwork

# =========================
# Reproducibility
# =========================
def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

set_seed(42)

# =========================
# Argument parsing
# =========================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include_somatic", action="store_true")
    parser.add_argument("--include_germline", action="store_true")
    parser.add_argument("--include_other", action="store_true")
    return parser.parse_args()

def project_suffix(include_somatic, include_germline, include_other):
    return f"S{int(include_somatic)}_G{int(include_germline)}_O{int(include_other)}"

# =========================
# Data loading
# =========================
def load_data(home_dir, test=False):
    somatic_lof = pd.read_csv(
        f"{home_dir}/R2000_data/pnet_input_data/v5/somatic_lof_for_pnet_v5.csv",
        index_col=0
    )
    germline_lof = pd.read_csv(
        f"{home_dir}/R2000_data/pnet_input_data/v5/germline_lof_for_pnet_v5.csv",
        index_col=0
    )
    somatic_cnv = pd.read_csv(
        f"{home_dir}/R2000_data/pnet_input_data/v5/somatic_cnv_for_pnet_v5.csv",
        index_col=0
    )

    other_data = pd.read_csv(
        f"{home_dir}/R2000_data/pnet_input_data/v5/other_data_for_pnet_best_v5.csv",
        index_col=0
    )
    target_labels = pd.read_csv(
        f"{home_dir}/R2000_data/pnet_input_data/v5/response_binary_v2_labels.csv",
        index_col=0
    )

    # Drop zero-variance genes
    zero_var_cols = [
        col for col in set(somatic_lof.columns).union(germline_lof.columns)
        if somatic_lof[col].nunique() <= 1 and germline_lof[col].nunique() <= 1
    ]
    somatic_lof.drop(columns=zero_var_cols, errors="ignore", inplace=True)
    germline_lof.drop(columns=zero_var_cols, errors="ignore", inplace=True)
    somatic_cnv.drop(columns=zero_var_cols, errors="ignore", inplace=True)

    other_data = other_data.fillna(other_data.mean())

    if test:
        somatic_lof = somatic_lof.iloc[:, :100]
        germline_lof = germline_lof.iloc[:, :100]
        somatic_cnv = somatic_cnv.iloc[:, :100]
        other_data = other_data.iloc[:, :100]

    return somatic_lof, germline_lof, somatic_cnv, other_data, target_labels

# =========================
# Feature construction
# =========================
def build_genetic_data_dict(
    somatic_lof,
    germline_lof,
    somatic_cnv,
    other_data,
    include_somatic=True,
    include_germline=True,
    include_other=True
):
    genetic_data = {}
    other_data_final = pd.DataFrame(index=other_data.index)

    if include_somatic:
        genetic_data["somatic_lof"] = somatic_lof
        genetic_data["somatic_cnv"] = somatic_cnv
        other_data_final = pd.concat(
            [other_data_final, other_data.filter(like="somatic_")], axis=1
        )

    if include_germline:
        genetic_data["germline_lof"] = germline_lof
        other_data_final = pd.concat(
            [other_data_final, other_data.filter(like="germline_")], axis=1
        )

    if include_other:
        other_data_final = pd.concat(
            [other_data_final, other_data.filter(like="clinical_")], axis=1
        )

    # print size of genetic data
    for name, df in genetic_data.items():
        print(f"  {name}: {df.shape[0]} samples x {df.shape[1]} genes")

    return genetic_data, other_data_final

# =========================
# Model training (for hyperparameter tuning)
# =========================
def run_model(genetic_data, other_data, target_labels, train_ids, val_ids, config, out_dir):

    ### test GPU capability
    print("="*50, flush=True)
    print("CUDA Check:", flush=True)
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)

    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}", flush=True)
        print(f"GPU count: {torch.cuda.device_count()}", flush=True)
        print(f"Current device: {torch.cuda.current_device()}", flush=True)
        print(f"Device name: {torch.cuda.get_device_name(0)}", flush=True)

        # Try to allocate a small tensor to test GPU
        try:
            test_tensor = torch.zeros(1).cuda()
            print("GPU test allocation: SUCCESS", flush=True)
            del test_tensor
        except Exception as e:
            print(f"GPU test allocation FAILED: {e}", flush=True)
    print("="*50, flush=True)

    os.makedirs(out_dir, exist_ok=True)

    with tempfile.TemporaryDirectory(dir="/home/baihesun/tmp") as temp_dir:
        save_path = os.path.join(temp_dir, "checkpoint.pt")

        train_dataset, val_dataset = pnet_loader.generate_train_test(
            genetic_data=genetic_data,
            target=target_labels,
            additional_data=other_data,
            train_inds=train_ids,
            test_inds=val_ids
        )

        reactome_network = ReactomeNetwork.ReactomeNetwork(
            train_dataset.get_genes()
        )

        model = Pnet.PNET_NN(
            reactome_network=reactome_network,
            task="BC",
            nbr_gene_inputs=len(genetic_data),
            additional_dims=train_dataset.additional_data.shape[1],
            output_dim=target_labels.shape[1],
            dropout=config.pathway_dropout,
            gene_dropout=config.pathway_dropout,
            input_dropout=config.input_dropout,
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        train_loader, val_loader = pnet_loader.to_dataloader(
            train_dataset,
            val_dataset,
            batch_size=config.batch_size
        )

        model, train_losses, val_losses = Pnet.train(
            model,
            train_loader,
            val_loader,
            save_path=save_path,
            epochs=400,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            early_stopping=True,
            verbose=True
        )

        for epoch, (tl, vl) in enumerate(zip(train_losses, val_losses), 1):
            wandb.log({
                "epoch": epoch,
                "train_loss": tl,
                "val_loss": vl
            })

        y_true = val_dataset.y.cpu().numpy()
        y_pred = model.predict_proba(
            val_dataset.x,
            val_dataset.additional
        ).detach().cpu().numpy()

        auprc = average_precision_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_pred)

        wandb.log({
            "val_auc": auc,
            "val_auprc": auprc,
            "final_train_loss": train_losses[-1],
            "final_val_loss": val_losses[-1]
        })

    return auprc

# =========================
# W&B sweep training function
# =========================
def wandb_train(include_somatic, include_germline, include_other, test=False):

    wandb.init()

    home_dir = "/home/baihesun"

    train_ids = pd.read_csv(
        f"{home_dir}/R2000_data/pnet_input_data/train_split_participant_ids.tsv",
        sep="\t", header=None
    )[0].tolist()

    val_ids = pd.read_csv(
        f"{home_dir}/R2000_data/pnet_input_data/validation_split_participant_ids.tsv",
        sep="\t", header=None
    )[0].tolist()

    somatic_lof, germline_lof, somatic_cnv, other_data, target_labels = load_data(
        home_dir, test=test
    )

    genetic_data, other_data_final = build_genetic_data_dict(
        somatic_lof,
        germline_lof,
        somatic_cnv,
        other_data,
        include_somatic=include_somatic,
        include_germline=include_germline,
        include_other=include_other
    )

    run_model(
        genetic_data=genetic_data,
        other_data=other_data_final,
        target_labels=target_labels,
        train_ids=train_ids,
        val_ids=val_ids,
        config=wandb.config,
        out_dir=f"{home_dir}/R2000_data/pnet_model_results"
    )

    wandb.finish()

# =========================
# Sweep configuration
# =========================
sweep_config = {
    "method": "bayes",
    "metric": {"name": "val_auprc", "goal": "maximize"},
    "parameters": {
        "weight_decay": {"values": [1e-3]},
        "input_dropout": {"min": 0.1, "max": 0.8},
        "pathway_dropout": {"min": 0.1, "max": 0.5},
        "learning_rate": {
            "distribution": "log_uniform_values",
            "min": 1e-4,
            "max": 1e-2
        },
        "batch_size": {"values": [32, 64, 128]}
    }
}

# =========================
# Main
# =========================
if __name__ == "__main__":

    args = parse_args()

    suffix = project_suffix(
        args.include_somatic,
        args.include_germline,
        args.include_other
    )

    project_name = f"pnet-hyperparam-bayes_{suffix}_v5"

    sweep_id = wandb.sweep(
        sweep=sweep_config,
        project=project_name
    )

    wandb.agent(
        sweep_id,
        function=lambda: wandb_train(
            include_somatic=args.include_somatic,
            include_germline=args.include_germline,
            include_other=args.include_other
        ),
        count=30
    )
