# =========================
# Imports
# =========================
import os
import random
import argparse
import torch
import pandas as pd
import wandb
import tempfile
import numpy as np

from sklearn.metrics import roc_auc_score, average_precision_score

from pnet import pnet_loader, Pnet, ReactomeNetwork

# =========================
# Argument parsing
# =========================
def parse_args():
    parser = argparse.ArgumentParser()

    # Data switches
    parser.add_argument("--include_somatic", action="store_true")
    parser.add_argument("--include_germline", action="store_true")
    parser.add_argument("--include_other", action="store_true")

    # NEW: Automatically fetch best hyperparameters from project
    parser.add_argument("--auto_fetch", action="store_true",
                       help="Automatically fetch best hyperparameters from W&B project")
    parser.add_argument("--username", type=str,
                       default="sunbaih-dana-farber-cancer-institute",
                       help="W&B username")

    # Optional: Manual hyperparameters (if not using auto_fetch)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--input_dropout", type=float, default=None)
    parser.add_argument("--pathway_dropout", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)

    return parser.parse_args()

def project_suffix(include_somatic, include_germline, include_other):
    return f"S{int(include_somatic)}_G{int(include_germline)}_O{int(include_other)}"

# =========================
# Get best hyperparameters from entire project
# =========================
def get_best_config_from_project(username, project_name, metric="val_auprc"):
    """
    Automatically fetch the best hyperparameters from ALL runs in a W&B project.
    This works across multiple sweeps (e.g., if first sweep failed).

    Args:
        username: W&B username
        project_name: W&B project name
        metric: Metric to optimize (default: "val_auprc")

    Returns:
        dict: Best hyperparameters
    """
    print("\n" + "="*60)
    print(f"FETCHING BEST HYPERPARAMETERS FROM PROJECT")
    print(f"Project: {project_name}")
    print("="*60)

    api = wandb.Api()

    # Get all runs from the project
    runs = api.runs(f"{username}/{project_name}")

    # Filter to only successful runs with the metric
    valid_runs = [
        run for run in runs
        if run.state == "finished" and metric in run.summary
    ]

    if len(valid_runs) == 0:
        raise ValueError(
            f"No successful runs found in project {project_name} with metric '{metric}'. "
            f"Total runs in project: {len(list(runs))}"
        )

    print(f"Found {len(valid_runs)} successful runs (out of {len(list(api.runs(f'{username}/{project_name}')))} total)")

    # Sort by metric (descending for metrics we want to maximize)
    best_run = max(valid_runs, key=lambda run: run.summary.get(metric, 0))

    print(f"\nBest run found: {best_run.name}")
    print(f"  Run ID: {best_run.id}")
    print(f"  Sweep: {best_run.sweep.id if best_run.sweep else 'None (standalone run)'}")
    print(f"  {metric}: {best_run.summary.get(metric, 'N/A'):.4f}")
    if "val_auc" in best_run.summary:
        print(f"  val_auc: {best_run.summary.get('val_auc', 'N/A'):.4f}")

    # Extract hyperparameters
    config = {
        'learning_rate': best_run.config.get('learning_rate'),
        'weight_decay': best_run.config.get('weight_decay'),
        'input_dropout': best_run.config.get('input_dropout'),
        'pathway_dropout': best_run.config.get('pathway_dropout'),
        'batch_size': best_run.config.get('batch_size'),
    }

    # Check if any hyperparameters are missing
    missing = [k for k, v in config.items() if v is None]
    if missing:
        print(f"\n⚠️  Warning: Missing hyperparameters: {missing}")
        print("Available config keys:", list(best_run.config.keys()))

    print("\nBest hyperparameters:")
    for key, value in config.items():
        print(f"  {key}: {value}")

    print("="*60 + "\n")

    return config, best_run

# =========================
# Reproducibility
# =========================
def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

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
# Feature construction (S/G/O logic)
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
# Train + test for one seed
# =========================
def train_and_eval(
    genetic_data,
    other_data,
    target_labels,
    train_val_ids,
    test_ids,
    config,
    seed,
    project_name,
    suffix,
    best_run_info
):
    # Initialize W&B run for this seed
    wandb.init(
        project=project_name,
        config={
            **config,
            'seed': seed,
            'source_run_id': best_run_info.id if best_run_info else 'manual',
            'source_sweep_id': best_run_info.sweep.id if best_run_info and best_run_info.sweep else 'none',
        },
        name=f"test_eval_{suffix}_seed{seed}",
        reinit=True
    )

    print("  [1/7] Creating temp directory...")
    with tempfile.TemporaryDirectory(dir="/home/baihesun/tmp") as temp_dir:
        save_path = os.path.join(temp_dir, "checkpoint.pt")
        print(f"  ✓ Temp dir: {temp_dir}")

        print("  [2/7] Generating train/test datasets...")
        train_dataset, test_dataset = pnet_loader.generate_train_test(
            genetic_data=genetic_data,
            target=target_labels,
            additional_data=other_data,
            train_inds=train_val_ids,
            test_inds=test_ids
        )
        print(f"  ✓ Train size: {len(train_dataset)}, Test size: {len(test_dataset)}")

        print("  [3/7] Building Reactome network...")
        reactome_network = ReactomeNetwork.ReactomeNetwork(
            train_dataset.get_genes()
        )
        print(f"  ✓ Network built")

        print("  [4/7] Initializing P-NET model...")
        model = Pnet.PNET_NN(
            reactome_network=reactome_network,
            task="BC",
            nbr_gene_inputs=len(genetic_data),
            additional_dims=train_dataset.additional_data.shape[1],
            output_dim=target_labels.shape[1],
            dropout=config['pathway_dropout'],
            gene_dropout=config['pathway_dropout'],
            input_dropout=config['input_dropout'],
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        print(f"  ✓ Model initialized")

        print("  [5/7] Creating data loaders...")
        train_loader, test_loader = pnet_loader.to_dataloader(
            train_dataset,
            test_dataset,
            batch_size=config['batch_size']
        )
        print(f"  ✓ Batch size: {config['batch_size']}")

        print("  [6/7] Training model (400 epochs with early stopping)...")
        model, train_losses, test_losses = Pnet.train(
            model,
            train_loader,
            test_loader,
            save_path=save_path,
            epochs=400,
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
            early_stopping=True,
            verbose=True
        )
        print(f"  ✓ Training complete ({len(train_losses)} epochs)")

        # Log epoch-wise losses to W&B
        for epoch, (tl, vl) in enumerate(zip(train_losses, test_losses), 1):
            wandb.log({
                "epoch": epoch,
                "train_loss": tl,
                "test_loss": vl
            })

        print("  [7/7] Evaluating on test set...")
        y_true = test_dataset.y.cpu().numpy()
        y_pred = model.predict_proba(
            test_dataset.x,
            test_dataset.additional
        ).detach().cpu().numpy()

        auprc = average_precision_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_pred)

        results = {
            "test_auc": auc,
            "test_auprc": auprc,
            "final_train_loss": train_losses[-1],
            "final_test_loss": test_losses[-1]
        }
        print(f"  ✓ Evaluation complete")

        Pnet.evaluate_interpret_save(model, test_dataset, f'../results/v5/{suffix}_run{seed}')

        print(f"  ✓ Interpretation saved")

        # Log final results and finish this seed's run
        wandb.log(results)
        wandb.finish()

        return results

# =========================
# Main
# =========================
if __name__ == "__main__":

    args = parse_args()
    home_dir = "/home/baihesun"

    suffix = project_suffix(
        args.include_somatic,
        args.include_germline,
        args.include_other
    )

    sweep_project_name = f"pnet-hyperparam-bayes_{suffix}_v5"
    eval_project_name = f"pnet_{suffix}_Test_eval_v5_interpret"

    # Get hyperparameters: either auto-fetch or use manual
    best_run_info = None
    if args.auto_fetch:
        # Automatically fetch best hyperparameters from project
        best_config, best_run_info = get_best_config_from_project(
            args.username,
            sweep_project_name,
            metric="val_auprc"
        )
    else:
        # Use manually provided hyperparameters
        if any(v is None for v in [args.learning_rate, args.weight_decay,
                                     args.input_dropout, args.pathway_dropout,
                                     args.batch_size]):
            raise ValueError(
                "Either use --auto_fetch to automatically get hyperparameters, "
                "or provide all hyperparameters manually "
                "(--learning_rate, --weight_decay, --input_dropout, "
                "--pathway_dropout, --batch_size)"
            )

        best_config = {
            'learning_rate': args.learning_rate,
            'weight_decay': args.weight_decay,
            'input_dropout': args.input_dropout,
            'pathway_dropout': args.pathway_dropout,
            'batch_size': args.batch_size,
        }
        print("\nUsing manually provided hyperparameters:")
        for key, value in best_config.items():
            print(f"  {key}: {value}")

    # Load splits
    train_ids = pd.read_csv(
        f"{home_dir}/R2000_data/pnet_input_data/train_split_participant_ids.tsv",
        sep="\t", header=None
    )[0].tolist()

    val_ids = pd.read_csv(
        f"{home_dir}/R2000_data/pnet_input_data/validation_split_participant_ids.tsv",
        sep="\t", header=None
    )[0].tolist()

    test_ids = pd.read_csv(
        f"{home_dir}/R2000_data/pnet_input_data/test_split_participant_ids.tsv",
        sep="\t", header=None
    )[0].tolist()

    train_val_ids = train_ids + val_ids

    # Load data
    somatic_lof, germline_lof, somatic_cnv, other_data, target_labels = load_data(home_dir)

    genetic_data, other_data_final = build_genetic_data_dict(
        somatic_lof,
        germline_lof,
        somatic_cnv,
        other_data,
        include_somatic=args.include_somatic,
        include_germline=args.include_germline,
        include_other=args.include_other
    )

    print("\n" + "="*60)
    print("EVALUATING ON TEST SET (5 SEEDS)")
    print("="*60)

    all_metrics = []

    for seed in range(5):
        print(f"\n{'='*60}")
        print(f"SEED {seed}")
        print(f"{'='*60}")

        set_seed(seed)
        print(f"✓ Set random seed to {seed}")

        print(f"Starting training...")
        metrics = train_and_eval(
            genetic_data,
            other_data_final,
            target_labels,
            train_val_ids,
            test_ids,
            best_config,
            seed,
            eval_project_name,
            suffix,
            best_run_info
        )

        metrics["seed"] = seed
        all_metrics.append(metrics)

        print(f"✓ Seed {seed} complete:")
        print(f"  Test AUPRC: {metrics['test_auprc']:.4f}")
        print(f"  Test AUC: {metrics['test_auc']:.4f}")

    # Aggregate results
    df = pd.DataFrame(all_metrics)

    final_results = {
        "test_auc_mean": df.test_auc.mean(),
        "test_auc_std": df.test_auc.std(),
        "test_auprc_mean": df.test_auprc.mean(),
        "test_auprc_std": df.test_auprc.std(),
    }

    # Create a summary run for aggregate results
    wandb.init(
        project=eval_project_name,
        config={
            **best_config,
            'include_somatic': args.include_somatic,
            'include_germline': args.include_germline,
            'include_other': args.include_other,
            'source_run_id': best_run_info.id if best_run_info else 'manual',
            'source_sweep_id': best_run_info.sweep.id if best_run_info and best_run_info.sweep else 'none',
            'num_seeds': 5,
        },
        name=f"test_eval_{suffix}_summary",
        reinit=True
    )
    wandb.log(final_results)
    wandb.finish()

    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"Configuration: {suffix}")
    print(f"Test AUPRC: {final_results['test_auprc_mean']:.4f} ± {final_results['test_auprc_std']:.4f}")
    print(f"Test AUC: {final_results['test_auc_mean']:.4f} ± {final_results['test_auc_std']:.4f}")
    print("="*60 + "\n")
