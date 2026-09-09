import optuna
import subprocess
import re

def objective(trial):

    # ------------------------------------------------------------
    # Ask Optuna for hyperparameters
    # ------------------------------------------------------------

    etpc_bert_lr = trial.suggest_float(
        "etpc_bert_lr",
        3e-8,
        1e-6,
        log=True
    )

    etpc_head_lr = trial.suggest_float(
        "etpc_head_lr",
        1e-4,
        1e-3,
        log=True
    )

    etpc_focal_gamma = trial.suggest_float(
        "etpc_focal_gamma",
        0.5,
        10.0,
        step=0.5
    )

    hidden_dropout_prob = trial.suggest_float(
        "hidden_dropout_prob",
        0.2,
        0.4
    )

    weight_decay = trial.suggest_float(
        "weight_decay",
        1e-4,
        5e-2,
        log=True
    )

    warmup_steps = trial.suggest_int(
        "warmup_steps",
        0,
        35
    )

    batch_size = trial.suggest_categorical(
        "batch_size",
        [32, 64]
    )

    # ------------------------------------------------------------
    # Build command for your ORIGINAL training script
    # ------------------------------------------------------------

    command = [
        "python",
        "-u",
        "multitask_classifier.py",

        "--use_gpu",

        "--local_files_only",
        
        "--option",
        "finetune",
        
        "--task",
        "etpc",

        "--etpc_bert_lr",
        str(etpc_bert_lr),

        "--etpc_head_lr",
        str(etpc_head_lr),

        "--etpc_focal_gamma",
        str(etpc_focal_gamma),

        "--hidden_dropout_prob",
        str(hidden_dropout_prob),

        "--weight_decay",
        str(weight_decay),

        "--warmup_steps",
        str(warmup_steps),

        "--batch_size",
        str(batch_size),

        # Keep other settings fixed

        "--paraphrase_type_mode",
        "cross",

        "--seed",
        "11711",

    ]

    print("\nRunning:")
    print(" ".join(command))

    # ------------------------------------------------------------
    # Run ORIGINAL program
    # ------------------------------------------------------------

    result = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    output_lines = []

    for line in result.stdout:
        print(line, end="", flush=True)
        output_lines.append(line)

    result.wait()

    output = "".join(output_lines)

    # ------------------------------------------------------------
    # Check whether training succeeded
    # ------------------------------------------------------------

    if result.returncode != 0:

        raise RuntimeError(
            f"Training failed for trial {trial.number}"
        )

    # ------------------------------------------------------------
    # Extract Dev Accuracy from printed output
    # ------------------------------------------------------------

    acc_match = re.search(
        r"dev etpc acc ::\s*([0-9.eE+-]+)",
        output
    )

    if acc_match is None:

        raise RuntimeError(
            "Could not find Dev Accuracy in training output."
        )

    dev_acc = float(acc_match.group(1))

    # ------------------------------------------------------------
    # Print both metrics
    # ------------------------------------------------------------

    print(
        f"Trial {trial.number} "
        f"Dev Accuracy = {dev_acc:.4f} "
    )

    # ------------------------------------------------------------
    # Optuna still optimizes Dev Accuracy
    # ------------------------------------------------------------

    return dev_acc

# ================================================================
# Save results after every completed trial
# ================================================================

def save_results(study, trial):
    study.trials_dataframe().to_csv(
        "optuna_results_20.csv",
        index=False
    )

# ================================================================
# Create Optuna study
# ================================================================

study = optuna.create_study(
    direction="maximize",
    study_name="bart_etpc_search_20",
    storage="sqlite:///bart_etpc_search_20.db",
    load_if_exists=True,
    sampler=optuna.samplers.TPESampler(
        seed=11711
    )
)

study.optimize(
    objective,
    n_trials=40,
    callbacks=[save_results]
)

# ================================================================
# Results
# ================================================================

print("\n" + "=" * 60)
print("BEST TRIAL")
print("=" * 60)

print(
    f"Best Dev Accuracy: {study.best_value:.4f}"
)

print("\nBest hyperparameters:")

for parameter, value in study.best_params.items():
    print(f"{parameter}: {value}")

# Final save
study.trials_dataframe().to_csv(
    "optuna_results_20.csv",
    index=False
)