import json
import pandas as pd
import spacy
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def load_all_metrics(base_dir):
    all_data = []
    if not os.path.exists(base_dir):
        raise FileNotFoundError(f"Directory not found: {base_dir}")

    for model_name in os.listdir(base_dir):
        model_dir = os.path.join(base_dir, model_name)
        if not os.path.isdir(model_dir): continue

        for run_folder in os.listdir(model_dir):
            run_dir = os.path.join(model_dir, run_folder)
            trace_path = os.path.join(run_dir, "metrics_trace.csv")

            if os.path.exists(trace_path):
                df = pd.read_csv(trace_path)
                df["iteration"] = np.arange(len(df))
                df["Model"] = model_name
                df["Run"] = run_folder
                all_data.append(df)

    if not all_data:
        raise ValueError("No metrics_trace.csv files found.")

    return pd.concat(all_data, ignore_index=True)


def set_style():
    sns.set_theme(style="whitegrid", font_scale=0.9)
    plt.rcParams.update({
        "grid.alpha": 0.3,
        "grid.linewidth": 0.4,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.title_fontsize": 8
    })


def plot_metrics(df, dimension="Row", dataset_name="Dataset", base_dir="figures/benchmark"):
    df = df[df["iteration"] <= 100].copy()
    set_style()

    save_dir = os.path.join(base_dir, dataset_name, "scores")
    os.makedirs(save_dir, exist_ok=True)

    metrics = [f"{dimension}_ARI_history", f"{dimension}_NMI_history", f"{dimension}_ACC_history"]
    valid_metrics = [m for m in metrics if m in df.columns and df[m].notna().any()]

    if not valid_metrics:
        print(f"Skipping {dimension} metrics plot: No valid data found.")
        return

    models = df["Model"].unique()
    palette = dict(zip(models, sns.color_palette("tab10", len(models))))

    for metric in valid_metrics:
        clean_metric_name = metric.replace(f"{dimension}_", "").replace("_history", "")

        for model_name in models:
            fig, ax = plt.subplots(figsize=(3.5, 2.5))
            subset = df[df["Model"] == model_name]

            sns.lineplot(
                data=subset, x="iteration", y=metric,
                color=palette[model_name], ax=ax, linewidth=1.2
            )

            ax.set_title("")
            ax.set_ylabel(clean_metric_name, fontsize=9)
            ax.set_xlabel("Iteration", fontsize=9)
            ax.margins(x=0.02)

            filename = f"{dimension}_{clean_metric_name}_{model_name}_{dataset_name}.pdf"
            filepath = os.path.join(save_dir, filename)

            plt.tight_layout()
            plt.savefig(filepath, format="pdf", bbox_inches="tight", dpi=300)
            print(f"Saved -> {filepath}")
            plt.close()


def plot_likelihood(df, dataset_name="Dataset", base_dir="figures/benchmark"):
    df = df[df["iteration"] <= 100].copy()
    set_style()

    save_dir = os.path.join(base_dir, dataset_name, "likelihood")
    os.makedirs(save_dir, exist_ok=True)

    metric = "log_likelihood_history"
    if metric not in df.columns or df[metric].isna().all():
        print("Skipping Log-Likelihood plot: No data found.")
        return

    models = df["Model"].unique()
    palette = dict(zip(models, sns.color_palette("tab10", len(models))))

    for model_name in models:
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        subset = df[df["Model"] == model_name]

        sns.lineplot(
            data=subset, x="iteration", y=metric,
            ax=ax, linewidth=1.2, color=palette[model_name]
        )

        ax.set_title("")
        ax.set_ylabel("Log-Likelihood", fontsize=9)
        ax.set_xlabel("Iteration", fontsize=9)
        ax.margins(x=0.02)

        filename = f"log_likelihood_{model_name}_{dataset_name}.pdf"
        filepath = os.path.join(save_dir, filename)

        plt.tight_layout()
        plt.savefig(filepath, format="pdf", bbox_inches="tight", dpi=300)
        print(f"Saved -> {filepath}")
        plt.close()


def plot_cluster_evolution(df, true_k=None, true_l=None, dataset_name="Dataset", base_dir="figures/benchmark"):
    set_style()

    save_dir = os.path.join(base_dir, dataset_name, "cluster_evolution")
    os.makedirs(save_dir, exist_ok=True)

    models = df["Model"].unique()
    palette = dict(zip(models, sns.color_palette("tab10", len(models))))

    for model_name in models:
        subset = df[df["Model"] == model_name]

        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        sns.lineplot(data=subset, x="iteration", y="K_history", color=palette[model_name], ax=ax, linewidth=1.2)
        ax.set_title("")
        ax.set_ylabel(r"Row Clusters ($K$)", fontsize=9)
        ax.set_xlabel("Iteration", fontsize=9)
        if true_k:
            ax.axhline(true_k, color="black", linestyle="--", linewidth=1.5, zorder=10, label="Ground Truth")
            ax.legend(loc="best", frameon=True)

        plt.tight_layout()
        filepath_k = os.path.join(save_dir, f"row_cluster_evol_{model_name}_{dataset_name}.pdf")
        plt.savefig(filepath_k, format="pdf", bbox_inches="tight", dpi=300)
        print(f"Saved -> {filepath_k}")
        plt.close()

        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        sns.lineplot(data=subset, x="iteration", y="L_history", color=palette[model_name], ax=ax, linewidth=1.2)
        ax.set_title("")
        ax.set_ylabel(r"Column Clusters ($L$)", fontsize=9)
        ax.set_xlabel("Iteration", fontsize=9)
        if true_l:
            ax.axhline(true_l, color="black", linestyle="--", linewidth=1.5, zorder=10, label="Ground Truth")
            ax.legend(loc="best", frameon=True)

        plt.tight_layout()
        filepath_l = os.path.join(save_dir, f"col_cluster_evol_{model_name}_{dataset_name}.pdf")
        plt.savefig(filepath_l, format="pdf", bbox_inches="tight", dpi=300)
        print(f"Saved -> {filepath_l}")
        plt.close()



def generate_model_heatmaps(model_runs_dir, X_matrix, df_metrics, dataset_name="Dataset", base_dir="figures/benchmark",
                            vmax_percentile=100):
    CMAP = sns.color_palette("viridis", as_cmap=True)
    save_dir = os.path.join(base_dir, dataset_name, "heatmap")
    os.makedirs(save_dir, exist_ok=True)

    if X_matrix is None:
        print("Skipping heatmaps: X matrix is not loaded.")
        return

    N, P = X_matrix.shape

    def _plot_and_save_heatmap(matrix, filename, z_sorted=None, w_sorted=None):
        fig, ax = plt.subplots(figsize=(7, 6))

        vmin = int(matrix.min())
        vmax = int(np.percentile(matrix, vmax_percentile))

        im_kw = dict(
            aspect="auto",
            cmap=CMAP,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest"
        )

        im = ax.imshow(matrix, rasterized=True, **im_kw)

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        if z_sorted is not None and w_sorted is not None:
            K = len(np.unique(z_sorted))
            L = len(np.unique(w_sorted))
            ax.set_xlabel(f"Columns  (L={L} clusters)", fontsize=12, color="#555555")
            ax.set_ylabel(f"Rows  (K={K} clusters)", fontsize=12, color="#555555")

            _, row_counts = np.unique(z_sorted, return_counts=True)
            row_bounds = np.cumsum(row_counts)[:-1]

            _, col_counts = np.unique(w_sorted, return_counts=True)
            col_bounds = np.cumsum(col_counts)[:-1]

            for r in row_bounds:
                ax.axhline(r - 0.5, color="#ffffff", lw=1.2, alpha=0.9)
            for c in col_bounds:
                ax.axvline(c - 0.5, color="#ffffff", lw=1.2, alpha=0.9)
        else:
            ax.set_xlabel(f"Columns  (P={P})", fontsize=12, color="#555555")
            ax.set_ylabel(f"Rows  (N={N})", fontsize=12, color="#555555")

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Counts", rotation=270, labelpad=20, fontsize=12, color="#555555")
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(colors="#555555")

        ax.set_title("")

        fig.tight_layout()
        filepath = os.path.join(save_dir, filename)
        fig.savefig(filepath, format="pdf", bbox_inches="tight", dpi=300)
        print(f"Saved -> {filepath}")
        plt.close(fig)

    _plot_and_save_heatmap(X_matrix, f"Heatmap_raw_{dataset_name}.pdf")

    idx = df_metrics.groupby(["Model", "Run"])["iteration"].idxmax()
    df_final = df_metrics.loc[idx].copy()

    for model_name in df_final["Model"].unique():
        model_runs = df_final[df_final["Model"] == model_name]

        if model_runs.empty:
            continue

        if "log_likelihood_history" in model_runs.columns and not model_runs["log_likelihood_history"].isna().all():
            best_run = model_runs.loc[model_runs["log_likelihood_history"].idxmax(), "Run"]
        else:
            best_run = model_runs["Run"].iloc[0]

        state_path = os.path.join(model_runs_dir, model_name, best_run, "model_state.npz")

        if os.path.exists(state_path):
            state = np.load(state_path)
            z_inferred = state.get('z')
            w_inferred = state.get('w')

            if z_inferred is not None and w_inferred is not None:
                row_idx = np.argsort(z_inferred)
                col_idx = np.argsort(w_inferred)
                X_sorted = X_matrix[row_idx, :][:, col_idx]

                z_sorted = z_inferred[row_idx]
                w_sorted = w_inferred[col_idx]

                _plot_and_save_heatmap(
                    X_sorted,
                    f"Heatmap_{model_name}_{dataset_name}.pdf",
                    z_sorted=z_sorted,
                    w_sorted=w_sorted
                )

def print_final_statistics(df):

    idx = df.groupby(["Model", "Run"])["iteration"].idxmax()
    df_final = df.loc[idx].copy()

    time_col = "time_sec_history" if "time_sec_history" in df.columns else "time_sec"
    total_time = None
    if time_col in df.columns:
        total_time = df.groupby(["Model", "Run"])[time_col].sum().reset_index()

    metrics_to_print = [col for col in df.columns if "_history" in col and col != time_col]

    print("\n" + "="*60)
    print("  FINAL PERFORMANCE SUMMARY (Mean ± Standard Deviation)")
    print("="*60)

    for model in df_final["Model"].unique():
        print(f"\n---> Model: {model} <---")
        subset = df_final[df_final["Model"] == model]

        for metric in metrics_to_print:
            if subset[metric].notna().any():
                mean_val = subset[metric].mean()
                std_val = subset[metric].std()
                clean_name = metric.replace("_history", "")

                if clean_name in ["K", "L"]:
                    print(f"  {clean_name:<10}: {mean_val:.1f} ± {std_val:.2f}")
                else:
                    print(f"  {clean_name:<10}: {mean_val:.4f} ± {std_val:.4f}")

        if total_time is not None:
            t = total_time[total_time["Model"] == model][time_col]
            print(f"  {'Time (s)':<10}: {t.mean():.2f} ± {t.std():.2f}")
    print("="*60 + "\n")


def load_dataset(dataset_name, base_dir="data/"):

    file_path = os.path.join(base_dir, f"{dataset_name}.npz")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist. Run the preprocessing first.")

    data = np.load(file_path, allow_pickle=True)

    X = data['X']

    true_z = data['true_z'] if data['true_z'].size > 0 else None
    true_w = data['true_w'] if data['true_w'].size > 0 else None

    return X, true_z, true_w

nlp = spacy.load("en_core_web_sm")
KEPT_LABELS = {"GPE", "ORG", "LOC", "PRODUCT", "NORP"}
KEPT_POS = {"NOUN", "PROPN", "ADJ"}
CUSTOM_STOPWORDS = {
    "com", "edu", "org", "net", "http", "www", "subject", "from", "lines",
    "article", "writes", "wrote", "reply", "post",
    "say", "said", "also", "would", "could", "thing", "time",
    "one", "us", "mr", "non",
}

def spacy_tokenizer(doc):

    tokens = []
    ent_tokens = set()

    for ent in doc.ents:
        for tok in ent:
            ent_tokens.add(tok.i)
        if ent.label_ in KEPT_LABELS:
            parts = [t.text.lower() for t in ent
                     if (not t.is_punct and not t.like_num and t.text.isalnum()) and len(t.text) >= 2]
            if not parts:
                continue
            merged = "_".join(parts)
            if 3 <= len(merged) <= 30:
                tokens.append(merged)

    for t in doc:
        if t.i in ent_tokens:
            continue
        lemma = t.lemma_.lower()
        if (
            t.is_alpha
            and not t.is_stop
            and t.pos_ in KEPT_POS
            and lemma not in CUSTOM_STOPWORDS
            and 3 <= len(lemma) <= 15
        ):
            tokens.append(lemma)

    return tokens


def preprocess_corpus(raw_data, labels_str, config, verbose=True):
    # 1. Shuffle
    indices = np.arange(len(raw_data))
    np.random.shuffle(indices)
    raw_data = list(raw_data)
    raw_data = [raw_data[i] for i in indices]
    labels_str = np.array(labels_str)[indices]

    vals, counts = np.unique(labels_str, return_counts=True)
    sizes_before = dict(zip(vals, counts))

    if verbose:
        print("[STEP 1] Tokenizing with nlp.pipe()...")
    n_process = max(1, os.cpu_count() - 1)
    tokenized = [
        " ".join(spacy_tokenizer(doc))
        for doc in nlp.pipe(raw_data, batch_size=128, n_process=n_process)
    ]

    doc_lengths = np.array([len(t.split()) for t in tokenized])
    doc_mask = (doc_lengths >= config.get("doc_length_min", 20)) & \
               (doc_lengths <= config.get("doc_length_max", 250))
    tokenized = [t for t, keep in zip(tokenized, doc_mask) if keep]
    labels_str = labels_str[doc_mask]

    if verbose:
        print("[STEP 2] Vectorization...")
    vectorizer = CountVectorizer(
        tokenizer=lambda x: x.split(),
        token_pattern=None,
        max_df=config.get("max_df", 0.5),
        min_df=config.get("min_df", 10),
        max_features=config.get("max_words", 2000),
        dtype=np.int32,
    )
    X = vectorizer.fit_transform(tokenized).toarray().astype(int)
    vocab = vectorizer.get_feature_names_out()

    doc_mask = X.sum(axis=1) > 0
    X = X[doc_mask]
    true_labels_str = labels_str[doc_mask]

    le = LabelEncoder()
    true_labels_encoded = le.fit_transform(true_labels_str)

    word_mask = X.sum(axis=0) > 0
    X = X[:, word_mask]
    vocab = vocab[word_mask]

    return (X, true_labels_encoded, true_labels_str, vocab)

def save_preprocessed_dataset(dataset_name, X, true_z=None, true_w=None, true_labels_str=None, vocab=None, config=None):
    os.makedirs("preprocessed", exist_ok=True)
    save_path = f"preprocessed/{dataset_name}.npz"

    np.savez_compressed(
        save_path,
        X=X,
        true_z=np.array(true_z) if true_z is not None else np.array([]),
        true_w=np.array(true_w) if true_w is not None else np.array([]),
        true_labels_str=np.array(true_labels_str) if true_labels_str is not None else np.array([])
    )

    # Save Vocabulary if provided
    if vocab is not None:
        with open(f"preprocessed/{dataset_name}_vocab.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(vocab))

    # Save Configuration if provided
    if config is not None:
        with open(f"preprocessed/{dataset_name}_config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4)

    print(f"Dataset '{dataset_name}' saved to preprocessed/")

class ExperimentLogger:
    def __init__(self, exp_type, dataset_name, model_name, run_id, config_suffix="", base_dir="results"):
        self.exp_dir = os.path.join(base_dir, exp_type, dataset_name, model_name)

        if config_suffix:
            self.exp_dir = os.path.join(self.exp_dir, config_suffix)

        self.exp_dir = os.path.join(self.exp_dir, f"run_{run_id:02d}")
        os.makedirs(self.exp_dir, exist_ok=True)

    def save_run(self, history, model, config_dict):
        pd.DataFrame(history).to_csv(os.path.join(self.exp_dir, "metrics_trace.csv"), index=False)

        np.savez(os.path.join(self.exp_dir, "model_state.npz"),
                 z=getattr(model, 'row_partition', None),
                 w=getattr(model, 'col_partition', None),
                 phi=getattr(model, 'phi', None),
                 eta=getattr(model, 'eta', None))

        with open(os.path.join(self.exp_dir, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=4)