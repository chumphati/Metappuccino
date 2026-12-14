#!/usr/bin/env python3
import json
import math
import os
import random
import re
import time
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.cluster import MiniBatchKMeans
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

#choose input and output paths
OUTPUT_DIR = "sra_splits"
POOL_TSV_PATH = "sra_metadata.tsv"
EMBEDDING_DIR = os.path.join(OUTPUT_DIR, "embeddings")
MODEL_PATH = "/store/EQUIPES/SSFA/MEMBERS/fiona.hak/models/Mistral-7B-Instruct-v0.3"

#set split sizes
N_TRAIN = 3000
N_VAL = 500
N_POP = 0
N_ID = 0
N_OOD = 0
MAX_RUNS_PER_STUDY = 1
PAGE_SIZE = 0
SEED = 42

#configure embedding batches
RESUME_POOL_EMBEDDINGS = False
REUSE_POOL = False
MAX_TOKENS = 2000
BATCH_SIZE = 10
DEVICE = "auto"

#choose minibatch or kmeans
CLUSTER_IMPL = "minibatch"
PCA_DIM = 64
MAX_CLUSTERS = 128
MINIBATCH_SIZE = 2048
MINIBATCH_ITERATIONS = 30
KMEANS_INIT = "k-means++"
KMEANS_ITERATIONS = 300
KMEANS_STARTS = 10

#adjust sampling within clusters
TRAIN_CENTER_FRAC = 0.8
VAL_CENTER_FRAC = 0.35
POP_CENTER_FRAC = 0.45
ID_TOPK = 8
ID_PER_TRAIN_CAP = 3
OOD_ALPHA = 0.3


#prepare run summaries
def read_and_clean_pool_tsv(path, max_runs_per_study, page_size):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    runs = pd.read_csv(path, sep="\t", dtype=str, quoting=3, on_bad_lines="skip")
    column_names = {column.lower(): column for column in runs.columns}
    run_column = column_names.get("run_accession") or column_names.get("run") or runs.columns[0]
    runs = runs.rename(columns={run_column: "run_accession"})
    if page_size and page_size > 0:
        runs = runs.head(page_size).copy()
    runs = runs.fillna("")

    #clean metadata values
    def clean_cell(value):
        text = str(value)
        text = re.sub("\\b(TAG|VALUE|SAMPLE ATTRIBUTE|SCIENTIFIC NAME|SAMPLE NAME|EXTERNAL ID|PRIMARY ID|External Id|DESCRIPTION|STUDY|LINK|URL|ATTRIBUTE|ENA FIRST PUBLIC|ENA LAST UPDATE|ENA last update|ENA first public|ArrayExpress|LABEL|XREF|SAMPLE)\\b", " ", text, flags=re.IGNORECASE)
        text = re.sub("\\b[A-Z_,-]+\\b", " ", text)
        text = re.sub("\\b\\d{4}\\s\\d{2}\\s\\d{2}\\b", " ", text)
        text = re.sub("[^\\w\\s]", " ", text)
        text = re.sub("\\s+", " ", text).strip()
        return text

    #clean each column
    for column in runs.columns:
        runs[column] = runs[column].apply(clean_cell)
    summary_columns = [column for column in runs.columns if column.lower() != "run_accession"]
    runs["summary"] = runs[summary_columns].apply(lambda row: " ".join([value for value in row.tolist() if value]).strip(), axis=1)
    runs = runs[runs["summary"].str.len() > 0].copy()
    if "study_accession" not in runs.columns:
        #find study column
        for candidate_column in ["study", "project", "study_id", "bioproject", "prj", "prjid"]:
            if candidate_column in runs.columns:
                runs = runs.rename(columns={candidate_column: "study_accession"})
                break
    if "study_accession" in runs.columns and max_runs_per_study > 0:
        runs["_r"] = np.random.permutation(len(runs))
        runs = runs.sort_values(["study_accession", "_r"]).groupby("study_accession", as_index=False).head(max_runs_per_study).drop(columns=["_r"])
    return runs[["run_accession", "summary"]].reset_index(drop=True)


#encode summaries in batches
def encode_summaries(summaries):
    local_model = os.path.isdir(MODEL_PATH) or os.path.isfile(os.path.join(MODEL_PATH, "config.json"))
    if local_model:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    use_cuda = torch.cuda.is_available() and DEVICE in ("auto", "cuda")
    device = "cuda" if use_cuda else "cpu"
    model_dtype = torch.float16 if use_cuda else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True, trust_remote_code=True, local_files_only=local_model)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True, low_cpu_mem_usage=True, local_files_only=local_model, torch_dtype=model_dtype, attn_implementation="eager")
    model = model.to(device)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
        model.config.output_hidden_states = False
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass

    batches = []
    lengths = [len(tokenizer.tokenize(summary[:4096])) for summary in summaries]
    order = np.argsort(lengths)
    total = len(order)
    processed = 0
    start_time = time.time()
    model_core = getattr(model, "model", model)
    with torch.inference_mode():
        #encode one batch
        for batch_start in range(0, total, BATCH_SIZE):
            batch_rows = order[batch_start : batch_start + BATCH_SIZE]
            batch = [summaries[row_index] for row_index in batch_rows]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(device)
            output = model_core(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False, output_hidden_states=False, return_dict=True)
            hidden_states = output.last_hidden_state
            token_mask = inputs["attention_mask"].unsqueeze(-1)
            token_sum = (hidden_states * token_mask).sum(dim=1)
            token_count = token_mask.sum(dim=1).clamp(min=1)
            batch_embeddings = token_sum / token_count
            batch_embeddings = torch.nn.functional.normalize(batch_embeddings, dim=-1)
            batches.append(batch_embeddings.detach().float().cpu().numpy())
            processed += len(batch)
            if processed == total or processed % 1000 == 0:
                elapsed = time.time() - start_time
                runs_per_second = processed / max(elapsed, 1e-06)
                seconds_left = (total - processed) / max(runs_per_second, 1e-06)
                print("[emb] %s/%s (%.1f%%) ~%.1f it/s ETA %.1f min" % (processed, total, processed / total * 100, runs_per_second, seconds_left / 60), flush=True)
            if device == "cuda" and batch_start // BATCH_SIZE % 8 == 0:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
    embeddings = np.concatenate(batches, 0) if batches else np.zeros((0, 1), dtype=np.float32)
    #restore input run order
    embeddings = embeddings[np.argsort(order)]
    return np.nan_to_num(embeddings, copy=False, nan=0.0, posinf=0.0).astype(np.float32)


#cluster projected embeddings
def cluster_assign(projected_embeddings, cluster_count):
    if CLUSTER_IMPL == "minibatch":
        clustering = MiniBatchKMeans(n_clusters=cluster_count, batch_size=MINIBATCH_SIZE, max_iter=MINIBATCH_ITERATIONS, n_init="auto", random_state=42, verbose=0).fit(projected_embeddings)
    elif CLUSTER_IMPL == "kmeans":
        clustering = KMeans(n_clusters=cluster_count, random_state=42, n_init=KMEANS_STARTS, max_iter=KMEANS_ITERATIONS, init=KMEANS_INIT).fit(projected_embeddings)
    else:
        raise ValueError("Choose minibatch or kmeans for CLUSTER_IMPL")
    return (clustering.labels_.astype(int), clustering.cluster_centers_.astype(np.float32))


#measure cosine similarity
def cosine(vectors, reference):
    if reference.ndim == 1:
        reference = reference[None, :]
    vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-09)
    reference = reference / (np.linalg.norm(reference, axis=1, keepdims=True) + 1e-09)
    return (vectors * reference).sum(axis=1)


#rank scores for auc
def mann_whitney_auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    positive_rows = labels == 1
    positive_count = positive_rows.sum()
    negative_count = len(scores) - positive_count
    if positive_count == 0 or negative_count == 0:
        return float("nan")
    return float((ranks[positive_rows].sum() - positive_count * (positive_count + 1) / 2) / (positive_count * negative_count))


#allocate cluster quotas
def proportional_quota(cluster_sizes, target):
    if target <= 0:
        return np.zeros_like(cluster_sizes, int)
    total = cluster_sizes.sum()
    if total == 0:
        return np.zeros_like(cluster_sizes, int)
    exact_quotas = cluster_sizes * (float(target) / float(total))
    quotas = np.floor(exact_quotas).astype(int)
    leftover = target - quotas.sum()
    order = np.argsort(exact_quotas - quotas)[::-1]
    #distribute remaining places
    for position in range(max(0, leftover)):
        quotas[order[position]] += 1
    return quotas


#select training runs
def pick_train_mixed(projected_embeddings, labels, centers, target, seed, center_frac=0.8):
    cluster_count = int(labels.max()) + 1
    cluster_rows = [np.where(labels == cluster_id)[0] for cluster_id in range(cluster_count)]
    sizes = np.array([len(rows) for rows in cluster_rows], int)
    quotas = proportional_quota(sizes, min(target, sizes.sum()))
    selected_rows = []
    #sample each cluster
    for cluster_id in range(cluster_count):
        candidates = cluster_rows[cluster_id]
        if quotas[cluster_id] <= 0 or len(candidates) == 0:
            continue
        vectors = projected_embeddings[candidates]
        center = centers[cluster_id]
        distances = np.linalg.norm(vectors - center, axis=1)
        selected_count = quotas[cluster_id]
        center_count = int(math.ceil(center_frac * selected_count))
        edge_count = max(0, selected_count - center_count)
        order = np.argsort(distances)
        near = [candidates[row_index] for row_index in order[:center_count]]
        far = [candidates[row_index] for row_index in order[::-1][:edge_count]]
        selected_rows += near + far
    if len(selected_rows) < target:
        already_chosen = set(selected_rows)
        remaining_rows = [row_index for row_index in range(len(projected_embeddings)) if row_index not in already_chosen]
        generator = np.random.default_rng(seed)
        selected_rows += generator.choice(remaining_rows, size=min(target - len(selected_rows), len(remaining_rows)), replace=False).tolist()
    return selected_rows[:target]


#select similar runs
def build_id_from_train_topk(embeddings, pool_rows, train_rows, n_id, topk=8, per_train_cap=3):
    if n_id <= 0 or len(pool_rows) == 0 or len(train_rows) == 0:
        return []
    pool_vectors = embeddings[pool_rows]
    train_vectors = embeddings[train_rows]
    pool_vectors = pool_vectors / (np.linalg.norm(pool_vectors, axis=1, keepdims=True) + 1e-09)
    train_vectors = train_vectors / (np.linalg.norm(train_vectors, axis=1, keepdims=True) + 1e-09)
    best_match = {}
    best_scores = np.zeros(len(pool_rows), dtype=np.float32)
    #compare each training run
    for train_vector in train_vectors:
        scores = np.dot(pool_vectors, train_vector)
        best_scores = np.maximum(best_scores, scores)
        ranked_rows = np.argsort(-scores, kind="stable")
        neighbors = ranked_rows[:topk]

        #keep the closest runs
        for position in neighbors[:per_train_cap]:
            run_row = pool_rows[position]
            score = scores[position]
            if run_row not in best_match or score > best_match[run_row]:
                best_match[run_row] = score

    chosen = sorted(best_match, key=best_match.get, reverse=True)[:n_id]
    if len(chosen) < n_id:
        used = set(chosen)
        #fill remaining places
        for position in np.argsort(-best_scores):
            run_row = pool_rows[position]
            if run_row not in used:
                chosen.append(run_row)
                used.add(run_row)
            if len(chosen) == n_id:
                break
    return chosen


#sample around cluster centers
def sample_by_cluster_distance(projected_embeddings, labels, centers, remaining, target, seed, near_frac):
    if target <= 0 or len(remaining) == 0:
        return []
    remaining_labels = labels[remaining]
    cluster_ids, counts = np.unique(remaining_labels, return_counts=True)
    quotas = proportional_quota(counts, min(target, len(remaining)))
    generator = np.random.default_rng(seed + 777)
    selected_rows = []
    #sample each cluster
    for cluster_id, quota in zip(cluster_ids, quotas):
        candidates = [row_index for row_index in remaining if labels[row_index] == cluster_id]
        if quota <= 0 or not candidates:
            continue
        vectors = projected_embeddings[candidates]
        center = centers[cluster_id]
        distances = np.linalg.norm(vectors - center, axis=1)
        order = np.argsort(distances)
        take_near = int(round(quota * near_frac))
        take_far = max(0, quota - take_near)
        near = [candidates[position] for position in order[:take_near]]
        far = [candidates[position] for position in order[::-1][:take_far]]
        cluster_selection = near + [row for row in far if row not in near]
        if len(cluster_selection) < quota:
            rest = [row for row in candidates if row not in cluster_selection]
            extra_count = min(quota - len(cluster_selection), len(rest))
            extra = generator.choice(rest, size=extra_count, replace=False)
            cluster_selection.extend(extra.tolist())
        selected_rows += cluster_selection[:quota]
    if len(selected_rows) < target:
        rest = [row_index for row_index in remaining if row_index not in set(selected_rows)]
        selected_rows += generator.choice(rest, size=min(target - len(selected_rows), len(rest)), replace=False).tolist()
    return selected_rows[:target]


#select distant runs
def build_ood_from_train(embeddings, pool_rows, train_rows, n_ood, alpha=0.3):
    if n_ood <= 0 or len(pool_rows) == 0 or len(train_rows) == 0:
        return []
    pool_vectors = embeddings[pool_rows]
    train_vectors = embeddings[train_rows]
    pool_vectors = pool_vectors / (np.linalg.norm(pool_vectors, axis=1, keepdims=True) + 1e-09)
    train_vectors = train_vectors / (np.linalg.norm(train_vectors, axis=1, keepdims=True) + 1e-09)
    best_scores = np.zeros(pool_vectors.shape[0], dtype=np.float32)
    #compare training batches
    for start in range(0, train_vectors.shape[0], 256):
        similarities = pool_vectors @ train_vectors[start : start + 256].T
        best_scores = np.maximum(best_scores, similarities.max(axis=1))
    pool_center = embeddings.mean(axis=0, keepdims=True)
    pool_center = pool_center / (np.linalg.norm(pool_center) + 1e-09)
    to_center = (pool_vectors @ pool_center.T).ravel()
    score = alpha * best_scores + (1.0 - alpha) * to_center
    order = np.argsort(score)
    selected_count = min(n_ood, len(order))
    return [pool_rows[row_index] for row_index in order[:selected_count]]


#compare split similarities
def auc_center_two_sets(embeddings, first_rows, second_rows):
    if len(first_rows) == 0 or len(second_rows) == 0:
        return float("nan")
    first_vectors = embeddings[first_rows]
    second_vectors = embeddings[second_rows]
    centroid = np.vstack([first_vectors, second_vectors]).mean(axis=0, keepdims=True)
    first_scores = cosine(first_vectors, centroid[0])
    second_scores = cosine(second_vectors, centroid[0])
    scores = np.concatenate([first_scores, second_scores], 0)
    labels = np.concatenate([np.ones(len(first_scores)), np.zeros(len(second_scores))], 0)
    return mann_whitney_auc(scores, labels)


#sample rows for plotting
def subsample(row_indices, limit):
    if len(row_indices) <= limit:
        return list(row_indices)
    return list(np.random.default_rng(42).choice(row_indices, size=limit, replace=False))


#plot split diagnostics
def overlay_plots(base_path, embeddings, split_rows, title):
    try:
        take_pool = subsample(range(len(embeddings)), 20000)
        plot_pca = PCA(n_components=2, random_state=42)
        pool_coordinates = plot_pca.fit_transform(embeddings[take_pool])
        figure = plt.figure(figsize=(11, 8))
        plt.hexbin(pool_coordinates[:, 0], pool_coordinates[:, 1], gridsize=80, bins="log")
        #overlay split points
        for name, marker, point_size in [("train", "o", 20), ("val", "s", 18), ("id", "^", 18), ("ood", "x", 22), ("pop", ".", 12)]:
            if split_rows.get(name):
                selected_rows = subsample(split_rows[name], 1800 if name == "train" else 900)
                split_coordinates = plot_pca.transform(embeddings[selected_rows])
                plt.scatter(split_coordinates[:, 0], split_coordinates[:, 1], marker=marker, alpha=0.9, label=name, s=point_size)
        plt.title("Pool density + selections — " + title)
        plt.legend()
        output_path = os.path.join(base_path, "overlay_pool_vs_splits.png")
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        print("Wrote plot:", output_path, flush=True)
    except Exception as error:
        print("Overlay plot skipped:", error, flush=True)
    try:
        groups = [("train", "#1f77b4"), ("val", "#ff7f0e"), ("id", "#2ca02c"), ("ood", "#d62728"), ("pop", "#9467bd")]
        proxies = []
        plot_pca = PCA(n_components=2, random_state=42)
        pool_take = subsample(range(len(embeddings)), 20000)
        pool_coordinates = plot_pca.fit_transform(embeddings[pool_take])
        xmin, xmax = (pool_coordinates[:, 0].min(), pool_coordinates[:, 0].max())
        ymin, ymax = (pool_coordinates[:, 1].min(), pool_coordinates[:, 1].max())
        grid_x, grid_y = np.meshgrid(np.linspace(xmin, xmax, 200), np.linspace(ymin, ymax, 200))
        grid = np.c_[grid_x.ravel(), grid_y.ravel()]
        figure = plt.figure(figsize=(11, 8))
        plt.hexbin(pool_coordinates[:, 0], pool_coordinates[:, 1], gridsize=80, bins="log", cmap="Greys")
        #draw split contours
        for name, color in groups:
            split_indices = split_rows.get(name, [])
            if not split_indices:
                continue
            selected_rows = subsample(split_indices, 3000 if name == "train" else 2000)
            coordinates = plot_pca.transform(embeddings[selected_rows])
            kde = KernelDensity(bandwidth=0.4, kernel="gaussian").fit(coordinates)
            log_density = kde.score_samples(grid).reshape(grid_x.shape)
            plt.contour(grid_x, grid_y, log_density, levels=5, colors=[color], linewidths=1.2)
            proxies.append(Line2D([0], [0], color=color, lw=2, label=name))
        if proxies:
            plt.legend(handles=proxies, loc="upper right")
        plt.title("KDE contours by split — " + title)
        output_path = os.path.join(base_path, "diagnostics_kde.png")
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        print("Wrote plot:", output_path, flush=True)
    except Exception as error:
        print("KDE plot skipped:", error, flush=True)
    try:
        plot_pca = PCA(n_components=2, random_state=42)
        all_rows = []
        tags = []
        #collect split samples
        for name, cap in [("train", 1500), ("val", 1000), ("id", 1000), ("ood", 1000), ("pop", 1000)]:
            selected_rows = subsample(split_rows.get(name, []), cap)
            all_rows += selected_rows
            tags += [name] * len(selected_rows)
        if len(all_rows) >= 10:
            coordinates = plot_pca.fit_transform(embeddings[all_rows])
            split_names = np.array(tags)
            figure = plt.figure(figsize=(10, 8))
            palette = {"train": "#1f77b4", "val": "#ff7f0e", "id": "#2ca02c", "ood": "#d62728", "pop": "#9467bd"}
            #draw cluster hulls
            for name in ["train", "val", "id", "ood", "pop"]:
                group_rows = np.where(split_names == name)[0]
                if len(group_rows) < 3:
                    continue
                points = coordinates[group_rows]
                try:
                    hull = ConvexHull(points)
                    polygon = points[hull.vertices]
                    plt.fill(polygon[:, 0], polygon[:, 1], alpha=0.08, color=palette[name], label=name + " hull")
                except Exception:
                    pass
                plt.scatter(points[:, 0], points[:, 1], s=8, alpha=0.6, color=palette[name], label=name)
            plt.title("Convex hulls (PCA-2D) — " + title)
            plt.legend(markerscale=2, fontsize=9)
            output_path = os.path.join(base_path, "diagnostics_hulls.png")
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close(figure)
            print("Wrote plot:", output_path, flush=True)
    except Exception as error:
        print("Hulls plot skipped:", error, flush=True)
    try:
        if len(split_rows.get("train", [])) >= 5:
            centroid = embeddings[split_rows["train"]].mean(axis=0, keepdims=True)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-09)
            figure = plt.figure(figsize=(10, 6))
            #plot similarity densities
            for name, color in [("train", "#1f77b4"), ("id", "#2ca02c"), ("val", "#ff7f0e"), ("pop", "#9467bd"), ("ood", "#d62728")]:
                split_indices = split_rows.get(name, [])
                if not split_indices:
                    continue
                similarities = embeddings[split_indices] / (np.linalg.norm(embeddings[split_indices], axis=1, keepdims=True) + 1e-09) @ centroid.T
                similarities = similarities.ravel()
                density, edges = np.histogram(similarities, bins=50, range=(-0.2, 1.0), density=True)
                bin_centers = (edges[:-1] + edges[1:]) / 2
                plt.plot(bin_centers, density, label=name, linewidth=2)
            plt.xlabel("cosine to train centroid")
            plt.ylabel("density")
            plt.title("Distance-to-train-centroid distributions — " + title)
            plt.legend()
            output_path = os.path.join(base_path, "diagnostics_distance_curves.png")
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close(figure)
            print("Wrote plot:", output_path, flush=True)
    except Exception as error:
        print("Distance plot skipped:", error, flush=True)


#build splits and diagnostics
def main():
    random.seed(42)
    np.random.seed(42)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(EMBEDDING_DIR, exist_ok=True)
    embedding_path = os.path.join(EMBEDDING_DIR, "pool_embeddings.npy")
    ids_path = os.path.join(EMBEDDING_DIR, "pool_ids.json")
    labels_path = os.path.join(EMBEDDING_DIR, "pool_labels.npy")
    centers_path = os.path.join(EMBEDDING_DIR, "cluster_centers.npy")
    metadata_path = os.path.join(OUTPUT_DIR, "split_meta.json")
    used_summaries_path = os.path.join(OUTPUT_DIR, "pool_used_for_embeddings.tsv")
    need_build = True
    if REUSE_POOL and os.path.exists(metadata_path):
        try:
            with open(metadata_path) as input_file:
                metadata = json.load(input_file)
            if all(os.path.exists(metadata["paths"][name]) for name in ["train", "val", "id", "ood", "pop"]):
                need_build = False
                print("Found existing splits; recomputing diagnostics only", flush=True)
        except Exception:
            need_build = True
    if need_build:
        print("Loading and cleaning pool...", flush=True)
        runs = read_and_clean_pool_tsv(POOL_TSV_PATH, MAX_RUNS_PER_STUDY, PAGE_SIZE)
        print("Pool rows after cleaning:", len(runs), flush=True)
        run_ids = runs["run_accession"].tolist()
        summaries = runs["summary"].tolist()
        snapshot_path = os.path.join(OUTPUT_DIR, "summaries_for_embedding.tsv")
        runs.to_csv(snapshot_path, sep="\t", index=False)
        print("Wrote summaries snapshot:", snapshot_path, flush=True)
        need_encode = True
        if RESUME_POOL_EMBEDDINGS and os.path.exists(embedding_path) and os.path.exists(ids_path):
            try:
                cached_embeddings = np.load(embedding_path, mmap_mode="r")
                with open(ids_path) as input_file:
                    cached_ids = json.load(input_file)
                if len(cached_embeddings) == len(run_ids) and cached_ids == run_ids:
                    need_encode = False
                    print("Resuming embeddings from disk", flush=True)
            except Exception:
                need_encode = True
        if need_encode:
            print("Building embedder...", flush=True)
            embeddings = encode_summaries(summaries)
            np.save(embedding_path, embeddings)
            with open(ids_path, "w") as output_file:
                json.dump(run_ids, output_file)
            print("Wrote embeddings:", embedding_path, flush=True)
        embeddings = np.load(embedding_path).astype(np.float32)
        with open(ids_path) as input_file:
            run_ids = json.load(input_file)
        embeddings = np.nan_to_num(embeddings, copy=False, nan=0.0, posinf=0.0)
        norms = np.linalg.norm(embeddings, axis=1)
        valid_rows = np.isfinite(embeddings).all(axis=1) & (norms > 1e-12)
        print("[emb] kept=%s, dropped=%s" % (valid_rows.sum(), (~valid_rows).sum()), flush=True)
        embeddings = embeddings[valid_rows]
        runs = runs.loc[valid_rows].reset_index(drop=True)
        run_ids = runs["run_accession"].tolist()
        runs.to_csv(used_summaries_path, sep="\t", index=False)
        print("Wrote summaries used for embeddings:", used_summaries_path, flush=True)
        print("PCA reduction...", flush=True)
        projected_embeddings = embeddings
        if 0 < PCA_DIM < embeddings.shape[1]:
            pca = PCA(n_components=PCA_DIM, random_state=42)
            projected_embeddings = pca.fit_transform(embeddings).astype(np.float32)
        cluster_count = max(2, int(math.sqrt(len(projected_embeddings))))
        if MAX_CLUSTERS > 0:
            cluster_count = min(MAX_CLUSTERS, cluster_count)
        print("Clustering with k=%s..." % (cluster_count,), flush=True)
        labels, centers = cluster_assign(projected_embeddings, cluster_count)
        np.save(labels_path, labels)
        np.save(centers_path, centers)
        print("Selecting TRAIN (center + periphery per cluster)...", flush=True)
        train_rows = pick_train_mixed(projected_embeddings, labels, centers, N_TRAIN, SEED, center_frac=TRAIN_CENTER_FRAC)
        taken = set(train_rows)
        remaining = [row_index for row_index in range(len(run_ids)) if row_index not in taken]
        print("Selecting VAL (same clusters, slightly more peripheral)...", flush=True)
        validation_rows = sample_by_cluster_distance(projected_embeddings, labels, centers, remaining, N_VAL, SEED, near_frac=VAL_CENTER_FRAC)
        taken.update(validation_rows)
        remaining = [row_index for row_index in range(len(run_ids)) if row_index not in taken]
        print("Selecting ID (nearest to train, deduplicated)...", flush=True)
        id_rows = build_id_from_train_topk(embeddings, remaining, train_rows, N_ID, topk=ID_TOPK, per_train_cap=ID_PER_TRAIN_CAP)
        taken.update(id_rows)
        remaining = [row_index for row_index in range(len(run_ids)) if row_index not in taken]
        print("Selecting OOD (far from train and anti-central)...", flush=True)
        ood_rows = build_ood_from_train(embeddings, remaining, train_rows, N_OOD, alpha=OOD_ALPHA)
        taken.update(ood_rows)
        remaining = [row_index for row_index in range(len(run_ids)) if row_index not in taken]
        print("Selecting POP (cluster-proportional with mild center bias)...", flush=True)
        population_rows = sample_by_cluster_distance(projected_embeddings, labels, centers, remaining, N_POP, SEED + 2024, near_frac=POP_CENTER_FRAC)
        split_rows = {"train": train_rows, "val": validation_rows, "id": id_rows, "ood": ood_rows, "pop": population_rows}
        split_table = runs.assign(cluster=labels)
        split_paths = {}
        #write split tables
        for split_name, rows in split_rows.items():
            path = os.path.join(OUTPUT_DIR, split_name + ".tsv")
            split_table.iloc[rows].to_csv(path, sep="\t", index=False)
            split_paths[split_name] = path
            print("Wrote:", path, flush=True)
        metadata = {
            "pool_size": int(len(projected_embeddings)),
            "k": int(cluster_count),
            "impl": CLUSTER_IMPL,
            "pca_dim": int(PCA_DIM),
            "params": {"train_center_frac": float(TRAIN_CENTER_FRAC), "val_center_frac": float(VAL_CENTER_FRAC), "pop_center_frac": float(POP_CENTER_FRAC), "id_topk": int(ID_TOPK), "id_per_train_cap": int(ID_PER_TRAIN_CAP), "ood_alpha": float(OOD_ALPHA)},
            "paths": {**split_paths, "embeddings": embedding_path, "ids": ids_path, "labels": labels_path, "centers": centers_path, "pool_used": used_summaries_path},
        }
        with open(metadata_path, "w") as output_file:
            json.dump(metadata, output_file, indent=2)
        print("Wrote meta:", metadata_path, flush=True)
    with open(metadata_path) as input_file:
        metadata = json.load(input_file)
    embeddings = np.load(metadata["paths"]["embeddings"]).astype(np.float32)
    embeddings = np.nan_to_num(embeddings, copy=False, nan=0.0, posinf=0.0)
    with open(metadata["paths"]["ids"]) as input_file:
        all_ids = json.load(input_file)
    labels = np.load(metadata["paths"]["labels"]).astype(int) if os.path.exists(metadata["paths"]["labels"]) else np.zeros(len(embeddings), int)
    row_by_id = {run_id: row for row, run_id in enumerate(all_ids)}
    split_rows = {}
    #load saved splits
    for name in ["train", "val", "id", "ood", "pop"]:
        table = pd.read_csv(metadata["paths"][name], sep="\t", dtype={"run_accession": str, "summary": str, "cluster": int})
        split_rows[name] = [row_by_id[run_id] for run_id in table["run_accession"] if run_id in row_by_id]

    aucs = {}
    #compare train with splits
    for name in ["val", "pop", "id", "ood"]:
        aucs["train_vs_" + name] = auc_center_two_sets(embeddings, split_rows["train"], split_rows[name])
    print("AUCs:", flush=True)
    #print split scores
    for split_name, value in aucs.items():
        print("- %s: %.4f" % (split_name, value), flush=True)
    title = "T/V=%.3f  T/POP=%.3f  T/ID=%.3f  T/OOD=%.3f" % (aucs["train_vs_val"], aucs["train_vs_pop"], aucs["train_vs_id"], aucs["train_vs_ood"])
    overlay_plots(os.path.dirname(metadata["paths"]["train"]), embeddings, split_rows, title)
    try:
        silhouette_rows = embeddings
        if len(labels) != len(embeddings):
            valid_rows = np.isfinite(embeddings).all(axis=1) & (np.linalg.norm(embeddings, axis=1) > 1e-12)
            silhouette_rows = embeddings[valid_rows]
        silhouette = float(silhouette_score(silhouette_rows, labels, metric="cosine"))
    except Exception:
        silhouette = float("nan")
    diagnostics = {"aucs": aucs, "silhouette_cosine": silhouette, "paths": metadata["paths"], "params": metadata.get("params", {})}
    diagnostics_path = os.path.join(os.path.dirname(metadata["paths"]["train"]), "diagnostics.json")
    with open(diagnostics_path, "w") as output_file:
        json.dump(diagnostics, output_file, indent=2)
    print("Wrote diagnostics.json", flush=True)
    print("Done", flush=True)


if __name__ == "__main__":
    main()
