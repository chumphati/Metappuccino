##########################################################################################
# IMPORT

import argparse, csv, math, hashlib, re, os
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
from functools import lru_cache
from array import array
from confidence_score import parse_age
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg
import numpy as np


##########################################################################################
# FUNCTIONS

NLL_PREFIX = "nll_"
PPL_PREFIX = "ppl_"
DEFAULT_METRIC_PREFIX = PPL_PREFIX

MISSING_TOKENS = {"", "none", "null", "na", "n/a", "nan", "unk", "unknown", "not applicable", "not_applicable"}
IMPORTANT_FIELDS = ["disease", "treatment", "organ", "biopsy_site", "biopsy_type", "cell_type", "cell_line", "sex", "ethnicity", "instrument_platform", "library_strategy", "sequencing_source", "organ_uberon_code", "bs_uberon_code", "do_code", "response", "is_cancer", "treatment_time"]

def safe_float(x):
    s = str(x).strip() if x is not None else ""
    if not s or s.lower() in MISSING_TOKENS:
        return None
    try:
        return float(s)
    except ValueError:
        m = re.search(r"-?\d+(?:\.\d+)?", s)
        return float(m.group()) if m else None

def normalize_token(x):
    s = str(x).strip() if x is not None else ""
    return "" if s.lower() in MISSING_TOKENS else s

def bucket_nll(v):
    if v is None or math.isnan(v): return "missing", "missing"
    if 0 <= v <= 1:  return "green",  "confident"
    if 1 < v <= 2:   return "orange", "medium"
    if v > 2:        return "red",    "uncertain"
    return "missing", "missing"

def bucket_ppl(v):
    if v is None or math.isnan(v): return "missing", "missing"
    if 0 <= v <= 3:  return "green",  "confident"
    if 3 < v <= 6:   return "orange", "medium"
    if v > 6:        return "red",    "uncertain"
    return "missing", "missing"

def ensure_dir(p): p.mkdir(parents=True, exist_ok=True)

def slugify(text, max_len=80):
    text = re.sub(r"[^\w\-]+", "_", text)
    text = re.sub(r"_{2,}", "_", text).strip("_")
    if len(text) <= max_len:
        return text or "unnamed"
    h = hashlib.md5(text.encode()).hexdigest()[:8]
    return f"{text[:max_len-9]}_{h}"

def save_hist(values, title, outpath, xlabel="Value"):
    if not values: return
    vmin, vmax = min(values), max(values)
    bins = 50 if vmin == vmax else max(20, min(80, int( (vmax - vmin) / max(1e-6, (vmax - vmin)/50 ) )))
    plt.figure(figsize=(8, 5))
    plt.hist(values, bins=bins)
    plt.title(title); plt.xlabel(xlabel); plt.ylabel("Count")
    plt.tight_layout(); plt.savefig(outpath, dpi=150); plt.close()

def save_bar(labels, counts, title, outpath, rotation=45):
    if not labels: return
    plt.figure(figsize=(10, 6))
    plt.bar(labels, counts)
    plt.title(title); plt.ylabel("Count")
    plt.xticks(rotation=rotation, ha="right")
    plt.tight_layout(); plt.savefig(outpath, dpi=150); plt.close()

def save_stacked(bucket_counts, title, outpath, rotation=45):
    if not bucket_counts: return
    labels = list(bucket_counts.keys())
    g = [bucket_counts[k].get("green",   0) for k in labels]
    o = [bucket_counts[k].get("orange",  0) for k in labels]
    r = [bucket_counts[k].get("red",     0) for k in labels]
    m = [bucket_counts[k].get("missing", 0) for k in labels]
    plt.figure(figsize=(11, 7))
    plt.bar(labels, g)
    plt.bar(labels, o, bottom=g)
    br  = [a+b for a, b in zip(g, o)]
    plt.bar(labels, r, bottom=br)
    br2 = [a+b for a, b in zip(br, r)]
    plt.bar(labels, m, bottom=br2)
    plt.title(title); plt.ylabel("Count")
    plt.xticks(rotation=rotation, ha="right")
    plt.tight_layout(); plt.savefig(outpath, dpi=150); plt.close()

def numeric_hist(values, title, outpath, log=False, bins=50, xlabel="Value"):
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals: return
    plt.figure(figsize=(8, 5))
    plt.hist(vals, bins=bins)
    if log: plt.yscale("log")
    plt.title(title); plt.xlabel(xlabel); plt.ylabel("Count")
    plt.tight_layout(); plt.savefig(outpath, dpi=150); plt.close()

def metric_summary_boxplot(values_by_col, label_map, ylabel, out_png):
    cols = list(values_by_col.keys())
    data = [values_by_col[c] for c in cols]
    if not data: return
    plt.figure(figsize=(max(6, len(cols)*0.6), 6))
    plt.boxplot(data, labels=[label_map(c) for c in cols], vert=True, showmeans=True)
    plt.xticks(rotation=60, ha="right"); plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150); plt.close()

def metric_stats_bar(stats_summary, ylabel, out_png):
    if not stats_summary: return
    bases = list(stats_summary.keys())
    means = [stats_summary[b]["mean"] for b in bases]
    plt.figure(figsize=(max(6, len(bases)*0.6), 5))
    plt.bar(bases, means)
    plt.xticks(rotation=60, ha="right"); plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150); plt.close()

def combine_category_images(cat_slug, cat_dir):
    imgs, files = [], []
    for p in sorted(cat_dir.glob(f"{cat_slug}_*.png")):
        if not re.fullmatch(re.escape(cat_slug) + r"_(?:top\d+|nll|ppl)\.png", p.name):
            continue
        if p.name.endswith("_combined.png"):
            continue
        imgs.append(mpimg.imread(p))
        files.append(p)
    if not imgs:
        return

    fig, axs = plt.subplots(len(imgs), 1, figsize=(max(i.shape[1] for i in imgs)/100, 5*len(imgs)))
    if len(imgs) == 1:
        axs = [axs]
    for ax, img in zip(axs, imgs):
        ax.imshow(img); ax.axis("off")
    plt.tight_layout()
    out = cat_dir / f"{cat_slug}_combined.png"
    plt.savefig(out, dpi=150)
    plt.close()

    for p in files:
        try:
            p.unlink()
        except OSError:
            pass


CODE_COLUMNS = {"organ": ("organ_uberon_code", r"UBERON:\d+"), "biopsy_site": ("bs_uberon_code", r"UBERON:\d+"), "disease": ("do_code", r"DOID:\d+"), "cell_type": ("cl_code", r"CL:\d+"), "cell_line": ("cellosaurus_code", r"CVCL_[A-Z0-9]+"),}
CORE_FIELDS = ["organ", "disease", "biopsy_type", "sequencing_source", "age", "sex"]
UNKNOWN_VALUES = {"", "unknown", "unk", "missing", "nan", "none", "null", "na", "n/a", "unspecified", "not available", "not provided", "not reported"}
STATUS = ("Reported", "Unknown / empty", "Not applicable")
CODE_STATUS = ("All coded", "Partly coded", "No code", "Alignment unclear")
SCORES = ("1", "2", "3", "4", "5", "Unscored")


@lru_cache(maxsize=65536)
def value_status(value):
    terms = [term.strip().rstrip("*").strip().casefold() for term in value.split(";")]
    if any(term not in UNKNOWN_VALUES and term not in {"not applicable", "not_applicable"} for term in terms):
        return STATUS[0]
    if all(term in {"not applicable", "not_applicable"} for term in terms):
        return STATUS[2]
    return STATUS[1]


@lru_cache(maxsize=65536)
def code_status(value, codes, pattern):
    terms = value.split(";")
    identifiers = [term.strip() for term in codes.split(";")]
    if not any(re.fullmatch(pattern, code) for code in identifiers):
        return "No code"
    if len(terms) != len(identifiers):
        return "Alignment unclear"
    matched = [bool(re.fullmatch(pattern, code)) for term, code in zip(terms, identifiers) if value_status(term) == "Reported"]
    if matched and all(matched):
        return "All coded"
    return "Partly coded" if any(matched) else "No code"


def percentage_bars(counts, groups, colors, title, denominator, path):
    fields = list(counts)
    totals = np.array([sum(counts[field].values()) for field in fields])
    fig, ax = plt.subplots(figsize=(10, max(3.8, 0.35 * len(fields) + 2.4)))
    left = np.zeros(len(fields))
    for group, color in zip(groups, colors):
        values = np.array([counts[field][group] for field in fields]) * 100 / np.maximum(totals, 1)
        ax.barh(fields, values, left=left, label=group, color=color)
        for position, width in enumerate(values):
            if width >= 8:
                ax.text(left[position] + width / 2, position, f"{width:.0f}%", ha="center", va="center", fontsize=8)
        left += values
    ax.set_yticks(range(len(fields)), [f"{field}  (n={n:,})" for field, n in zip(fields, totals)])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(denominator)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=min(len(groups), 6), frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def save_core_coverage(coverage, high_confidence, fields, path):
    total = sum(coverage.values())
    levels = range(7)
    fig, ax = plt.subplots(figsize=(10, 5))
    for counts, offset, color, label in [(coverage, -0.2, "#438d91", "Reported"), (high_confidence, 0.2, "#315381", "Reported with score 4 or 5")]:
        bars = ax.bar([i + offset for i in levels], [100 * counts[i] / total for i in levels], width=0.39, color=color, label=label)
        ax.bar_label(bars, labels=[f"{counts[i]:,}" if counts[i] else "" for i in levels], fontsize=8, padding=2)
    ax.set(xticks=list(levels), xlabel="Number of selected fields per run", ylabel=f"Percentage of all {total:,} runs")
    ax.set_title("Joint coverage of six annotations\n" + ", ".join(fields), loc="left")
    ax.legend(frameon=False)
    ax.margins(y=0.18)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Build graphs from metadata inference")
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--topn", type=int, default=10)
    parser.add_argument("--core-fields", nargs=6, default=CORE_FIELDS)
    parser.add_argument("--base_path", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--nll", type=Path, help="Separate nll_inference.csv from step 4")
    parser.add_argument("--ppl", type=Path, help="Separate ppl_inference.csv from step 4")
    args = parser.parse_args()

    in_path  = Path(args.input)
    out_dir  = Path(args.outdir)
    for d in ("model_confidence", "categories", "stats"):
        ensure_dir(out_dir/d)

    with open(in_path, "r", encoding="utf-8") as fh:
        first_line = fh.readline()
    delimiter = "\t" if "\t" in first_line else ","

    with open(in_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        header = next(reader)
        metric_tables = []
        for path, prefix in ((args.nll, NLL_PREFIX), (args.ppl, PPL_PREFIX)):
            if path is None:
                continue
            with path.open(encoding="utf-8", newline="") as metric_file:
                metrics = csv.reader(metric_file)
                metric_header = next(metrics)
                key = metric_header.index("run_accession")
                columns = [i for i, name in enumerate(metric_header) if i != key and prefix + name not in header]
                if not columns:
                    continue
                header.extend(prefix + metric_header[i] for i in columns)
                by_run = {}
                for record in metrics:
                    run = record[key]
                    if run in by_run:
                        raise ValueError(f"{path}: duplicate accession {run}")
                    by_run[run] = [record[i] for i in columns]
                metric_tables.append(by_run)
        col2idx = {c: i for i, c in enumerate(header)}

        nll_cols = [c for c in header if c.startswith(NLL_PREFIX)]
        ppl_cols = [c for c in header if c.startswith(PPL_PREFIX)]
        base_cols = [c for c in header if not c.startswith(NLL_PREFIX) and not c.startswith(PPL_PREFIX)]

        score_fields = {c: c[5:-4] for c in header if c.startswith("conf_") and c.endswith("_1_5")}
        scored_input = "row_confidence_1_5" in col2idx
        if scored_input:
            if len(set(args.core_fields)) != 6 or any(field not in col2idx or "conf_"+field+"_1_5" not in col2idx for field in args.core_fields):
                parser.error("--core-fields must name six distinct annotations with confidence scores")
        annotations = [field for field in base_cols if field not in score_fields and field not in {"row_confidence_1_5", "confidence_flags", "run_accession", "study_accession"}]
        completeness = {field: Counter() for field in annotations}
        coding = {field: Counter() for field, (code, _) in CODE_COLUMNS.items() if field in col2idx and code in col2idx}
        confidence = {name: Counter() for name in score_fields.values()}
        if scored_input:
            confidence["Overall run"] = Counter()
        coverage, high_confidence = Counter(), Counter()
        scores_by_value = defaultdict(Counter)
        total = 0
        nll_values_by_col = defaultdict(lambda: array("d"))
        ppl_values_by_col = defaultdict(lambda: array("d"))
        bucket_counts_ppl = defaultdict(Counter)
        bucket_counts_nll = defaultdict(Counter)
        value_counts  = defaultdict(Counter)
        pair_counts   = Counter()
        numeric       = {"age": [], "base_count": []}

        for row in reader:
            for by_run in metric_tables:
                run = row[col2idx["run_accession"]]
                if run not in by_run:
                    raise ValueError(f"Missing inference metrics for {run}")
                row.extend(by_run[run])
            total += 1
            for field in annotations:
                value = row[col2idx[field]]
                completeness[field][value_status(value)] += 1
            for field in coding:
                value = row[col2idx[field]]
                if value_status(value) == "Reported":
                    column, pattern = CODE_COLUMNS[field]
                    coding[field][code_status(value, row[col2idx[column]], pattern)] += 1
            for column, name in score_fields.items():
                score = row[col2idx[column]]
                score = score if score in SCORES[:5] else "Unscored"
                confidence[name][score] += 1
                if name in IMPORTANT_FIELDS or name == "age":
                    value = row[col2idx[name]].strip() if name in col2idx else ""
                    if value_status(value) == "Reported":
                        scores_by_value[name][value, score] += 1
            if scored_input:
                score = row[col2idx["row_confidence_1_5"]]
                confidence["Overall run"][score if score in SCORES[:5] else "Unscored"] += 1
                reported = [f for f in args.core_fields if value_status(row[col2idx[f]]) == "Reported"]
                coverage[len(reported)] += 1
                high_confidence[sum(row[col2idx["conf_"+f+"_1_5"]] in {"4", "5"} for f in reported)] += 1

            for nc in nll_cols:
                v = safe_float(row[col2idx[nc]])
                if v is not None:
                    nll_values_by_col[nc].append(v)
            for pc in ppl_cols:
                v = safe_float(row[col2idx[pc]])
                if v is not None:
                    ppl_values_by_col[pc].append(v)

            for base in annotations:
                val = normalize_token(row[col2idx[base]])
                if value_status(val) == "Reported":
                    value_counts[base][val] += 1

                ppl_col = f"{PPL_PREFIX}{base}"
                if ppl_col in col2idx:
                    vp = safe_float(row[col2idx[ppl_col]])
                    b, _ = bucket_ppl(vp)
                    bucket_counts_ppl[base][b] += 1

                nll_col = f"{NLL_PREFIX}{base}"
                if nll_col in col2idx:
                    vn = safe_float(row[col2idx[nll_col]])
                    b, _ = bucket_nll(vn)
                    bucket_counts_nll[base][b] += 1

            d = normalize_token(row[col2idx.get("disease", -1)]) if "disease" in col2idx else ""
            t = normalize_token(row[col2idx.get("treatment", -1)]) if "treatment" in col2idx else ""
            if value_status(d) == value_status(t) == "Reported": pair_counts[f"{d}|{t}"] += 1
            if "age" in col2idx: numeric["age"].append(parse_age(row[col2idx["age"]]))
            if "base_count" in col2idx: numeric["base_count"].append(safe_float(row[col2idx["base_count"]]))

    if not total:
        raise ValueError("The input contains no runs")
    if completeness:
        percentage_bars(completeness, STATUS, ["#68aca2", "#c7cbd1", "#e5b277"], "Annotation completeness", "Percentage of all runs", out_dir/"annotation_completeness.png")
    if coding:
        percentage_bars(coding, CODE_STATUS, ["#79b8ac", "#eac17c", "#ced2da", "#b396bf"], "Ontology coverage among reported annotations", "Percentage of runs with an informative label in each field", out_dir/"ontology_coverage.png")
    if confidence:
        percentage_bars(confidence, SCORES, ["#d9887c", "#edb48d", "#edcf84", "#96c7b8", "#65a9a6", "#d6d8de"], "Biological confidence scores", "Percentage of all runs (heuristic score 1–5)", out_dir/"confidence_scores.png")
    if scored_input:
        save_core_coverage(coverage, high_confidence, args.core_fields, out_dir/"six_fields_together.png")

    dir_ent, dir_cat = out_dir/"model_confidence", out_dir/"categories"
    for nc, vals in nll_values_by_col.items():
        base = nc[len(NLL_PREFIX):]
        slug = slugify(base)
        save_hist(vals, f"NLL distribution: {base}", dir_ent/f"nll_{slug}.png", xlabel="NLL")

    for pc, vals in ppl_values_by_col.items():
        base = pc[len(PPL_PREFIX):]
        slug = slugify(base)
        save_hist(vals, f"PPL distribution: {base}", dir_ent/f"ppl_{slug}.png", xlabel="Perplexity")

    stats_nll = {col[len(NLL_PREFIX):]: {"mean": mean(values)} for col, values in nll_values_by_col.items()}
    stats_ppl = {col[len(PPL_PREFIX):]: {"mean": mean(values)} for col, values in ppl_values_by_col.items()}
    metric_summary_boxplot(nll_values_by_col, lambda c: c[len(NLL_PREFIX):], "NLL", out_dir/"stats"/"nll_summary.png")
    metric_summary_boxplot(ppl_values_by_col, lambda c: c[len(PPL_PREFIX):], "Perplexity", out_dir/"stats"/"ppl_summary.png")
    metric_stats_bar(stats_nll, "Mean NLL", out_dir/"stats"/"nll_stats_means.png")
    metric_stats_bar(stats_ppl, "Mean Perplexity", out_dir/"stats"/"ppl_stats_means.png")

    topn = max(5, args.topn)
    for base, cnt in bucket_counts_ppl.items():
        slug = slugify(base)
        save_bar(["confident","medium","uncertain","missing"], [cnt.get("green",0), cnt.get("orange",0), cnt.get("red",0),   cnt.get("missing",0)], f"Confidence levels (PPL): {base}", dir_cat/f"{slug}_ppl.png", rotation=0)

    for base, cnt in bucket_counts_nll.items():
        slug = slugify(base)
        save_bar(["confident","medium","uncertain","missing"], [cnt.get("green",0), cnt.get("orange",0), cnt.get("red",0),   cnt.get("missing",0)], f"Confidence levels (NLL): {base}", dir_cat/f"{slug}_nll.png", rotation=0)

    if scores_by_value:
        score_dir = out_dir / "value_confidence"
        score_dir.mkdir(exist_ok=True)
        for field, counts in scores_by_value.items():
            top_values = {val: Counter({score: counts[val, score] for score in SCORES}) for val, _ in value_counts[field].most_common(topn)}
            percentage_bars(top_values, SCORES, ["#d9887c", "#edb48d", "#edcf84", "#96c7b8", "#65a9a6", "#d6d8de"], f"Confidence of the most frequent {field} annotations", "Percentage of runs with each reported value", score_dir / f"{field}.png")

    for base, cnt in value_counts.items():
        items  = sorted(cnt.items(), key=lambda kv: kv[1], reverse=True)[:topn]
        labels = ["(empty)" if k=="" else k for k,_ in items]
        counts = [v for _, v in items]
        slug   = slugify(base)
        save_bar(labels, counts, f"Top {topn} values: {base}", dir_cat/f"{slug}_top{topn}.png")

    if numeric["age"]:
        numeric_hist(numeric["age"], "Age distribution", dir_cat/"age_hist.png", bins=40, xlabel="Age (years)")
    if numeric["base_count"]:
        numeric_hist(numeric["base_count"], "base_count distribution", dir_cat/"base_count_hist_lin.png", bins=60, xlabel="base_count")
        numeric_hist(numeric["base_count"], "base_count distribution (log Y)", dir_cat/"base_count_hist_log.png", log=True, bins=60, xlabel="base_count")

    if pair_counts:
        items  = sorted(pair_counts.items(), key=lambda kv: kv[1], reverse=True)[:topn]
        labels = ["(empty)" if k=="" else k.replace("|"," | ") for k,_ in items]
        counts = [v for _, v in items]
        save_bar(labels, counts, f"Top {topn} disease|treatment pairs", dir_cat/"disease_treatment_pairs_top{topn}.png")

    for base in annotations:
        combine_category_images(slugify(base), dir_cat)


##########################################################################################
# MAIN

if __name__ == "__main__":
    main()
