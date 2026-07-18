"""
MP-AEA alignment measurement for SeHGNN.

Measures alignment between SeHGNN's Transformer attention and
gradient-based meta-path importance scores.

SeHGNN differences from HAN:
1. Attention is a (N, H, M, M) self-attention matrix, not a (M, 1) vector.
   We extract per-meta-path importance as column-wise mean over heads and
   source meta-paths: alpha_m = mean_h mean_j beta[h, j, m].
2. Attention is PER-NODE (not shared across nodes like HAN's mean-pooled weights).
   We use per-node attention directly, then average over test nodes.
3. No edge-level attention within views — only parameter-free propagation.

Usage:
  python align_grad_attention_SeHGNN.py \\
      --model SeHGNN \\
      --dataset_path ../data/ACM \\
      --times 100 \\
      --save_path ./tmp/ex_at/sehgnn_acm_relation.pkl
"""

import argparse
import os
import gc
import time
import pickle
import numpy as np
import torch

from utils import str2bool


def getargs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='SeHGNN')
    parser.add_argument('--dataset_path', type=str, default='../data/ACM')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--explainer', type=str, default='GradExplainerMeta')
    parser.add_argument('--times', type=int, default=100)
    parser.add_argument('--save_path', type=str,
                        default='./tmp/ex_at/sehgnn_relation.pkl')
    parser.add_argument('--ensure_reproducibility', type=str2bool, default=True)
    parser.add_argument('--load_dataset', type=str2bool, default=True)
    parser.add_argument('--only_load_test_label_shuffle', type=str2bool, default=True)
    parser.add_argument('--explain_max_nodes', type=int, default=100)
    return parser.parse_args()


def set_seed(seed, ensure_reproducibility):
    import random
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if ensure_reproducibility:
        torch.backends.cudnn.benchmark = False


def train_model(model_name, dataset_name, device, is_load_dataset,
                only_load_test_label_shuffle):
    from datasets import load_dataset
    dataset = load_dataset(dataset_name, is_load_dataset=is_load_dataset,
                           only_load_test_label_shuffle=only_load_test_label_shuffle)
    from models import load_model
    model = load_model(model_name, dataset)
    model.config['summary_path'] = None
    model.to(device)

    print("Training model...")
    model.train()
    model.fit()
    print("Model training finished.")
    return model


def explain(model, explainer_name, device, max_nodes):
    from explainers import load_explainer
    explainer = load_explainer(explainer_name, model.__class__.__name__,
                               model.dataset.__class__.__name__)
    explainer.config['extract_neighbors'] = False
    explainer.to(device)
    print("Explaining model...")
    explainer.explain(model, max_nodes=max_nodes)
    print("Model explanation finished.")
    return explainer


def get_sehgnn_attention(model):
    """
    Extract per-meta-path attention from SeHGNN's Transformer.

    Returns: (N, M) array of per-node, per-meta-path attention weights.

    Method:
    1. Get the tensor that enters the Transformer (after propagation + MLP)
    2. Call Transformer.get_attention() to get beta (N, H, M, M)
    3. Column-wise mean averaged over heads → (N, M)
    4. Normalize
    """
    model.eval()
    with torch.no_grad():
        alpha = model.get_semantic_attention()  # (N, M)
    return alpha.detach().cpu().numpy()


def get_array(explainer, model):
    """
    Extract attention-importance pair for one run.

    Returns: [attention_array, explanation_array]
        attention_array: (M,) — mean attention per meta-path over explained nodes
        explanation_array: (M, num_nodes) — per-meta-path grad importance
    """
    # 1. Get per-node attention from Transformer
    alpha = get_sehgnn_attention(model)  # (N_total, M)

    # 2. Select explained nodes
    explanations = explainer.result
    node_ids = explanations.node_id
    alpha_selected = alpha[node_ids]  # (num_explained, M)
    attention_mean = alpha_selected.mean(axis=0)  # (M,)

    # 3. Get gradient-based meta-path importance
    num_nodes = len(node_ids)
    if num_nodes == 0:
        raise ValueError("No nodes to explain")
    num_meta_paths = len(explanations[0].node_mask)

    explanation_array = []
    for k in range(num_meta_paths):
        # For each meta-path k, collect node_mask[k] across all explanations
        mp_scores = np.array([
            [explanations[i].node_mask[k][j] for i in range(num_nodes)]
            for j in node_ids
        ]).mean(0)  # (num_nodes,)
        explanation_array.append(mp_scores)
    explanation_array = np.array(explanation_array)  # (M, num_nodes)

    return [attention_mean, explanation_array]


def save_result(record, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(record, f)


def show_alignment(record):
    """
    Compute MP-AEA: Kendall's tau and Spearman between
    attention weights and gradient-based importance per meta-path.
    """
    from scipy.stats import spearmanr, kendalltau

    attention = np.array([r[0] for r in record])       # (times, M)
    explanation = np.array([r[1] for r in record])      # (times, M, num_nodes)

    num_meta_paths = attention.shape[1]

    # Per-meta-path importance: mean grad score across nodes
    explanation_per_mp = np.array([
        explanation[:, i, :].mean(axis=1)
        for i in range(num_meta_paths)
    ])  # (M, times)

    # Normalize: fraction of total importance per meta-path
    explanation_sum = explanation_per_mp.sum(axis=0)  # (times,)
    for i in range(num_meta_paths):
        print(f"Meta-path {i}  "
              f"Kendall tau: {kendalltau(attention[:, i], explanation_per_mp[i] / explanation_sum)}  "
              f"Spearman: {spearmanr(attention[:, i], explanation_per_mp[i] / explanation_sum)}")


def main():
    args = getargs()
    record = []
    for t in range(args.times):
        set_seed(t, args.ensure_reproducibility)
        print(f"Running {t + 1}-th time / {args.times} times")
        model = train_model(args.model, args.dataset_path, args.device,
                            is_load_dataset=args.load_dataset,
                            only_load_test_label_shuffle=args.only_load_test_label_shuffle)
        print("gamma:", model.layer.semantic_fusion.gamma.item())
        explainer = explain(model, args.explainer, args.device,
                            max_nodes=args.explain_max_nodes)
        record.append(get_array(explainer, model))
        del explainer
        gc.collect()

        if (t + 1) % 10 == 0:
            print(f"Show alignment at {t + 1}-th time")
            show_alignment(record)

    save_result(record, args.save_path)


if __name__ == '__main__':
    main()