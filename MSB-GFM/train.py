import os
import numpy as np
import argparse
import torch
import random
import time
from collections import defaultdict
import networkx as nx
from gensim.models import Word2Vec

from utils import load_humloc, load_pcg, load_blogcatalog, load_ppi
from utils import graph_process, create_split, build_mask, set_seed, get_metrics
from model import MSB_GFM


def dgl_to_nx(graph):
    g_nx = nx.Graph()
    src, dst = graph.edges()
    edges = list(zip(src.cpu().numpy(), dst.cpu().numpy()))
    g_nx.add_edges_from(edges)
    num_nodes = graph.num_nodes()
    for node in range(num_nodes):
        if node not in g_nx:
            g_nx.add_node(node)
    return g_nx


def random_walk(start_node, nx_graph, walk_length=10):
    walk = [start_node]
    current = start_node
    for _ in range(walk_length - 1):
        neighbors = list(nx_graph.neighbors(current))
        if not neighbors:
            break
        next_node = random.choice(neighbors)
        walk.append(next_node)
        current = next_node
    return [str(node) for node in walk]


def generate_walks(nx_graph, num_walks=20, walk_length=10):
    walks = []
    nodes = list(nx_graph.nodes())
    for _ in range(num_walks):
        random.shuffle(nodes)
        for node in nodes:
            try:
                walk = random_walk(node, nx_graph, walk_length)
                if len(walk) > 1:
                    walks.append(walk)
            except Exception:
                continue
    return walks


def generate_deepwalk_embeddings(graph, struct_codebook_dim=32, walk_length=10, num_walks=20, window_size=5, seed=2025):
    print(f"Generating DeepWalk embeddings...")
    if hasattr(graph, 'to'):
        graph_cpu = graph.to('cpu')
    else:
        graph_cpu = graph

    nx_graph = dgl_to_nx(graph_cpu)
    walks = generate_walks(nx_graph, num_walks, walk_length)

    if not walks:
        print("Warning: No walks generated! Using random embeddings.")
        num_nodes = graph_cpu.num_nodes()
        embeddings = np.random.randn(num_nodes, struct_codebook_dim)
    else:
        try:
            model = Word2Vec(
                sentences=walks,
                vector_size=struct_codebook_dim,
                window=window_size,
                min_count=0,
                sg=1,
                hs=0,
                negative=5,
                workers=4,
                epochs=5,
                seed=seed
            )
        except Exception as e:
            print(f"Error training Word2Vec: {e}")
            num_nodes = graph_cpu.num_nodes()
            embeddings = np.random.randn(num_nodes, struct_codebook_dim)
        else:
            num_nodes = graph_cpu.num_nodes()
            embeddings = np.zeros((num_nodes, struct_codebook_dim))
            for node_idx in range(num_nodes):
                try:
                    embeddings[node_idx] = model.wv[str(node_idx)]
                except KeyError:
                    embeddings[node_idx] = np.random.randn(struct_codebook_dim)

    return torch.tensor(embeddings, dtype=torch.float32)


def get_dataset_info(data_name):
    if data_name == 'humloc':
        graph = load_humloc()
        input_dim = graph.ndata['feat'].shape[1]
        num_labels = graph.ndata['label'].shape[1]
    elif data_name == 'pcg':
        graph = load_pcg()
        input_dim = graph.ndata['feat'].shape[1]
        num_labels = graph.ndata['label'].shape[1]
    elif data_name == 'blogcatalog':
        graph = load_blogcatalog()
        input_dim = graph.ndata['feat'].shape[1]
        num_labels = graph.ndata['label'].shape[1]
    elif data_name == 'ppi':
        graph = load_ppi()
        input_dim = graph.ndata['feat'].shape[1]
        num_labels = graph.ndata['label'].shape[1]
    else:
        raise Exception(f"Unknown dataset: {data_name}")
    return graph, input_dim, num_labels


def create_k_shot_split_simple(graph, k_shot, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    labels = graph.ndata['label'].numpy()
    num_nodes = labels.shape[0]
    num_classes = labels.shape[1]
    print(f"\nCreating {k_shot}-shot split...")
    print(f"Total nodes: {num_nodes}")
    print(f"Number of classes: {num_classes}")

    class_nodes = defaultdict(list)
    for node_idx in range(num_nodes):
        node_labels = labels[node_idx]
        for class_idx in range(num_classes):
            if node_labels[class_idx] == 1:
                class_nodes[class_idx].append(node_idx)

    train_set = set()
    test_set = set()
    class_info = {}
    classes_with_enough = 0
    classes_with_less = 0

    for class_id in range(num_classes):
        nodes = class_nodes[class_id]
        if len(nodes) == 0:
            class_info[class_id] = {'train': [], 'test': [], 'total': 0}
            continue
        random.shuffle(nodes)
        if len(nodes) < k_shot:
            classes_with_less += 1
            for node in nodes:
                train_set.add(node)
            class_info[class_id] = {'train': nodes, 'test': [], 'total': len(nodes)}
        else:
            classes_with_enough += 1
            train_nodes = nodes[:k_shot]
            test_nodes = nodes[k_shot:]
            for node in train_nodes:
                train_set.add(node)
            for node in test_nodes:
                test_set.add(node)
            class_info[class_id] = {'train': train_nodes, 'test': test_nodes, 'total': len(nodes)}

    conflicts = test_set & train_set
    if len(conflicts) > 0:
        test_set = test_set - train_set

    train_idx = sorted(list(train_set))
    test_idx = sorted(list(test_set))
    train_idx = torch.tensor(train_idx, dtype=torch.long)
    test_idx = torch.tensor(test_idx, dtype=torch.long)
    val_idx = torch.tensor([], dtype=torch.long)

    print(f"\nK-shot split statistics (k={k_shot}):")
    print(f"  Training set: {len(train_idx)} nodes")
    print(f"  Test set: {len(test_idx)} nodes")
    print(f"  Total nodes used: {len(train_idx) + len(test_idx)}/{num_nodes}")
    print(f"  Classes with >= {k_shot} samples: {classes_with_enough}/{num_classes}")
    print(f"  Classes with < {k_shot} samples: {classes_with_less}/{num_classes}")
    if len(train_idx) == 0:
        print("\n" + "=" * 60)
        print("ERROR: Training set is empty!")
        print("Try reducing --k_shot value.")
        print("=" * 60)
    return train_idx, val_idx, test_idx, class_info


def create_k_shot_split_simple_with_val(graph, k_shot, val_ratio=0.2, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    labels = graph.ndata['label'].numpy()
    num_nodes = labels.shape[0]
    num_classes = labels.shape[1]
    print(f"\nCreating {k_shot}-shot split with validation (val_ratio={val_ratio})...")
    print(f"Total nodes: {num_nodes}")
    print(f"Number of classes: {num_classes}")

    class_nodes = defaultdict(list)
    for node_idx in range(num_nodes):
        node_labels = labels[node_idx]
        for class_idx in range(num_classes):
            if node_labels[class_idx] == 1:
                class_nodes[class_idx].append(node_idx)

    train_set = set()
    val_set = set()
    test_set = set()
    class_info = {}
    classes_with_enough = 0
    classes_with_less = 0

    for class_id in range(num_classes):
        nodes = class_nodes[class_id]
        if len(nodes) == 0:
            class_info[class_id] = {'train': [], 'val': [], 'test': [], 'total': 0}
            continue
        random.shuffle(nodes)
        if len(nodes) < k_shot:
            classes_with_less += 1
            for node in nodes:
                train_set.add(node)
            class_info[class_id] = {'train': nodes, 'val': [], 'test': [], 'total': len(nodes)}
        else:
            classes_with_enough += 1
            candidate_train = nodes[:k_shot]
            test_nodes = nodes[k_shot:]
            val_size = max(1, int(len(candidate_train) * val_ratio))
            val_nodes = candidate_train[:val_size]
            train_nodes = candidate_train[val_size:]
            for node in train_nodes:
                train_set.add(node)
            for node in val_nodes:
                val_set.add(node)
            for node in test_nodes:
                test_set.add(node)
            class_info[class_id] = {'train': train_nodes, 'val': val_nodes, 'test': test_nodes, 'total': len(nodes)}

    conflicts = test_set & train_set
    if len(conflicts) > 0:
        test_set = test_set - train_set
    conflicts_val = val_set & train_set
    if len(conflicts_val) > 0:
        val_set = val_set - train_set

    train_idx = sorted(list(train_set))
    val_idx = sorted(list(val_set))
    test_idx = sorted(list(test_set))
    train_idx = torch.tensor(train_idx, dtype=torch.long)
    val_idx = torch.tensor(val_idx, dtype=torch.long)
    test_idx = torch.tensor(test_idx, dtype=torch.long)

    print(f"\nK-shot split statistics (k={k_shot}):")
    print(f"  Training set: {len(train_idx)} nodes")
    print(f"  Validation set: {len(val_idx)} nodes")
    print(f"  Test set: {len(test_idx)} nodes")
    print(f"  Total nodes used: {len(train_idx) + len(val_idx) + len(test_idx)}/{num_nodes}")
    if len(train_idx) == 0:
        print("\n" + "=" * 60)
        print("ERROR: Training set is empty!")
        print("=" * 60)
    return train_idx, val_idx, test_idx, class_info


def extract_representations_pca(model, x_pca, edge_index, z_struct_raw, dataset_id=None):
    model.eval()
    with torch.no_grad():
        return model.get_fused_representations(
            x_pca, edge_index, z_struct_raw
        ).detach()


def train_downstream_classifier(representations, labels, train_idx, val_idx, test_idx,
                                input_dim, num_classes, hidden_dim=128,
                                device='cuda', lr=0.01, weight_decay=1e-4,
                                patience=20, max_epochs=200):
    if len(train_idx) == 0:
        print("Error: Training set is empty!")
        return None

    classifier = torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden_dim),
        torch.nn.BatchNorm1d(hidden_dim),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.5),
        torch.nn.Linear(hidden_dim, num_classes)
    ).to(device)

    optimizer = torch.optim.Adam(classifier.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.BCEWithLogitsLoss()
    labels = labels.float()

    best_loss = float('inf')
    best_model_state = None
    patience_counter = 0

    print(f"\n=== Training Downstream Classifier ===")
    print(f"Training samples: {len(train_idx)}")
    print(f"Validation samples: {len(val_idx)}")
    print(f"Test samples: {len(test_idx)}")
    print(f"Number of classes: {num_classes}")

    for epoch in range(max_epochs):
        classifier.train()
        optimizer.zero_grad()
        train_outputs = classifier(representations[train_idx])
        train_loss = criterion(train_outputs, labels[train_idx])

        with torch.no_grad():
            train_probs = torch.sigmoid(train_outputs).cpu().numpy()
            train_preds = (train_probs > 0.5).astype(float)
            train_true = labels[train_idx].cpu().numpy()
            if len(train_true) > 0 and train_true.shape[1] > 0:
                try:
                    train_metrics = get_metrics(train_true, train_preds, train_probs)
                    train_f1 = train_metrics[2]
                except:
                    train_f1 = 0.0
            else:
                train_f1 = 0.0

        train_loss.backward()
        optimizer.step()

        if len(val_idx) > 0:
            classifier.eval()
            with torch.no_grad():
                val_outputs = classifier(representations[val_idx])
                val_loss = criterion(val_outputs, labels[val_idx])
                val_probs = torch.sigmoid(val_outputs).cpu().numpy()
                val_preds = (val_probs > 0.5).astype(float)
                val_true = labels[val_idx].cpu().numpy()
                if len(val_true) > 0 and val_true.shape[1] > 0:
                    try:
                        val_metrics = get_metrics(val_true, val_preds, val_probs)
                        val_f1 = val_metrics[2]
                    except:
                        val_f1 = 0.0
                else:
                    val_f1 = 0.0
            current_loss = val_loss
        else:
            val_loss = train_loss
            val_f1 = train_f1
            current_loss = train_loss

        if epoch % 20 == 0:
            if len(val_idx) > 0:
                print(f'Epoch {epoch:03d}, Train Loss: {train_loss:.4f}, Train F1: {train_f1:.4f}, '
                      f'Val Loss: {val_loss:.4f}, Val F1: {val_f1:.4f}')
            else:
                print(f'Epoch {epoch:03d}, Train Loss: {train_loss:.4f}, Train F1: {train_f1:.4f}')

        if current_loss < best_loss:
            best_loss = current_loss
            best_model_state = classifier.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_model_state is not None:
        classifier.load_state_dict(best_model_state)
        print(f"Best loss: {best_loss:.4f}")
    return classifier


def main():
    parser = argparse.ArgumentParser("MSB-GFM",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--gnn_layers", type=int, default=2)
    parser.add_argument("--num_epochs", type=int, default=200)

    parser.add_argument("--few_shot", action="store_true")
    parser.add_argument("--k_shot", type=int, default=1)
    parser.add_argument("--val_ratio", type=float, default=0.0)

    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--data_names", type=str, nargs='+',
                        default=["humloc", "pcg", "blogcatalog"])
    parser.add_argument("--target_dataset", type=str, default="ppi")
    parser.add_argument("--runs", type=int, default=3)

    parser.add_argument("--unified_dim", type=int, default=16)

    parser.add_argument("--learning_rate", type=float, default=0.0005)
    parser.add_argument("--classifier_lr", type=float, default=0.01)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_codebooks", type=int, default=100)
    parser.add_argument("--codebook_dim", type=int, default=128)   # 32 64 128
    parser.add_argument("--semantic_threshold", type=float, default=0.8)
    parser.add_argument("--sem_match_weight", type=float, default=1)
    parser.add_argument("--alpha", type=float, default=10)
    parser.add_argument("--lambda_sem", type=float, default=0.5)

    parser.add_argument("--gamma_2", type=float, default=10)  # 0.1 1 10
    parser.add_argument("--adv_hidden_dim", type=int, default=128)  # 64 128
    parser.add_argument("--lambda_schedule", action="store_true")

    parser.add_argument("--num_struct_prototypes", type=int, default=10)
    parser.add_argument("--struct_codebook_dim", type=int, default=128)
    parser.add_argument("--gamma_1", type=float, default=10)  # 1 10
    parser.add_argument("--beta", type=float, default=0.001)
    parser.add_argument("--lambda_stru", type=float, default=0.5)
    parser.add_argument("--struct_top_k", type=int, default=3)

    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu_id}") if args.use_gpu else torch.device("cpu")

    all_datasets = args.data_names + [args.target_dataset]
    max_labels = 0
    dataset_infos = {}
    print("=== Loading Dataset Info ===")
    for data_name in all_datasets:
        graph, input_dim, num_labels = get_dataset_info(data_name)
        dataset_infos[data_name] = {'graph': graph, 'input_dim': input_dim, 'num_labels': num_labels}
        max_labels = max(max_labels, num_labels)
        print(f"{data_name}: input_dim={input_dim}, num_labels={num_labels}")

    print(f"\nMax labels across all datasets: {max_labels}")
    print(f"PCA unified dimension: {args.unified_dim}")
    print(f"Adversarial weight (gamma_2): {args.gamma_2}")
    print(f"Global codebook size: {args.num_codebooks}")
    print(f"Codebook dim: {args.codebook_dim}")
    print(f"Semantic threshold: {args.semantic_threshold}")
    print(f"Semantic match weight: {args.sem_match_weight}")
    print(f"Semantic alignment weight (alpha): {args.alpha}")
    print(f"Semantic residual coefficient (lambda_sem): {args.lambda_sem}")
    print(f"Structure weight (gamma_1): {args.gamma_1}")
    print(f"Structure diversity weight (beta): {args.beta}")
    print(f"Structure residual coefficient (lambda_stru): {args.lambda_stru}")
    print(f"Structure Top-K: {args.struct_top_k}")
    print(f"Number of structural prototypes: {args.num_struct_prototypes}")
    if args.few_shot:
        print(f"Few-shot mode: {args.k_shot}-shot, val_ratio={args.val_ratio}")

    test_hamming_loss, test_ranking_loss, test_ma_f1, test_mi_f1 = [], [], [], []
    test_macro_ap, test_micro_ap = [], []
    test_macro_auc, test_micro_auc = [], []
    test_lrap = []

    for run in range(1, args.runs + 1):
        if args.runs == 1:
            set_seed(args.seed)
        else:
            set_seed(run)

        print(f"\n{'=' * 60}")
        print(f"Run {run}/{args.runs}")
        print(f"{'=' * 60}")

        source_graphs = []
        source_pca_features = {}
        source_struct_embeddings = {}

        for data_name in args.data_names:
            graph = dataset_infos[data_name]['graph']
            graph = graph_process(graph, to_bidirect=False)
            source_graphs.append({
                'graph': graph,
                'name': data_name,
                'input_dim': dataset_infos[data_name]['input_dim'],
                'num_labels': dataset_infos[data_name]['num_labels']
            })

        target_graph = dataset_infos[args.target_dataset]['graph']
        target_graph = graph_process(target_graph, to_bidirect=False)
        target_input_dim = dataset_infos[args.target_dataset]['input_dim']
        target_num_labels = dataset_infos[args.target_dataset]['num_labels']

        target_graph_cpu = target_graph.to('cpu')
        if args.few_shot:
            if args.val_ratio > 0:
                train_idx, val_idx, test_idx, _ = create_k_shot_split_simple_with_val(
                    target_graph_cpu, k_shot=args.k_shot, val_ratio=args.val_ratio, seed=run)
            else:
                train_idx, val_idx, test_idx, _ = create_k_shot_split_simple(
                    target_graph_cpu, k_shot=args.k_shot, seed=run)
        else:
            train_idx, val_idx, test_idx = create_split(target_graph, 0.1, 0.1)

        if len(train_idx) == 0:
            print(f"\nERROR: Training set empty for run {run}, skipping.")
            continue

        target_graph = build_mask(target_graph, train_idx, val_idx, test_idx, device=device)
        print(f"\nTarget dataset split:")
        print(f"  Training: {len(train_idx)}, Validation: {len(val_idx)}, Test: {len(test_idx)}")

        print("\n=== Generating DeepWalk Embeddings (External) ===")
        for source_info in source_graphs:
            graph_cpu = source_info['graph'].to('cpu')
            emb = generate_deepwalk_embeddings(
                graph_cpu,
                struct_codebook_dim=args.struct_codebook_dim,
                walk_length=10,
                num_walks=20,
                window_size=5,
                seed=args.seed
            )
            source_struct_embeddings[source_info['name']] = emb.to(device)
            print(f"  {source_info['name']} DeepWalk shape: {emb.shape}")

        target_graph_cpu = target_graph.to('cpu')
        target_struct_emb = generate_deepwalk_embeddings(
            target_graph_cpu,
            struct_codebook_dim=args.struct_codebook_dim,
            walk_length=10,
            num_walks=20,
            window_size=5,
            seed=args.seed
        )
        target_struct_emb = target_struct_emb.to(device)
        print(f"  {args.target_dataset} DeepWalk shape: {target_struct_emb.shape}")

        num_domains = len(args.data_names)
        model = MSB_GFM(
            unified_dim=args.unified_dim,
            hidden_dim=args.hidden_dim,
            num_codebooks=args.num_codebooks,
            codebook_dim=args.codebook_dim,
            sem_match_weight=args.sem_match_weight,
            alpha=args.alpha,
            lambda_sem=args.lambda_sem,
            semantic_threshold=args.semantic_threshold,
            gnn_layers=args.gnn_layers,
            activation=torch.nn.functional.relu,
            num_domains=num_domains,
            gamma_2=args.gamma_2,
            adv_hidden_dim=args.adv_hidden_dim,
            num_struct_prototypes=args.num_struct_prototypes,
            struct_codebook_dim=args.struct_codebook_dim,
            gamma_1=args.gamma_1,
            beta=args.beta,
            lambda_stru=args.lambda_stru,
            struct_top_k=args.struct_top_k
        ).to(device)

        print("\n=== Assigning Domain IDs ===")
        for idx, source_info in enumerate(source_graphs):
            model.set_domain_id(source_info['name'], idx)

        print("\n=== PCA Dimension Reduction ===")
        for source_info in source_graphs:
            graph_cpu = source_info['graph'].to('cpu')
            features = graph_cpu.ndata['feat'].numpy()
            input_dim = source_info['input_dim']
            features_pca = model.fit_pca(features, input_dim)
            source_pca_features[source_info['name']] = features_pca.to(device)
            print(f"  {source_info['name']} (dim={input_dim}): {features.shape} -> {features_pca.shape}")

        target_graph_cpu = target_graph.to('cpu')
        target_features = target_graph_cpu.ndata['feat'].numpy()
        if target_input_dim in model.pca_reducer.pca_models:
            target_features_pca = model.transform_pca(target_features, target_input_dim)
            target_pca = target_features_pca.to(device)
            print(f"  {args.target_dataset} (dim={target_input_dim}): {target_features.shape} -> {target_pca.shape} (existing)")
        else:
            target_features_pca = model.fit_pca(target_features, target_input_dim)
            target_pca = target_features_pca.to(device)
            print(f"  {args.target_dataset} (dim={target_input_dim}): {target_features.shape} -> {target_pca.shape} (new)")

        print("\n=== Pre-training with Vectorized Threshold-based Semantic ===")
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        total_epochs = args.num_epochs

        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable params: {total_params}")

        start = time.time()

        for epoch in range(total_epochs):
            if args.lambda_schedule:
                lambda_ = min(1.0, epoch / (total_epochs * 0.5))
            else:
                lambda_ = 1.0

            total_loss = 0.0
            adv_loss_sum = 0.0
            struct_align_sum = 0.0
            semantic_match_sum = 0.0
            semantic_node_align_sum = 0.0
            for source_info in source_graphs:
                graph = source_info['graph'].to(device)
                edge_index = torch.stack(graph.edges()).to(device)
                x_pca = source_pca_features[source_info['name']].to(device)
                z_struct_raw = source_struct_embeddings[source_info['name']].to(device)
                num_labels = source_info['num_labels']
                dataset_name = source_info['name']

                model.train()
                optimizer.zero_grad()
                loss, loss_dict = model.total_loss(
                    x_pca, edge_index, z_struct_raw, num_labels,
                    dataset_id=dataset_name,
                    lambda_=lambda_
                )
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                adv_loss_sum += loss_dict.get('adv_loss', 0.0)
                struct_align_sum += loss_dict.get('struct_node_align_loss', 0.0)
                semantic_match_sum += loss_dict.get('semantic_match_loss', 0.0)
                semantic_node_align_sum += loss_dict.get('semantic_node_align_loss', 0.0)

            if (epoch + 1) % 50 == 0 or epoch == 0:
                avg_loss = total_loss / len(source_graphs)
                avg_adv = adv_loss_sum / len(source_graphs)
                avg_struct_align = struct_align_sum / len(source_graphs)
                avg_semantic_match = semantic_match_sum / len(source_graphs)
                avg_semantic_node_align = semantic_node_align_sum / len(source_graphs)
                print(f'Epoch {epoch + 1:03d}/{total_epochs}, '
                      f'Avg Total: {avg_loss:.4f}, '
                      f'Avg Semantic Match: {avg_semantic_match:.4f}, '
                      f'Avg Semantic NodeAlign: {avg_semantic_node_align:.4f}, '
                      f'Avg Struct NodeAlign: {avg_struct_align:.4f}, '
                      f'Avg Adv: {avg_adv:.4f}, '
                      f'Lambda: {lambda_:.3f}')

        pretrain_time = time.time() - start
        print(f"Pretraining time: {pretrain_time:.2f} s")

        print(f"\n=== Extracting Representations for {args.target_dataset} ===")

        start = time.time()

        target_edge_index = torch.stack(target_graph.edges()).to(device)
        target_representations = extract_representations_pca(
            model, target_pca, target_edge_index, target_struct_emb
        )

        labels = target_graph.ndata['label'].to(device).float()
        input_dim = args.hidden_dim + args.struct_codebook_dim
        classifier = train_downstream_classifier(
            target_representations, labels,
            train_idx.to(device), val_idx.to(device), test_idx.to(device),
            input_dim=input_dim,
            num_classes=target_num_labels,
            hidden_dim=args.hidden_dim,
            device=device,
            lr=args.classifier_lr
        )

        inference_time = time.time() - start
        print(f"Inference time: {inference_time:.2f} s")

        if classifier is None:
            print(f"Warning: Classifier training failed for run {run}, skipping...")
            continue

        print(f"\n=== Final Evaluation on {args.target_dataset} (Run {run}) ===")
        classifier.eval()
        with torch.no_grad():
            test_repr = target_representations[test_idx.to(device)]
            test_outputs = classifier(test_repr)
            test_probs = torch.sigmoid(test_outputs).cpu().numpy()
            test_preds = (test_probs > 0.5).astype(float)
            test_true = labels[test_idx.to(device)].cpu().numpy()
            if len(test_true) > 0 and test_true.shape[1] > 0:
                try:
                    hamming_loss, ranking_loss, macro_f1, micro_f1, macro_ap, micro_ap, macro_auc, micro_auc, lrap = get_metrics(
                        test_true, test_preds, test_probs
                    )
                    test_hamming_loss.append(hamming_loss)
                    test_ranking_loss.append(ranking_loss)
                    test_ma_f1.append(macro_f1)
                    test_mi_f1.append(micro_f1)
                    test_macro_ap.append(macro_ap)
                    test_micro_ap.append(micro_ap)
                    test_macro_auc.append(macro_auc)
                    test_micro_auc.append(micro_auc)
                    test_lrap.append(lrap)
                    print(f"\nTest Results:")
                    if args.few_shot:
                        print(f"Few-shot: {args.k_shot}-shot")
                    print(f"Adversarial weight (gamma_2): {args.gamma_2}")
                    print(f"Semantic match weight: {args.sem_match_weight}")
                    print(f"Semantic alignment weight (alpha): {args.alpha}")
                    print(f"Semantic residual coefficient (lambda_sem): {args.lambda_sem}")
                    print(f"Structure weight (gamma_1): {args.gamma_1}")
                    print(f"Structure diversity weight (beta): {args.beta}")
                    print(f"Structure residual coefficient (lambda_stru): {args.lambda_stru}")
                    print(f"Semantic threshold: {args.semantic_threshold}")
                    print(f"Structure Top-K: {args.struct_top_k}")
                    print(f"Codebook size: {args.num_codebooks}")
                    print(f"DeepWalk dim: {args.struct_codebook_dim}")
                    print(f"Training samples: {len(train_idx)}")
                    print(f"Validation samples: {len(val_idx)}")
                    print(f"Test samples: {len(test_idx)}")
                    print(f"Hamming Loss: {hamming_loss:.4f}")
                    print(f"Macro F1: {macro_f1:.4f}")
                    print(f"Micro F1: {micro_f1:.4f}")
                    print(f"LRAP: {lrap:.4f}")
                except Exception as e:
                    print(f"Error computing test metrics: {e}")

    if len(test_ma_f1) > 0:
        print(f"\n{'=' * 60}")
        print(f"Results on {args.target_dataset}")
        if args.few_shot:
            print(f"Few-shot: {args.k_shot}-shot")
        print(f"Adversarial weight (gamma_2): {args.gamma_2}")
        print(f"Semantic match weight: {args.sem_match_weight}")
        print(f"Semantic alignment weight (alpha): {args.alpha}")
        print(f"Semantic residual coefficient (lambda_sem): {args.lambda_sem}")
        print(f"Structure weight (gamma_1): {args.gamma_1}")
        print(f"Structure diversity weight (beta): {args.beta}")
        print(f"Structure residual coefficient (lambda_stru): {args.lambda_stru}")
        print(f"Semantic threshold: {args.semantic_threshold}")
        print(f"Structure Top-K: {args.struct_top_k}")
        print(f"Codebook size: {args.num_codebooks}")
        print(f"DeepWalk dim: {args.struct_codebook_dim}")
        print(f"Number of successful runs: {len(test_ma_f1)}/{args.runs}")
        print(f"PCA dim = {args.unified_dim}")
        print(f"{'=' * 60}")
        if len(test_ma_f1) > 1:
            print(f"Hamming Loss: {np.mean(test_hamming_loss):.4f} ± {np.std(test_hamming_loss):.4f}")
            print(f"Ranking Loss: {np.mean(test_ranking_loss):.4f} ± {np.std(test_ranking_loss):.4f}")
            print(f"Macro F1: {np.mean(test_ma_f1):.4f} ± {np.std(test_ma_f1):.4f}")
            print(f"Micro F1: {np.mean(test_mi_f1):.4f} ± {np.std(test_mi_f1):.4f}")
            print(f"Macro AP: {np.mean(test_macro_ap):.4f} ± {np.std(test_macro_ap):.4f}")
            print(f"Micro AP: {np.mean(test_micro_ap):.4f} ± {np.std(test_micro_ap):.4f}")
            print(f"Macro AUC: {np.mean(test_macro_auc):.4f} ± {np.std(test_macro_auc):.4f}")
            print(f"Micro AUC: {np.mean(test_micro_auc):.4f} ± {np.std(test_micro_auc):.4f}")
            print(f"LRAP: {np.mean(test_lrap):.4f} ± {np.std(test_lrap):.4f}")
        else:
            print(f"Hamming Loss: {test_hamming_loss[0]:.4f}")
            print(f"Ranking Loss: {test_ranking_loss[0]:.4f}")
            print(f"Macro F1: {test_ma_f1[0]:.4f}")
            print(f"Micro F1: {test_mi_f1[0]:.4f}")
            print(f"Macro AP: {test_macro_ap[0]:.4f}")
            print(f"Micro AP: {test_micro_ap[0]:.4f}")
            print(f"Macro AUC: {test_macro_auc[0]:.4f}")
            print(f"Micro AUC: {test_micro_auc[0]:.4f}")
            print(f"LRAP: {test_lrap[0]:.4f}")
    else:
        print("\nNo successful runs completed!")
        print("Try reducing --k_shot value.")


if __name__ == "__main__":
    main()