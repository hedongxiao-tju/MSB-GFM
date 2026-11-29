import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


def grad_reverse(x, lambda_=1.0):
    return GradientReversalLayer.apply(x, lambda_)


class DomainDiscriminator(nn.Module):
    def __init__(self, input_dim, num_domains, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_domains)
        )

    def forward(self, x):
        return self.net(x)


class Encoder(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, activation,
                 base_model=GCNConv, k: int = 2):
        super(Encoder, self).__init__()
        self.base_model = base_model
        assert k >= 2
        self.k = k
        self.conv = [base_model(in_channels, 2 * out_channels)]
        for _ in range(1, k - 1):
            self.conv.append(base_model(2 * out_channels, 2 * out_channels))
        self.conv.append(base_model(2 * out_channels, out_channels))
        self.conv = nn.ModuleList(self.conv)
        self.activation = activation

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        for i in range(self.k - 1):
            x = self.activation(self.conv[i](x, edge_index))
        x = self.conv[self.k - 1](x, edge_index)
        return x


class PCADimensionReducer:
    def __init__(self, target_dim: int):
        self.target_dim = target_dim
        self.pca_models = {}
        self.scalers = {}

    def fit(self, features, input_dim):
        if input_dim > self.target_dim:
            scaler = StandardScaler()
            features_scaled = scaler.fit_transform(features)
            pca = PCA(n_components=self.target_dim, random_state=42)
            pca.fit(features_scaled)
            self.scalers[input_dim] = scaler
            self.pca_models[input_dim] = pca
            explained_variance = pca.explained_variance_ratio_.sum()
            print(f"  PCA: {input_dim} -> {self.target_dim}, explained var: {explained_variance:.4f}")
            return pca.transform(features_scaled)
        else:
            padding = np.zeros((features.shape[0], self.target_dim - input_dim))
            transformed = np.concatenate([features, padding], axis=1)
            self.pca_models[input_dim] = None
            self.scalers[input_dim] = None
            print(f"  Padding: {input_dim} -> {self.target_dim}")
            return transformed

    def transform(self, features, input_dim):
        if input_dim > self.target_dim:
            if input_dim not in self.pca_models or self.pca_models[input_dim] is None:
                raise ValueError(f"PCA model for input dim {input_dim} not fitted.")
            scaler = self.scalers[input_dim]
            pca = self.pca_models[input_dim]
            features_scaled = scaler.transform(features)
            return pca.transform(features_scaled)
        elif input_dim < self.target_dim:
            padding = np.zeros((features.shape[0], self.target_dim - input_dim))
            return np.concatenate([features, padding], axis=1)
        else:
            return features

    def fit_transform(self, features, input_dim):
        return self.fit(features, input_dim)


class MSB_GFM(nn.Module):
    def __init__(self,
                 unified_dim,
                 hidden_dim,
                 num_codebooks,
                 codebook_dim,
                 sem_match_weight=1,
                 alpha=10,
                 lambda_sem=0.5,
                 semantic_threshold=0.5,
                 gnn_layers=2,
                 activation=F.relu,
                 num_domains=3,
                 gamma_2=10,
                 adv_hidden_dim=64,
                 num_struct_prototypes=10,
                 struct_codebook_dim=32,
                 gamma_1=10,
                 beta=0.001,
                 lambda_stru=0.5,
                 struct_top_k=3):
        super().__init__()
        self.unified_dim = unified_dim
        self.hidden_dim = hidden_dim
        self.num_codebooks = num_codebooks
        self.codebook_dim = codebook_dim
        self.sem_match_weight = sem_match_weight
        self.alpha = alpha
        self.lambda_sem = lambda_sem
        self.semantic_threshold = semantic_threshold
        self.gamma_2 = gamma_2
        self.gamma_1 = gamma_1
        self.beta = beta
        self.lambda_stru = lambda_stru
        self.struct_top_k = struct_top_k

        self.pca_reducer = PCADimensionReducer(unified_dim)

        self.encoder = Encoder(
            in_channels=unified_dim,
            out_channels=hidden_dim,
            activation=activation,
            base_model=GCNConv,
            k=gnn_layers
        )

        self.codebooks = nn.Parameter(
            torch.randn(num_codebooks, codebook_dim) * 0.1
        )

        self.semantic_projector = nn.Linear(hidden_dim, codebook_dim)
        self.semantic_codebook_aggregator = nn.Linear(codebook_dim, hidden_dim)

        self.num_struct_prototypes = num_struct_prototypes
        self.struct_codebook_dim = struct_codebook_dim

        self.structure_codebooks = nn.Parameter(
            torch.randn(num_struct_prototypes, struct_codebook_dim) * 0.5
        )

        combined_dim = hidden_dim + struct_codebook_dim
        self.combined_dim = combined_dim

        self.domain_discriminator = DomainDiscriminator(
            input_dim=combined_dim,
            num_domains=num_domains,
            hidden_dim=adv_hidden_dim
        )

        self.domain_to_id = {}
        self.pca_features_cache = {}

    def set_domain_id(self, dataset_name, domain_id):
        self.domain_to_id[dataset_name] = domain_id
        print(f"  Assigned domain ID {domain_id} to {dataset_name}")

    def fit_pca(self, features, input_dim):
        features_pca = self.pca_reducer.fit_transform(features, input_dim)
        return torch.tensor(features_pca, dtype=torch.float32)

    def transform_pca(self, features, input_dim):
        features_pca = self.pca_reducer.transform(features, input_dim)
        return torch.tensor(features_pca, dtype=torch.float32)

    def get_topk_struct_representation(self, z_struct_raw):
        z_struct_raw = F.normalize(z_struct_raw, dim=1)

        sim = torch.mm(z_struct_raw, self.structure_codebooks.T)
        struct_assign = F.softmax(sim, dim=-1)

        top_k = self.struct_top_k
        topk_weights, topk_indices = torch.topk(struct_assign, k=top_k, dim=-1)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-8)

        selected_prototypes = self.structure_codebooks[topk_indices]
        z_struct_enhanced = (topk_weights.unsqueeze(-1) * selected_prototypes).sum(dim=1)
        z_struct_enhanced = self.lambda_stru * z_struct_raw + (1 - self.lambda_stru) * z_struct_enhanced

        return z_struct_raw, z_struct_enhanced, struct_assign, topk_indices

    def get_topk_semantic_representation(self, z_semantic):
        z_proj = self.semantic_projector(z_semantic)
        z_proj = F.normalize(z_proj, dim=1)

        codebooks_norm = F.normalize(self.codebooks, dim=1)
        sim = torch.mm(z_proj, codebooks_norm.T)

        mask = sim > self.semantic_threshold
        has_selected = mask.any(dim=1)
        max_idx = sim.argmax(dim=1)
        mask = mask.clone()
        mask[~has_selected, max_idx[~has_selected]] = True

        weights = sim.clone()
        weights[~mask] = -float('inf')
        weights = F.softmax(weights, dim=1)

        aggregated = torch.mm(weights, self.codebooks)
        z_semantic_enhanced = self.lambda_sem * z_semantic + (1 - self.lambda_sem) * self.semantic_codebook_aggregator(aggregated)

        return z_semantic_enhanced, mask

    def semantic_match_loss(self, z_semantic):
        z_proj = self.semantic_projector(z_semantic)
        z_proj = F.normalize(z_proj, dim=1)
        codebooks_norm = F.normalize(self.codebooks, dim=1)
        sim = torch.mm(z_proj, codebooks_norm.T)

        mask = sim > self.semantic_threshold
        has_selected = mask.any(dim=1)
        max_idx = sim.argmax(dim=1)
        mask = mask.clone()
        mask[~has_selected, max_idx[~has_selected]] = True

        loss_per_node = ((1 - sim) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        loss = loss_per_node.mean()
        return loss

    def semantic_node_alignment_loss(self, z_semantic, z_semantic_enhanced):
        return F.mse_loss(z_semantic_enhanced, z_semantic)

    def structure_node_alignment_loss(self, z_struct_raw, z_struct_enhanced):
        return F.mse_loss(z_struct_enhanced, z_struct_raw)

    def adversarial_loss(self, z_combined, domain_ids, lambda_=1.0):
        reversed_z = grad_reverse(z_combined, lambda_)
        domain_logits = self.domain_discriminator(reversed_z)
        return F.cross_entropy(domain_logits, domain_ids)

    def total_loss(self, x, edge_index, z_struct_raw, num_actual_labels,
                   dataset_id=None, lambda_=1.0):
        if x.device != edge_index.device:
            x = x.to(edge_index.device)
        if z_struct_raw.device != x.device:
            z_struct_raw = z_struct_raw.to(x.device)

        z_semantic = self.get_gnn_representation(x, edge_index)

        semantic_match_loss = self.semantic_match_loss(z_semantic)

        z_semantic_enhanced, _ = self.get_topk_semantic_representation(z_semantic)

        semantic_node_align_loss = self.semantic_node_alignment_loss(z_semantic, z_semantic_enhanced)

        z_struct_raw, z_struct_enhanced, struct_assign, _ = self.get_topk_struct_representation(z_struct_raw)

        struct_node_align_loss = self.structure_node_alignment_loss(z_struct_raw, z_struct_enhanced)

        entropy = -(struct_assign * torch.log(struct_assign + 1e-8)).sum(dim=-1).mean()
        struct_diversity_loss = -entropy

        z_combined = torch.cat([z_semantic_enhanced, z_struct_enhanced], dim=-1)

        adv_loss = torch.tensor(0.0, device=z_combined.device)
        if dataset_id is not None and dataset_id in self.domain_to_id:
            domain_id = self.domain_to_id[dataset_id]
            domain_ids = torch.full((z_combined.size(0),), domain_id,
                                    dtype=torch.long, device=z_combined.device)
            adv_loss = self.adversarial_loss(z_combined, domain_ids, lambda_)

        sem_loss = self.sem_match_weight * semantic_match_loss + self.alpha * semantic_node_align_loss
        stru_loss = self.gamma_1 * (struct_node_align_loss + self.beta * struct_diversity_loss)
        total_loss = sem_loss + stru_loss + self.gamma_2 * adv_loss

        if total_loss.dim() > 0:
            total_loss = total_loss.mean()

        loss_dict = {
            'total_loss': total_loss.item(),
            'semantic_match_loss': semantic_match_loss.item() if isinstance(semantic_match_loss,
                                                                            torch.Tensor) else semantic_match_loss,
            'semantic_node_align_loss': semantic_node_align_loss.item() if isinstance(semantic_node_align_loss,
                                                                                      torch.Tensor) else semantic_node_align_loss,
            'adv_loss': adv_loss.item() if isinstance(adv_loss, torch.Tensor) else adv_loss,
            'struct_node_align_loss': struct_node_align_loss.item() if isinstance(struct_node_align_loss,
                                                                                  torch.Tensor) else struct_node_align_loss,
            'struct_diversity_loss': struct_diversity_loss.item() if isinstance(struct_diversity_loss,
                                                                                torch.Tensor) else struct_diversity_loss,
        }

        return total_loss, loss_dict

    def get_gnn_representation(self, x, edge_index):
        if x.device != edge_index.device:
            x = x.to(edge_index.device)
        return self.encoder(x, edge_index)

    def get_fused_representations(self, x, edge_index, z_struct_raw):
        if x.device != edge_index.device:
            x = x.to(edge_index.device)
        if z_struct_raw.device != x.device:
            z_struct_raw = z_struct_raw.to(x.device)

        z_semantic = self.get_gnn_representation(x, edge_index)
        z_semantic_enhanced, _ = self.get_topk_semantic_representation(z_semantic)
        _, z_struct_enhanced, _, _ = self.get_topk_struct_representation(z_struct_raw)
        return torch.cat([z_semantic_enhanced, z_struct_enhanced], dim=-1)