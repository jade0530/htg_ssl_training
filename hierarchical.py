"""Frozen per-cell HGT followed by split-local cosine kNN and GraphSAGE."""
from dataclasses import dataclass
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import SAGEConv


def reference_groups(cells, scope, study_column='dataset_id'):
    columns = ['split']
    if scope == 'within_study':
        columns.append(study_column)
    elif scope != 'within_split':
        raise ValueError('neighbor_scope must be within_study or within_split.')
    if any(column not in cells or cells[column].fillna('').eq('').any() for column in columns):
        raise ValueError(f'Reference populations require nonempty metadata columns: {columns}.')
    return pd.factorize(pd.MultiIndex.from_frame(cells[columns]), sort=False)[0]


@torch.no_grad()
def cosine_knn(embeddings, groups, k_neighbors=5, query_block=512, reference_block=4096):
    """Return incoming neighbours as CPU indices, with -1 for missing neighbours."""
    if not all(isinstance(value, int) and value > 0
               for value in (k_neighbors, query_block, reference_block)):
        raise ValueError('Neighbour count and retrieval block sizes must be positive integers.')
    groups = np.asarray(groups)
    if (groups.ndim != 1 or embeddings.ndim != 2 or len(embeddings) != len(groups)
            or not torch.isfinite(embeddings).all()):
        raise ValueError('Expected finite 2D embeddings and one group per cell.')
    neighbours = torch.full((len(embeddings), k_neighbors), -1, dtype=torch.long)
    normalized = F.normalize(embeddings.detach().float(), dim=1)
    for positions in pd.Series(groups).groupby(groups, sort=False).indices.values():
        if len(positions) < 2:
            continue
        members = torch.as_tensor(positions, device=embeddings.device)
        k = min(k_neighbors, len(members) - 1)
        reference = normalized[members]
        for start in range(0, len(members), query_block):
            query_members = members[start:start + query_block]
            query = reference[start:start + query_block]
            best = query.new_full((len(query), k), -torch.inf)
            indices = members.new_full((len(query), k), -1)
            for offset in range(0, len(members), reference_block):
                candidates = members[offset:offset + reference_block]
                scores = query @ reference[offset:offset + reference_block].T
                scores.masked_fill_(query_members[:, None] == candidates, -torch.inf)
                combined = torch.cat((best, scores), dim=1)
                current = torch.cat((indices, candidates.expand(len(query), -1)), dim=1)
                best, order = combined.topk(k, dim=1)
                indices = current.gather(1, order)
            neighbours[query_members.cpu(), :k] = indices.cpu()
    return neighbours


@dataclass
class ReferenceBank:
    embeddings: torch.Tensor
    neighbours: torch.Tensor

    def neighbourhood(self, seeds, depth):
        """Collect incoming edges needed to update the seeds over all SAGE layers."""
        seeds = seeds.to(device='cpu', dtype=torch.long)
        nodes = seeds.unique()
        frontier = nodes
        source, target = [], []
        for _ in range(depth):
            if frontier.numel() == 0:
                break
            neighbours = self.neighbours[frontier]
            valid = neighbours >= 0
            incoming = neighbours[valid]
            source.append(incoming)
            target.append(frontier.repeat_interleave(valid.sum(dim=1)))
            frontier = incoming.unique()
            frontier = frontier[~torch.isin(frontier, nodes)]
            nodes = torch.cat((nodes, frontier)).unique()
        edges = torch.stack((torch.cat(source), torch.cat(target)))
        device = self.embeddings.device
        return (self.embeddings[nodes.to(device)],
                torch.searchsorted(nodes, edges).to(device),
                torch.searchsorted(nodes, seeds).to(device))


class CellSAGE(nn.Module):
    def __init__(self, input_dim, settings):
        super().__init__()
        depth, hidden = settings['n_gnn'], settings['hidden_dim']
        if not isinstance(depth, int) or depth < 1 or not isinstance(hidden, int) or hidden < 1:
            raise ValueError('n_gnn and SAGE hidden_dim must be positive integers.')
        self.layers = nn.ModuleList(SAGEConv(input_dim if i == 0 else hidden, hidden, aggr='mean')
                                    for i in range(depth))
        self.projection = nn.Identity() if hidden == input_dim else nn.Linear(hidden, input_dim, bias=False)
        self.scale = float(settings.get('residual_scale', 0.1))
        if not np.isfinite(self.scale) or self.scale < 0:
            raise ValueError('residual_scale must be finite and nonnegative.')

    def forward(self, inputs, edges):
        hidden = inputs
        for layer in self.layers:
            hidden = F.relu(layer(hidden, edges))
        refined = (inputs + self.scale * self.projection(hidden)).to(dtype=inputs.dtype)
        return inputs, refined


class FrozenHierarchy(nn.Module):
    def __init__(self, hgt, config):
        super().__init__()
        settings = config['hierarchical_encoder']
        if settings['training']['mode'] != 'frozen_hgt':
            raise ValueError('The implemented hierarchical mode is frozen_hgt (H1).')
        self.hgt = hgt.requires_grad_(False)
        self.hgt.decoder.requires_grad_(True)
        self.sage = CellSAGE(config['model']['hidden_dim'], settings['gnn'])
        self.graph = settings['graph']
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.hgt.eval()
        self.hgt.decoder.train(mode)
        return self

    def build_bank(self, embeddings, groups):
        neighbours = cosine_knn(embeddings, groups, self.graph['k_neighbors'],
                                self.graph.get('query_block', 512), self.graph.get('reference_block', 4096))
        return ReferenceBank(embeddings.detach(), neighbours)

    def encode(self, bank, seed_indices):
        inputs, edges, local_seeds = bank.neighbourhood(seed_indices, len(self.sage.layers))
        original, refined = self.sage(inputs, edges)
        return original[local_seeds], refined[local_seeds]

    def forward(self, batch, bank):
        _, cells = self.encode(bank, batch['cell'].bank_row)
        gene = batch['gene']
        owner = gene.batch[gene.is_target]
        ids = gene.gene_id[gene.is_target]
        return self.hgt.decode(cells, owner, ids), owner, ids


@torch.no_grad()
def encode_hgt(hgt, loader, device):
    """Encode the loader's cells in reference-population order."""
    hgt.eval()
    vectors = []
    for batch in loader:
        batch = batch.to(device)
        genes = batch['gene']
        vectors.append(hgt.encode(genes.gene_id, genes.expression, genes.status,
                                  batch['cell'].context, batch.edge_index_dict))
    return torch.cat(vectors)


def build_ssl_bank(model, loader, groups, device):
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    bank = model.build_bank(encode_hgt(model.hgt, loader, device), groups)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    degree = (bank.neighbours >= 0).sum(dim=1)
    elapsed = time.perf_counter() - start
    metrics = {
        'reference_cells': len(degree), 'reference_edges': int(degree.sum()),
        'isolated_cells': int((degree == 0).sum()), 'build_seconds': elapsed,
        'cells_per_second': len(degree) / elapsed,
    }
    if device.type == 'cuda':
        metrics['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
    return bank, metrics
