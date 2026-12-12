"""Independent per-cell graph construction and masked expression reconstruction."""
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv
from torch_geometric.utils import scatter

from expression import log_expression

CG = ('cell', 'expresses', 'gene')
GC = ('gene', 'rev_expresses', 'cell')
FI = ('gene', 'functional_interaction', 'gene')
OO = ('gene', 'fi_observed', 'gene')
EX = ('gene', 'fi_expansion', 'gene')
UNMASKED, MASKED, FUNCTIONAL = range(3)
UNKNOWN_CONTEXT, MASKED_CONTEXT = range(2)
C0_B_GENE_BUDGET = 512
VARIANTS = {
    'C0': ('none', 'shared'), 'C1': ('observed_only', 'shared'),
    'C2': ('expanded', 'shared'), 'C3': ('expanded', 'split'),
    'C0-B': ('none', 'shared'), 'C0-C': ('none', 'shared'),
}


def relations(config):
    graph = config['graph']
    if graph['fi_mode'] == 'none':
        return [CG, GC]
    if graph['fi_relation_mode'] == 'shared':
        return [CG, GC, FI]
    return [CG, GC, OO, EX]


class Cells(Dataset):
    def __init__(self, counts, contexts, rows, adjacency, config, training=False, cell_keys=None,
                 normalize_visible=False, expression_layer='raw'):
        self.counts = counts
        self.contexts = contexts
        self.rows = rows
        self.cell_keys = cell_keys
        self.normalize_visible = normalize_visible
        self.expression_layer = expression_layer
        self.visible_gene_budget = config['graph'].get('visible_gene_budget')
        selection = config['graph'].get('visible_gene_selection', 'random')
        if selection not in {'random', 'learned'} or (selection == 'learned' and self.visible_gene_budget is None):
            raise ValueError('Visible-gene selection must be random or learned, with a budget for learned selection.')
        self.learned_selection = selection == 'learned'
        if self.visible_gene_budget is not None and (
                type(self.visible_gene_budget) is not int or self.visible_gene_budget < 1
                or config['graph']['fi_mode'] != 'none' or normalize_visible):
            raise ValueError('Visible-gene sampling requires a positive integer budget and a per-cell graph without FI.')
        self.adjacency = adjacency
        self.config = config
        self.training = training
        self.seed = config['experiment']['seed']
        self.edge_types = relations(config)
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = int(self.rows[index])
        cell_key = row if self.cell_keys is None else int(self.cell_keys[row])
        start, end = self.counts.indptr[row:row + 2]
        ids = self.counts.indices[start:end].tolist()
        counts = self.counts.data[start:end]
        values = log_expression(counts, self.expression_layer)
        detected_count = len(ids)
        seed = [self.seed, cell_key, self.epoch + 1 if self.training else 0]
        rng = np.random.default_rng(seed)
        targets = np.empty(0, dtype=np.int64)
        if self.config['mask']['enabled']:
            size = max(1, round(detected_count * self.config['mask']['probability']))
            targets = np.sort(rng.choice(detected_count, size, replace=False))

        if self.visible_gene_budget is not None:
            gene_ids = np.asarray(ids, dtype=np.int64)
            target_ids = gene_ids[targets]
            target_values = values[targets]
            visible = np.ones(detected_count, dtype=bool)
            visible[targets] = False
            positions = np.flatnonzero(visible)
            if not self.learned_selection and len(positions) > self.visible_gene_budget:
                # Keep the mask and context-dropout draws comparable to baseline C0.
                sampler = np.random.default_rng([*seed, 1])
                positions = np.sort(sampler.choice(positions, self.visible_gene_budget, replace=False))
            ids = gene_ids[positions].tolist()
            values = values[positions]

        detected = set(ids)
        cfg = self.config['graph']
        candidates = set()
        if cfg['fi_mode'] != 'none':
            for gene in ids:
                for other in self.adjacency.get(gene, ()):
                    if other in detected or cfg['fi_mode'] == 'expanded':
                        candidates.add(tuple(sorted((gene, other))))
        # Rank canonical pairs by a seeded hash of the pair and cell. Expression
        # values never enter the ranking. Each retained pair costs one budget unit.
        budget = cfg['max_gg_edges']
        retained = candidates
        if len(candidates) > budget:
            retained = sorted(candidates, key=lambda pair: (
                hashlib.blake2b(f'{self.seed}:{cell_key}:{pair}'.encode(), digest_size=8).digest(),
                pair,
            ))[:budget]
        retained = sorted(retained)
        neighbours = sorted({gene for pair in retained for gene in pair} - detected)
        local = {gene: position for position, gene in enumerate(ids + neighbours)}
        edge_lists = {edge_type: [] for edge_type in self.edge_types}
        edge_lists[CG] = [(0, i) for i in range(len(ids))]
        edge_lists[GC] = [(i, 0) for i in range(len(ids))]
        observed_pairs = 0
        for a, b in retained:
            if a in detected and b in detected:
                edge_lists[FI if FI in edge_lists else OO].extend(
                    [(local[a], local[b]), (local[b], local[a])]
                )
                observed_pairs += 1
            elif FI in edge_lists:
                edge_lists[FI].extend([(local[a], local[b]), (local[b], local[a])])
            else:
                source, target = (b, a) if a in detected else (a, b)
                edge_lists[EX].append((local[source], local[target]))

        graph = HeteroData()
        graph['cell'].num_nodes = 1
        context = self.contexts[row].copy()
        for column, name in enumerate(('tissue_dropout', 'cancer_dropout')):
            aug = self.config['augmentation'][name]
            if self.training and aug['enabled'] and rng.random() < aug['probability']:
                context[column] = MASKED_CONTEXT
        graph['cell'].context = torch.as_tensor(context, dtype=torch.long).reshape(1, 2)
        graph['gene'].gene_id = torch.tensor(ids + neighbours, dtype=torch.long)
        graph['gene'].num_nodes = len(local)
        graph['gene'].expression = torch.zeros(len(local), 1)
        graph['gene'].expression[:len(ids), 0] = torch.from_numpy(values)
        if self.normalize_visible:
            visible = np.ones(len(counts), dtype=bool)
            visible[targets] = False
            visible_counts = counts[visible].astype(np.float64)
            if visible_counts.size:
                graph['gene'].expression[np.flatnonzero(visible), 0] = torch.from_numpy(
                    np.log1p(10000 * visible_counts / visible_counts.sum()).astype(np.float32)
                )
            graph['cell'].bank_row = torch.tensor([index])
        graph['gene'].status = torch.full((len(local),), FUNCTIONAL, dtype=torch.long)
        graph['gene'].status[:len(ids)] = UNMASKED
        if self.visible_gene_budget is None:
            graph['gene'].expression[targets, 0] = 0
            graph['gene'].status[targets] = MASKED
            graph['gene'].is_target = graph['gene'].status == MASKED
            graph['gene'].target = torch.from_numpy(values[targets])
        else:
            graph['cell'].target_gene_id = torch.from_numpy(target_ids)
            graph['cell'].target_expression = torch.from_numpy(target_values)
            graph['cell'].target_count = torch.tensor([len(target_ids)], dtype=torch.long)
        for edge_type, pairs in edge_lists.items():
            graph[edge_type].edge_index = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()
        nodes, edges = len(local), sum(map(len, edge_lists.values()))
        if self.learned_selection:
            # Report the graph consumed by HGT after model-side selection.
            nodes = min(nodes, self.visible_gene_budget)
            edges = 2 * nodes
        graph.stats = torch.tensor([[
            detected_count, len(neighbours), len(candidates), len(retained), observed_pairs,
            len(retained) - observed_pairs, 1 + nodes, edges, 100 * len(retained) / max(1, len(candidates)),
        ]], dtype=torch.float64)
        return graph


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


class LearnedGeneSelector(nn.Module):
    def __init__(self, embedding_dim, budget):
        super().__init__()
        self.budget = budget
        width = 32
        self.project_gene = nn.Linear(embedding_dim + 1, width)
        self.project_summary = nn.Linear(width, width, bias=False)
        self.score = nn.Linear(width, 1, bias=False)

    def forward(self, embeddings, expression, owners, num_cells):
        features = self.project_gene(torch.cat((embeddings, expression), dim=-1))
        summary = scatter(features.float(), owners, dim=0, dim_size=num_cells, reduce='mean')
        scores = self.score(torch.tanh(features + self.project_summary(summary)[owners])).flatten().float()
        counts = torch.bincount(owners, minlength=num_cells)
        offsets = counts.cumsum(0) - counts

        # Sort by descending score and then group by cell, preserving score order
        # within each group. Ties retain the original gene order.
        order = torch.argsort(scores.detach(), descending=True, stable=True)
        order = order[torch.argsort(owners[order], stable=True)]
        rank = torch.arange(len(order), device=owners.device) - offsets[owners[order]]
        selected = order[rank < self.budget].sort().values

        # The hard forward pass has unit weights. During backpropagation, use a
        # centered sigmoid surrogate; rejected genes affect the per-cell center.
        center = scatter(scores, owners, dim=0, dim_size=num_cells, reduce='mean')
        chosen_owner = owners[selected]
        soft = torch.sigmoid(scores[selected] - center[chosen_owner])
        weights = 1 + (soft - soft.detach()) * (counts[chosen_owner] > self.budget)
        return selected, weights


class HGT(nn.Module):
    def __init__(self, num_genes, context_sizes, config):
        super().__init__()
        model = config['model']
        hidden = model['hidden_dim']
        embedding = config['nodes']['gene_embedding_dim']
        self.gene_embedding = nn.Embedding(num_genes, embedding)
        self.status_embedding = nn.Embedding(3, 16)
        self.gene_init = mlp(embedding + 17, hidden, hidden)
        self.cell_token = nn.Embedding(1, hidden)
        self.tissue_embedding = nn.Embedding(context_sizes[0], 16)
        self.disease_embedding = nn.Embedding(context_sizes[1], 16)
        self.context_init = mlp(32, hidden, hidden)
        metadata = (['cell', 'gene'], relations(config))
        self.layers = nn.ModuleList(
            HGTConv(hidden, hidden, metadata, heads=model['heads'])
            for _ in range(model['layers'])
        )
        self.norms = nn.ModuleList(nn.ModuleDict({
            name: nn.LayerNorm(hidden) if model['norm'] == 'layernorm' else nn.Identity()
            for name in metadata[0]
        }) for _ in self.layers)
        if not model['residual']:
            # In float32 sigmoid(20) is exactly 1, disabling PyG's gated skip.
            for layer in self.layers:
                for gate in layer.skip.values():
                    nn.init.constant_(gate, 20)
                    gate.requires_grad_(False)
        self.dropout = nn.Dropout(model['dropout'])
        self.decoder = mlp(hidden + embedding, hidden, 1)
        self.gene_selector = (LearnedGeneSelector(embedding, config['graph']['visible_gene_budget'])
                              if config['graph'].get('visible_gene_selection') == 'learned' else None)

    def initialize(self, gene_id, expression, status, context):
        gene = self.gene_init(torch.cat((
            self.gene_embedding(gene_id), expression, self.status_embedding(status)
        ), dim=-1))
        cell = self.cell_token.weight + self.context_init(torch.cat((
            self.tissue_embedding(context[:, 0]), self.disease_embedding(context[:, 1])
        ), dim=-1))
        return {'cell': cell, 'gene': gene}

    def encode(self, gene_id, expression, status, context, edges):
        if self.gene_selector is not None:
            owners = edges[GC][1]
            selected, weights = self.gene_selector(self.gene_embedding(gene_id), expression, owners, len(context))
            gene_id, expression, status = gene_id[selected], expression[selected], status[selected]
            cell_gene = torch.stack((owners[selected], torch.arange(len(selected), device=gene_id.device)))
            edges = {CG: cell_gene, GC: cell_gene.flip(0)}
        states = self.initialize(gene_id, expression, status, context)
        if self.gene_selector is not None:
            states['gene'] = states['gene'] * weights.to(states['gene'].dtype).unsqueeze(-1)
        for layer, norms in zip(self.layers, self.norms):
            messages = layer(states, edges)
            has_input = {name: torch.zeros(len(state), dtype=torch.bool, device=state.device)
                         for name, state in states.items()}
            for (_, _, destination), index in edges.items():
                has_input[destination][index[1]] = True
            for name, state in states.items():
                if name in messages:
                    update = self.dropout(messages[name])
                    update = norms[name](update)
                    states[name] = torch.where(has_input[name][:, None], update, state)
        return states['cell']

    def forward(self, batch):
        gene = batch['gene']
        cells = self.encode(gene.gene_id, gene.expression, gene.status,
                            batch['cell'].context, batch.edge_index_dict)
        target_store = batch['cell']
        if 'target_gene_id' in target_store:
            target_id = target_store.target_gene_id
            owner = torch.arange(len(cells), device=cells.device).repeat_interleave(
                target_store.target_count, output_size=target_id.numel())
        else:
            owner = gene.batch[gene.is_target]
            target_id = gene.gene_id[gene.is_target]
        return self.decode(cells, owner, target_id), owner, target_id

    def decode(self, cells, owner, target_id):
        return self.decoder(torch.cat((cells[owner], self.gene_embedding(target_id)), -1)).squeeze(-1)


def per_cell_mean(values, owner, size):
    totals = values.new_zeros(size).index_add_(0, owner, values.float())
    counts = torch.bincount(owner, minlength=size)
    return (totals / counts.clamp_min(1)).mean()


def reconstruction_loss(predictions, targets, owner, size, config):
    predictions = predictions.float()
    if config['type'] == 'huber':
        errors = F.huber_loss(predictions, targets, reduction='none', delta=config['huber_delta'])
    else:
        errors = (predictions - targets).square()
    return per_cell_mean(errors, owner, size)
