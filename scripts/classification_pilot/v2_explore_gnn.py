"""Compare walk pooling and graph message passing with sample-isolated fits."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .binary_data import Cohort, SEED, fit_sample
from .inputs import write_json
from .train import batches, seed_training
from .v2_explore_data import ABSOLUTE_SUMMARY, RELATIVE_NODES, contexts, load_cache


CONFIGS = {"walk_set": (False, False), "walk_gnn": (True, False), "walk_gnn_relative": (True, True)}
BATCH, EPOCHS, WIDTH = 128, 12, 48


def normalized(data, fit):
    mean = data[fit].mean(axis=0, dtype=np.float64).astype(np.float32)
    spread = np.maximum(1e-5, data[fit].std(axis=0, dtype=np.float64)).astype(np.float32)
    return np.clip((data - mean) / spread, -8, 8), {"mean": mean.tolist(), "std": spread.tolist()}


@dataclass
class GraphBatch:
    x: torch.Tensor
    index: torch.Tensor
    endpoints: torch.Tensor
    edges: torch.Tensor
    summary: torch.Tensor
    length_weight: torch.Tensor


class GraphBatches:
    def __init__(self, data, train, relative, messages, device):
        self.node_ptr, self.edge_ptr = data["node_ptr"], data["edge_ptr"]
        self.device = device
        self.messages = messages
        node_training = np.repeat(np.isin(np.arange(len(data["summaries"])), train), np.diff(self.node_ptr))
        self.length_weight = data["nodes"][:, 3:4]
        inputs = data["nodes"][:, RELATIVE_NODES] if relative else data["nodes"]
        summaries = data["summaries"][:, ABSOLUTE_SUMMARY:] if relative else data["summaries"]
        self.nodes, self.node_norm = normalized(inputs, node_training)
        self.summary, self.summary_norm = normalized(summaries, train)
        self.edges, self.edge_attr = data["edges"], data["edge_attr"]

    def batch(self, indices):
        left, right = self.node_ptr[indices], self.node_ptr[indices + 1]
        sizes = right - left
        row_ptr = np.r_[0, np.cumsum(sizes)]
        nodes = np.concatenate([np.arange(a, b) for a, b in zip(left, right, strict=True)])
        if self.messages:
            pairs = zip(self.edge_ptr[indices], self.edge_ptr[indices + 1], row_ptr[:-1], strict=True)
            endpoints = np.concatenate([self.edges[l:r] + offset for l, r, offset in pairs]).T
            features = np.concatenate([self.edge_attr[l:r] for l, r in zip(self.edge_ptr[indices], self.edge_ptr[indices + 1], strict=True)])
        else:
            endpoints = np.empty((2, 0), dtype=np.int64)
            features = np.empty((0, 2), dtype=np.float32)
        return GraphBatch(*(torch.as_tensor(x, device=self.device) for x in
                            (self.nodes[nodes], np.repeat(np.arange(len(indices)), sizes), endpoints,
                             features, self.summary[indices], self.length_weight[nodes])))


class MessageLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(WIDTH + 2, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.update = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.SiLU(), nn.Dropout(.10), nn.Linear(WIDTH, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, nodes, endpoints, edge):
        source, target = endpoints
        values = self.message(torch.cat((nodes[source], edge), dim=1))
        summed = torch.zeros_like(nodes).index_add_(0, target, values)
        count = nodes.new_zeros((len(nodes), 1)).index_add_(0, target, nodes.new_ones((len(target), 1)))
        return self.norm(nodes + self.update(torch.cat((nodes, summed / count.clamp_min(1)), dim=1)))


class WalkClassifier(nn.Module):
    def __init__(self, node_width, graph_width, messages):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(node_width, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH))
        self.layers = nn.ModuleList(MessageLayer() for _ in range(3 if messages else 0))
        self.global_branch = nn.Sequential(nn.Linear(graph_width, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
        self.output = nn.Sequential(nn.Linear(4 * WIDTH, WIDTH), nn.SiLU(), nn.Dropout(.18), nn.Linear(WIDTH, 1))

    def forward(self, data):
        nodes = self.embed(data.x)
        for layer in self.layers:
            nodes = layer(nodes, data.endpoints, data.edges)
        k = len(data.summary)
        groups = data.index
        result = nodes.new_zeros((k, WIDTH))
        total = result.index_add(0, groups, nodes)
        weight = nodes.new_zeros((k, 1)).index_add_(0, groups, nodes.new_ones((len(nodes), 1)))
        average = total / weight.clamp_min(1)
        weighted = result.index_add(0, groups, nodes * data.length_weight)
        best = torch.full_like(result, -torch.inf).scatter_reduce(0, groups[:, None].expand_as(nodes), nodes,
                                                                 reduce="amax", include_self=False)
        return self.output(torch.cat((average, weighted, best, self.global_branch(data.summary)), dim=1)).flatten()


@torch.inference_mode()
def score(model, graph, indices):
    model.eval()
    return np.concatenate([model(graph.batch(ix)).sigmoid().cpu().numpy() for ix in batches(indices, BATCH)])


def fit(cohort, out, data, context, partitions, model_name, device):
    train, validation, test = partitions
    output = out / context
    output.mkdir(exist_ok=True)
    file = output / f"{model_name}.npz"
    if file.exists() and file.with_suffix(".json").exists():
        print(f"Skip completed {context} {model_name}", flush=True)
        return
    rng = seed_training(SEED)
    messages, relative = CONFIGS[model_name]
    graph = GraphBatches(data, train, relative, messages, device)
    model = WalkClassifier(graph.nodes.shape[1], graph.summary.shape[1], messages).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00012)
    target = torch.as_tensor(cohort.y, dtype=torch.float32, device=device)
    started = time.perf_counter()
    losses = []
    for epoch in range(EPOCHS):
        sampled, weight = fit_sample(cohort.codes[train], "sqrt", rng)
        weight = torch.as_tensor(weight, dtype=torch.float32, device=device)
        model.train()
        total = torch.zeros((), device=device)
        for batch in batches(sampled, BATCH):
            idx = train[batch]
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(graph.batch(idx)), target[idx], weight=weight[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
            total += loss.detach() * len(batch)
        schedule.step()
        losses.append(float(total) / len(sampled))
        if (epoch + 1) % 4 == 0:
            print(f"{context} {model_name} | epoch {epoch+1}/{EPOCHS} | loss {losses[-1]:.4f}", flush=True)
    val = score(model, graph, validation)
    durations = []
    for _ in range(3):
        began = time.perf_counter()
        held = score(model, graph, test)
        durations.append(time.perf_counter() - began)
    if not np.isfinite(val).all() or not np.isfinite(held).all():
        raise ValueError("Non-finite graph predictions")
    np.savez(file, validation=val, test=held, validation_idx=validation, test_idx=test,
             manifest_sha256=cohort.digest)
    torch.save({"state_dict": model.state_dict(), "messages": messages, "relative": relative,
                "manifest_sha256": cohort.digest, "node_normalization": graph.node_norm,
                "summary_normalization": graph.summary_norm}, file.with_suffix(".pt"))
    write_json(file.with_suffix(".json"), {"model": model_name, "context": context, "device": str(device),
               "epoch_losses": losses, "fit_seconds": time.perf_counter() - started,
               "test_candidates": len(test), "batch": BATCH, "prediction_median_seconds": float(np.median(durations))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cohort = Cohort(args.data / "classification-pilot-staging")
    data = load_cache(args.out, cohort)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for context, partitions in contexts(cohort):
        for name in CONFIGS:
            fit(cohort, args.out, data, context, partitions, name, device)


if __name__ == "__main__":
    main()
