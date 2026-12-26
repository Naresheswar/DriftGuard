"""A graph neural network that scores one payment from the payments around it.

Every payment is a point. Links lead to earlier payments of the same customer, and to earlier
payments at the same merchant. The network looks two steps away:

    payment <- the merchant's recent payments <- what those customers did just before
    payment <- the customer's recent payments <- what happened at those merchants before

The true result of an earlier payment is shown only if it had arrived when the scored payment
was made. With `links=()` the same network sees the payment alone, which shows what links add.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

from driftguard.features.core import FEATURES
from driftguard.graph.neighbours import LINKS, NOBODY

# The second step leaves by the other kind of link; the same kind would find the same payments.
NEXT = {"customer": "merchant_known", "merchant": "customer", "merchant_known": "customer"}
LOGGED = ("amount", "tx_last_hour", "spend_last_hour", "minutes_since_last", "amount_vs_usual")
CODES = ("hour", "weekday", "mcc")
NUMBERS = tuple(f for f in FEATURES if f not in CODES)
LINK_FACTS = 4  # time gap, result known, was fraud, same customer


@dataclass
class Graph:
    """Everything the network may look at, kept on the graphics card."""

    numbers: torch.Tensor
    codes: torch.Tensor
    seconds: torch.Tensor
    customer: torch.Tensor
    fraud: torch.Tensor
    neighbours: dict[str, torch.Tensor]
    delay: int
    code_sizes: tuple[int, ...]


def make_graph(
    features: np.ndarray,
    seconds: np.ndarray,
    customer: np.ndarray,
    fraud: np.ndarray,
    neighbours: dict[str, np.ndarray],
    delay: int,
    fit: np.ndarray,
    device: str,
) -> Graph:
    """`features` in FEATURES order. Scaling and known codes come from the `fit` rows only."""
    index = {name: i for i, name in enumerate(FEATURES)}
    columns = []
    for name in NUMBERS:
        value = features[:, index[name]].astype(np.float32)
        missing = np.isnan(value)
        if name in LOGGED:
            value = np.sign(value) * np.log1p(np.abs(value))
        middle, spread = np.nanmean(value[fit]), np.nanstd(value[fit]) or 1.0
        columns.append(np.clip(np.where(missing, 0, (value - middle) / spread), -10, 10))
        if missing[fit].any():
            columns.append(missing.astype(np.float32))
    codes, sizes = [], []
    for name in CODES:
        value = features[:, index[name]].astype(np.int64)
        known = np.unique(value[fit])
        place = np.searchsorted(known, value).clip(max=len(known) - 1)
        codes.append(np.where(known[place] == value, place + 1, 0))  # 0 = never seen in training
        sizes.append(len(known) + 1)

    def move(array: np.ndarray, kind: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(array).to(device, kind)

    return Graph(
        numbers=move(np.stack(columns, 1), torch.float32),
        codes=move(np.stack(codes, 1), torch.int32),
        seconds=move(seconds, torch.int64),
        customer=move(customer, torch.int32),
        fraud=move(fraud, torch.bool),
        neighbours={k: move(v, torch.int32) for k, v in neighbours.items()},
        delay=delay,
        code_sizes=tuple(sizes),
    )


class PaymentNetwork(nn.Module):
    def __init__(
        self,
        graph: Graph,
        links: tuple[str, ...] = LINKS,
        width: int = 64,
        heads: int = 4,
        dropout: float = 0.1,
        second: int = 5,
    ):
        super().__init__()
        self.links, self.second = links, second
        self.embeddings = nn.ModuleList(nn.Embedding(n, 8) for n in graph.code_sizes)
        inputs = graph.numbers.shape[1] + 8 * len(CODES)
        self.encode = nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, width))

        def attention() -> nn.ModuleDict:
            return nn.ModuleDict(
                {
                    name: GATv2Conv(
                        width, width // heads, heads, edge_dim=LINK_FACTS, add_self_loops=False
                    )
                    for name in links
                }
            )

        self.near, self.far = attention(), attention()
        self.decide = nn.Sequential(
            nn.Linear(width * (1 + len(links)), width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )

    def describe(self, graph: Graph, rows: torch.Tensor) -> torch.Tensor:
        codes = graph.codes[rows].long()
        parts = [layer(codes[:, i]) for i, layer in enumerate(self.embeddings)]
        return self.encode(torch.cat([graph.numbers[rows], *parts], 1))

    @staticmethod
    def gather(
        graph: Graph, rows: torch.Tensor, scored: torch.Tensor, link: str, count: int | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Linked payments of `rows`, which row each belongs to, and facts about each link.

        `scored` is the payment being decided on, whose moment sets what may be known.
        """
        found = graph.neighbours[link][rows, :count]
        owner, slot = torch.nonzero(found != NOBODY, as_tuple=True)
        other, target = found[owner, slot].long(), scored[owner]
        gap = graph.seconds[target] - graph.seconds[other]
        known = gap >= graph.delay
        facts = torch.stack(
            [
                torch.log1p(gap.float()) / 10,
                known.float(),
                (known & graph.fraud[other]).float(),
                (graph.customer[other] == graph.customer[target]).float(),
            ],
            1,
        )
        return other, owner, facts

    @staticmethod
    def attend(layer: GATv2Conv, source, target, owner, facts) -> torch.Tensor:
        edges = torch.stack([torch.arange(len(owner), device=owner.device), owner])
        return layer((source, target), edges, facts)

    def forward(self, graph: Graph, rows: torch.Tensor) -> torch.Tensor:
        me = self.describe(graph, rows)
        parts = [me]
        for link in self.links:
            near, owner, facts = self.gather(graph, rows, rows, link, None)
            hidden = self.describe(graph, near)
            far, far_owner, far_facts = self.gather(
                graph, near, rows[owner], NEXT[link], self.second
            )
            hidden = hidden + self.attend(
                self.far[link], self.describe(graph, far), hidden, far_owner, far_facts
            )
            parts.append(self.attend(self.near[link], hidden, me, owner, facts))
        return self.decide(torch.cat(parts, 1)).squeeze(1)


@torch.no_grad()
def scores(network: PaymentNetwork, graph: Graph, rows: np.ndarray, batch: int = 4096):
    """Raw scores for the given row numbers."""
    network.eval()
    where = torch.as_tensor(rows.astype(np.int64), device=graph.seconds.device)
    return torch.cat([network(graph, part) for part in where.split(batch)]).double().cpu().numpy()


def train(
    graph: Graph,
    rows: np.ndarray,
    settings: dict,
    seed: int,
    epochs: int,
    after_epoch=None,
) -> PaymentNetwork:
    """Each epoch shows every fraud and a fresh random sample of honest payments.

    Leaving out honest payments raises the raw scores. Platt scaling undoes that afterwards, as it
    does for the other models. `after_epoch(network, number)` may return True to stop early.
    """
    torch.manual_seed(seed)
    device = graph.seconds.device
    shape = {k: settings[k] for k in ("links", "width", "dropout") if k in settings}
    network = PaymentNetwork(graph, **shape).to(device)
    optimiser = torch.optim.AdamW(
        network.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    where = torch.as_tensor(rows.astype(np.int64), device=device)
    fraud, honest = where[graph.fraud[where]], where[~graph.fraud[where]]
    weight = torch.tensor(settings["fraud_weight"], device=device)
    for epoch in range(1, epochs + 1):
        network.train()
        picked = honest[torch.randint(len(honest), (settings["honest_rows"],), device=device)]
        shown = torch.cat([fraud, picked])
        for part in shown[torch.randperm(len(shown), device=device)].split(1024):
            loss = nn.functional.binary_cross_entropy_with_logits(
                network(graph, part), graph.fraud[part].float(), pos_weight=weight
            )
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimiser.step()
        if after_epoch and after_epoch(network, epoch):
            break
    return network
