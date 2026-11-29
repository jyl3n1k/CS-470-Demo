"""Small inference-only sparse MoE layer, implemented with NumPy."""

from dataclasses import dataclass
import numpy as np


@dataclass
class RoutingResult:
    logits: np.ndarray
    gates: np.ndarray
    accepted: np.ndarray
    outputs: np.ndarray
    requested_load: np.ndarray
    executed_load: np.ndarray

    @property
    def expert_evaluations(self):
        return int(self.executed_load.sum())


class SparseMoE:
    """Two-layer ReLU experts; deterministic token-order capacity admission.

    Overflow routes are dropped without renormalizing surviving gate weights.
    The caller may add the returned layer output to the input as a residual.
    """

    def __init__(self, router_weights, input_weights, output_weights):
        self.router_weights = np.asarray(router_weights, dtype=float)
        self.input_weights = np.asarray(input_weights, dtype=float)
        self.output_weights = np.asarray(output_weights, dtype=float)
        if self.router_weights.ndim != 2 or self.input_weights.ndim != 3 or self.output_weights.ndim != 3:
            raise ValueError("Expected router [d,E], expert input [E,d,h], output [E,h,d].")
        dimension, experts = self.router_weights.shape
        if self.input_weights.shape[:2] != (experts, dimension) or self.output_weights.shape != (experts, self.input_weights.shape[2], dimension):
            raise ValueError("Router and expert weight dimensions do not match.")
        if not all(np.isfinite(weights).all() for weights in (self.router_weights, self.input_weights, self.output_weights)):
            raise ValueError("Weights must be finite.")

    @classmethod
    def create(cls, dimension=8, experts=8, hidden=16, seed=470):
        generator = np.random.default_rng(seed)
        # Identity routing makes each input coordinate an inspectable expert logit.
        if dimension != experts:
            raise ValueError("This demo's identity router requires dimension == experts.")
        return cls(np.eye(dimension),
                   generator.normal(0, 1 / np.sqrt(dimension), (experts, dimension, hidden)),
                   generator.normal(0, 1 / np.sqrt(hidden), (experts, hidden, dimension)))

    @property
    def parameter_count(self):
        return sum(weights.size for weights in (self.router_weights, self.input_weights, self.output_weights))

    def forward(self, tokens, k=2, capacity=None):
        tokens = np.asarray(tokens, dtype=float)
        experts = self.router_weights.shape[1]
        if tokens.ndim != 2 or tokens.shape[1] != self.router_weights.shape[0] or len(tokens) == 0:
            raise ValueError("Tokens must be a nonempty [N,d] matrix matching the router.")
        if not np.isfinite(tokens).all():
            raise ValueError("Tokens must be finite.")
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= experts:
            raise ValueError("k must be an integer between 1 and the expert count.")
        if capacity is not None and (isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)) or capacity < 0):
            raise ValueError("Capacity must be a nonnegative integer or None.")

        logits = tokens @ self.router_weights
        # Stable sorting breaks tied scores in favor of the lower expert index.
        selected = np.argsort(-logits, axis=1, kind="stable")[:, :k]
        selected_logits = np.take_along_axis(logits, selected, axis=1)
        probabilities = np.exp(selected_logits - selected_logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        gates = np.zeros_like(logits)
        np.put_along_axis(gates, selected, probabilities, axis=1)
        accepted = np.zeros_like(logits, dtype=bool)
        outputs = np.zeros_like(tokens)
        executed_load = np.zeros(experts, dtype=int)
        for token_index, token in enumerate(tokens):
            for expert_index in selected[token_index]:
                if capacity is not None and executed_load[expert_index] >= capacity:
                    continue
                hidden = np.maximum(0, token @ self.input_weights[expert_index])
                expert_output = hidden @ self.output_weights[expert_index]
                outputs[token_index] += gates[token_index, expert_index] * expert_output
                accepted[token_index, expert_index] = True
                executed_load[expert_index] += 1
        requested_load = np.bincount(selected.ravel(), minlength=experts)
        return RoutingResult(logits, gates, accepted, outputs, requested_load, executed_load)
