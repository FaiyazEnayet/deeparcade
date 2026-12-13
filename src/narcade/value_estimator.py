"""Frozen CNN value estimator for value-guided search (R-08 part 2).

The estimator predicts the R-08 contract value of a live 12x12 state:
the discounted future food count at gamma 0.95, the same quantity
the MCTS greedy rollout accumulates. It is trained by regression on
return-to-go targets from train-namespace trajectories only, then
frozen behind the part 1 manifest format before any held-out episode
is read. Nothing here activates by default and no shipped tier uses
it; the ablation in ``scripts/r08_value_search_ablation.py`` is its
only consumer.

Training distribution, declared before training and not tuned on
held-out data: trajectories are played by the greedy heuristic with
safe exploration (with probability 0.10 a uniform non-lethal action
instead of the greedy one), capped at the study's 300 steps. The
return-to-go of that behavior policy is the regression target, so
the estimator learns the value of roughly greedy play, which is the
quantity a greedy rollout estimates by simulation. The hybrid arm
therefore tests replacing simulated greedy rollouts with a learned
estimate of the same thing, at matched simulator calls.

Encoding: the R-01 "age" encoder (head, body, food, tail position
and normalized time-to-vacate planes plus heading one-hot), because
leaf states deep in a tree are long-body states where the vacancy
schedule decides which moves stay legal. The age plane is quantized
to a 1/255 grid in training and inference alike, so the stored
training tensors are exact uint8 and the frozen estimator sees the
same encoding it was trained on.

Architecture: the same small CNN trunk shape as the DA8 Q-network
(two 3x3 convolutions, adaptive pooling to 2x2, heading conditioning,
one hidden layer), with a single value output instead of three
Q-values. One configuration, trained once; there is no model
selection on validation or test.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .experiment_seeds import check_split_use, episode_keys
from .models import cnn_encoder_for, cnn_weights_sha256
from .policies import GreedyPolicy
from .snake import DIRS, LEFT, RIGHT, STRAIGHT, SnakeEnv
from .value_search import (
    BOARD,
    EPISODE_MAX_STEPS,
    GAMMA,
    HYBRID_LABEL,
    TRAIN_FIT_COUNT,
    TRAIN_FIT_START,
    TRAIN_HOLDOUT_COUNT,
    TRAIN_HOLDOUT_START,
    VALUE_MANIFEST_KIND,
    VALUE_MANIFEST_SCHEMA_VERSION,
    VALUE_UNITS,
    clip_value,
    discounted_returns_to_go,
    validate_value_manifest,
)

ENCODER_VARIANT = "age"
CHANNELS = (16, 32)
POOL_SIZE = 2
HIDDEN = 64
EXPLORATION_EPSILON = 0.10
TRAIN_SEED = 12345
EPOCHS = 5
BATCH_SIZE = 256
LEARNING_RATE = 1e-3

CHECKPOINT_KIND = "deeparcade-value-estimator-checkpoint"
CHECKPOINT_SCHEMA_VERSION = 1


class ValueEstimatorError(ValueError):
    """A checkpoint document is malformed, unsupported or corrupt.
    Raised before any tensor is built, so a bad artifact fails
    closed instead of guiding search with wrong weights."""


def _state_view(body, food, heading):
    return SimpleNamespace(width=BOARD, height=BOARD, body=list(body),
                           food=food, heading=heading)


def encode_value_state(body, food, heading):
    """Encode one live state for the estimator.

    Returns (spatial uint8 (5, 12, 12) on the 1/255 grid, heading
    float32 (4,)). The same quantization is applied in training and
    inference, so the two encodings are identical by construction.
    """
    encode, _ = cnn_encoder_for(ENCODER_VARIANT)
    spatial, heading_one_hot = encode(_state_view(body, food, heading))
    quantized = np.rint(spatial * 255.0).astype(np.uint8)
    return quantized, heading_one_hot


class ValueNet(nn.Module):
    """Small CNN value network: spatial planes plus heading to one
    contract-value prediction."""

    def __init__(self, channels=CHANNELS, pool_size=POOL_SIZE,
                 hidden=HIDDEN):
        super().__init__()
        _, in_channels = cnn_encoder_for(ENCODER_VARIANT)
        self.channels = tuple(channels)
        self.pool_size = pool_size
        self.hidden = hidden
        self.convs = nn.ModuleList()
        for out_channels in self.channels:
            self.convs.append(
                nn.Conv2d(in_channels, out_channels, 3, padding=1))
            in_channels = out_channels
        features = self.channels[-1] * pool_size * pool_size
        self.head1 = nn.Linear(features + 4, hidden)
        self.head2 = nn.Linear(hidden, 1)

    def forward(self, spatial, heading):
        x = spatial
        for conv in self.convs:
            x = F.relu(conv(x))
        x = F.adaptive_avg_pool2d(
            x, (self.pool_size, self.pool_size)).flatten(1)
        x = torch.cat([x, heading], dim=1)
        return self.head2(F.relu(self.head1(x))).squeeze(1)

    def config_dict(self):
        return {
            "encoder_variant": ENCODER_VARIANT,
            "channels": list(self.channels),
            "pool_size": self.pool_size,
            "hidden": self.hidden,
        }


def _safe_actions(env):
    """Relative actions that do not die on this step, by the engine
    rules: the tail vacates unless the move eats."""
    hr, hc = env.body[-1]
    body = set(env.body)
    safe = []
    for action in (STRAIGHT, LEFT, RIGHT):
        heading = env.heading
        if action == LEFT:
            heading = (heading + 3) % 4
        elif action == RIGHT:
            heading = (heading + 1) % 4
        dr, dc = DIRS[heading]
        nr, nc = hr + dr, hc + dc
        occupied = body if (nr, nc) == env.food else body - {env.body[0]}
        if 0 <= nr < env.height and 0 <= nc < env.width \
                and (nr, nc) not in occupied:
            safe.append(action)
    return safe


def generate_trajectories(start, count):
    """Play train-namespace behavior trajectories and build targets.

    Returns (spatial uint8 array, heading float32 array, targets
    float32 array, stats). Only the train namespace may generate
    training data; the split protocol gate enforces it. Each episode
    is a fresh environment from its constructor opening and a fresh
    exploration stream from its policy key, so the dataset is a pure
    function of (start, count).
    """
    check_split_use("train", "training")
    greedy = GreedyPolicy()
    spatial_rows, heading_rows, target_rows = [], [], []
    scores, steps = [], []
    for key in episode_keys("train", start, count):
        env = SnakeEnv(width=BOARD, height=BOARD, seed=key.env_key,
                       max_steps=EPISODE_MAX_STEPS)
        rng = random.Random(key.policy_key)
        episode_spatial, episode_heading, ate_flags = [], [], []
        while not env.done:
            spatial, heading = encode_value_state(
                tuple(env.body), env.food, env.heading)
            episode_spatial.append(spatial)
            episode_heading.append(heading)
            if rng.random() < EXPLORATION_EPSILON:
                safe = _safe_actions(env)
                action = rng.choice(safe) if safe else greedy.act(env)
            else:
                action = greedy.act(env)
            before = env.score
            env.step(action)
            ate_flags.append(env.score > before)
        spatial_rows.extend(episode_spatial)
        heading_rows.extend(episode_heading)
        target_rows.extend(discounted_returns_to_go(ate_flags, GAMMA))
        scores.append(env.score)
        steps.append(env.steps)
    spatial = np.stack(spatial_rows)
    heading = np.stack(heading_rows).astype(np.float32)
    targets = np.asarray(target_rows, dtype=np.float32)
    stats = {
        "episodes": count,
        "samples": int(targets.shape[0]),
        "mean_score": sum(scores) / len(scores),
        "mean_steps": sum(steps) / len(steps),
        "mean_target": float(targets.mean()),
    }
    return spatial, heading, targets, stats


def dataset_sha256(spatial, heading, targets):
    """Hash the exact training tensors, in generation order."""
    digest = hashlib.sha256()
    digest.update(spatial.tobytes())
    digest.update(heading.tobytes())
    digest.update(targets.tobytes())
    return digest.hexdigest()


def _batch_tensors(spatial, heading, targets, indices):
    x = torch.from_numpy(
        spatial[indices].astype(np.float32) / 255.0)
    h = torch.from_numpy(heading[indices])
    y = torch.from_numpy(targets[indices])
    return x, h, y


def _evaluate(net, spatial, heading, targets):
    net.eval()
    squared, absolute = 0.0, 0.0
    with torch.no_grad():
        for start in range(0, len(targets), 1024):
            indices = np.arange(start, min(start + 1024, len(targets)))
            x, h, y = _batch_tensors(spatial, heading, targets, indices)
            error = net(x, h) - y
            squared += float((error * error).sum())
            absolute += float(error.abs().sum())
    mean = float(targets.mean())
    return {
        "mse": squared / len(targets),
        "mae": absolute / len(targets),
        "mean_predictor_mse": float(((targets - mean) ** 2).mean()),
        "mean_target": mean,
    }


def train_value_estimator(fit_start=TRAIN_FIT_START,
                          fit_count=TRAIN_FIT_COUNT,
                          holdout_start=TRAIN_HOLDOUT_START,
                          holdout_count=TRAIN_HOLDOUT_COUNT,
                          epochs=EPOCHS, seed=TRAIN_SEED):
    """Train the one declared configuration on train trajectories.

    The internal holdout is a later slice of the train namespace,
    used only to report generalization inside the training
    distribution; it never fits weights and it is not a held-out
    study split. Returns (net, record) where record carries the data
    hash, per-epoch losses and holdout metrics for the manifest.
    """
    torch.manual_seed(seed)
    spatial, heading, targets, fit_stats = generate_trajectories(
        fit_start, fit_count)
    hold_spatial, hold_heading, hold_targets, hold_stats = \
        generate_trajectories(holdout_start, holdout_count)
    net = ValueNet()
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    shuffle = torch.Generator().manual_seed(seed)
    epoch_losses = []
    for _ in range(epochs):
        net.train()
        order = torch.randperm(len(targets), generator=shuffle).numpy()
        total, seen = 0.0, 0
        for start in range(0, len(order), BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            x, h, y = _batch_tensors(spatial, heading, targets, indices)
            optimizer.zero_grad()
            loss = F.mse_loss(net(x, h), y)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
            seen += len(indices)
        epoch_losses.append(total / seen)
    record = {
        "training_data_sha256": dataset_sha256(spatial, heading, targets),
        "fit": {"start": fit_start, "count": fit_count, **fit_stats},
        "internal_holdout": {
            "start": holdout_start, "count": holdout_count,
            **hold_stats,
            **_evaluate(net, hold_spatial, hold_heading, hold_targets),
        },
        "fit_metrics": _evaluate(net, spatial, heading, targets),
        "epoch_losses": epoch_losses,
        "hyperparameters": {
            "behavior_policy": (
                "greedy heuristic with safe exploration: uniform "
                "non-lethal action with probability "
                f"{EXPLORATION_EPSILON}"),
            "exploration_epsilon": EXPLORATION_EPSILON,
            "encoder_variant": ENCODER_VARIANT,
            "channels": list(CHANNELS),
            "pool_size": POOL_SIZE,
            "hidden": HIDDEN,
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "loss": "MSE on discounted return-to-go",
            "seed": seed,
        },
    }
    net.eval()
    return net, record


def export_value_checkpoint(net):
    """Export the frozen weights as a versioned JSON document."""
    layers = [{
        "name": name,
        "shape": list(tensor.shape),
        "values": tensor.detach().cpu().tolist(),
    } for name, tensor in net.state_dict().items()]
    doc = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "kind": CHECKPOINT_KIND,
        "label": HYBRID_LABEL,
        "value_units": VALUE_UNITS,
        "gamma": GAMMA,
        "config": net.config_dict(),
        "layers": layers,
        "weights_sha256": cnn_weights_sha256(layers),
    }
    validate_value_checkpoint(doc)
    return doc


def validate_value_checkpoint(doc):
    """Validate a checkpoint document before any tensor is built:
    kind, schema, label, units, gamma, exact layer shapes for the
    recorded config, finite values and the weights hash."""
    if not isinstance(doc, dict):
        raise ValueEstimatorError("value checkpoint must be a JSON object")
    if doc.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueEstimatorError(
            f"unsupported value checkpoint schema_version "
            f"{doc.get('schema_version')!r}")
    if doc.get("kind") != CHECKPOINT_KIND:
        raise ValueEstimatorError(
            f"value checkpoint kind {doc.get('kind')!r} != "
            f"{CHECKPOINT_KIND!r}")
    if doc.get("label") != HYBRID_LABEL:
        raise ValueEstimatorError(
            f"value checkpoint label must be {HYBRID_LABEL!r}")
    if doc.get("value_units") != VALUE_UNITS or doc.get("gamma") != GAMMA:
        raise ValueEstimatorError(
            "value checkpoint must predict the contract value at "
            f"gamma {GAMMA}")
    config = doc.get("config") or {}
    if config.get("encoder_variant") != ENCODER_VARIANT:
        raise ValueEstimatorError(
            f"value checkpoint encoder_variant must be "
            f"{ENCODER_VARIANT!r}, got {config.get('encoder_variant')!r}")
    try:
        expected = ValueNet(channels=tuple(config["channels"]),
                            pool_size=config["pool_size"],
                            hidden=config["hidden"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueEstimatorError(
            f"invalid value checkpoint config: {error}") from error
    layers = doc.get("layers")
    if not isinstance(layers, list):
        raise ValueEstimatorError("value checkpoint layers must be a list")
    expected_shapes = {name: list(tensor.shape)
                       for name, tensor in expected.state_dict().items()}
    if [layer.get("name") if isinstance(layer, dict) else None
            for layer in layers] != list(expected_shapes):
        raise ValueEstimatorError(
            "value checkpoint layer names do not match its config")
    for layer in layers:
        if set(layer.keys()) != {"name", "shape", "values"}:
            raise ValueEstimatorError(
                f"layer {layer.get('name')!r} must hold exactly keys "
                "'name', 'shape', 'values'")
        values = np.asarray(layer["values"], dtype=np.float64)
        if layer["shape"] != expected_shapes[layer["name"]] \
                or list(values.shape) != layer["shape"] \
                or not np.isfinite(values).all():
            raise ValueEstimatorError(
                f"layer {layer['name']!r} shape or values are invalid")
    if doc.get("weights_sha256") != cnn_weights_sha256(layers):
        raise ValueEstimatorError(
            "value checkpoint weights_sha256 does not match the "
            "weights payload; the document is corrupt or tampered")
    return doc


def load_value_checkpoint(source):
    """Strict inverse of the export: document or path to an eval-mode
    ValueNet. Validation runs before any tensor is built."""
    if isinstance(source, (str, os.PathLike)):
        with open(source, encoding="utf-8") as handle:
            doc = json.load(handle)
    else:
        doc = source
    validate_value_checkpoint(doc)
    config = doc["config"]
    net = ValueNet(channels=tuple(config["channels"]),
                   pool_size=config["pool_size"], hidden=config["hidden"])
    state = {layer["name"]: torch.from_numpy(
        np.asarray(layer["values"], dtype=np.float32))
        for layer in doc["layers"]}
    net.load_state_dict(state)
    net.eval()
    return net, doc


class FrozenValueEstimator:
    """Callable value_fn over live states, from a frozen checkpoint.

    Predictions are clipped to the contract range. The estimator is
    read-only: it holds an eval-mode network and no training state,
    so calling it during held-out play cannot change it.
    """

    def __init__(self, source):
        self.net, self.checkpoint = load_value_checkpoint(source)
        self.weights_sha256 = self.checkpoint["weights_sha256"]

    def __call__(self, body, food, heading, walls, width, height):
        if (width, height) != (BOARD, BOARD):
            raise ValueEstimatorError(
                f"value estimator was trained on {BOARD}x{BOARD}, "
                f"got {width}x{height}")
        if food is None:
            return 0.0
        spatial, heading_one_hot = encode_value_state(body, food, heading)
        x = torch.from_numpy(
            spatial.astype(np.float32)[None] / 255.0)
        h = torch.from_numpy(heading_one_hot[None])
        with torch.no_grad():
            prediction = float(self.net(x, h)[0])
        if not math.isfinite(prediction):
            raise ValueEstimatorError(
                f"value estimator predicted {prediction!r}")
        return clip_value(prediction)


def build_value_manifest(checkpoint_doc, training_record):
    """Assemble and validate the frozen-estimator manifest.

    The manifest is the contract part 1 defined: frozen, contract
    units and gamma, real checkpoint and training-data hashes, and a
    training record inside the train namespace. The full training
    record rides along so the artifact states how it was made.
    """
    validate_value_checkpoint(checkpoint_doc)
    fit = training_record["fit"]
    manifest = {
        "kind": VALUE_MANIFEST_KIND,
        "schema_version": VALUE_MANIFEST_SCHEMA_VERSION,
        "label": HYBRID_LABEL,
        "frozen": True,
        "value_units": VALUE_UNITS,
        "gamma": GAMMA,
        "encoder_variant": ENCODER_VARIANT,
        "board": [BOARD, BOARD],
        "checkpoint_sha256": checkpoint_doc["weights_sha256"],
        "training_data_sha256": training_record["training_data_sha256"],
        "training": {
            "namespace": "train",
            "start": fit["start"],
            "count": fit["count"],
        },
        "training_record": training_record,
    }
    validate_value_manifest(manifest)
    return manifest
