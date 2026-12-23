"""Train and validate downstream refiners on features from the frozen Transformer."""

from __future__ import annotations

from contextlib import nullcontext
import time

import numpy as np
import torch

from src.pipeline.block_loader import BlockLoader, training_loader_settings
from src.pipeline.experiment_config import seed_everything
from src.pipeline.checkpoints import EpochCheckpoint, save_atomic, training_state
from src.pipeline.data import write_json_atomic
from src.pipeline.feature_cache import FeatureCaches
from src.models.multi_task_losses import classification_class_weights
from src.models.lr_scheduler import create_lr_scheduler, step_lr_scheduler
from src.evaluation.jet_metrics import probability_metrics
from src.models.extra_refiners import graph_options
from src.models.downstream_refiners import fit_normalization, refiner_type, resolve_graph_config
from src.pipeline.training_support import choose_device, create_tensorboard_writer, save_history_csv


def train_downstream(study, run, recipe, downstream_seed, *, skip_complete):
    """Train one refiner initialization using the corresponding frozen Transformer caches."""
    refiner = refiner_type(recipe)
    config = study.refiners[refiner.config_key]
    output = study.downstream_directory(run, recipe, downstream_seed)
    marker = output / refiner.last_checkpoint
    status = training_state(marker)
    if status == "complete":
        if skip_complete:
            print(f"skip completed refiner: {output}")
            return
        raise FileExistsError(f"Completed refiner already exists: {output}")
    # Claim the directory before writing any artifacts.
    output.mkdir(parents=True, exist_ok=status == "resume")

    caches = FeatureCaches(study, run)
    train_cache, val_cache = (caches.frozen(split) for split in ("b_train", "b_val"))
    columns = train_cache.recipe_columns(recipe)
    names = train_cache.recipe_names(recipe)
    if not np.array_equal(columns, val_cache.recipe_columns(recipe)) or names != val_cache.recipe_names(recipe):
        raise ValueError(f"{recipe}: B-train/B-val feature schema mismatch")
    mean, std = fit_normalization(train_cache, columns)
    if status == "missing":
        np.savez(output / "normalization.npz", mean=mean, std=std)

    train_graph = val_graph = graph_metadata = None
    if refiner.is_graph:
        train_graph, val_graph = (caches.graph(split) for split in ("b_train", "b_val"))
        if train_graph.track_embedding.shape[-1] != val_graph.track_embedding.shape[-1]:
            raise ValueError("B-train/B-val graph embedding dimension mismatch")
        graph_metadata = {
            "requested_config": config,
            "graph_train_cache": train_graph.manifest,
            "graph_validation_cache": val_graph.manifest,
        }
        config = resolve_graph_config(graph_options(config, recipe), train_graph)
    description = refiner.describe(recipe, columns, names, config, train_graph)
    if status == "missing":
        write_json_atomic(output / "model.json", description)

    device = choose_device(config)
    seed_everything(downstream_seed, [device.index] if device.type == "cuda" else ())
    options = {"recipe": recipe, "batch_size": config["batch_size"], "num_workers": config.get("num_workers", 0)}
    loading = training_loader_settings(device, marker)
    print(f"recipe={recipe} downstream_seed={downstream_seed} data_loading={loading}", flush=True)
    if loading["strategy"] == "gpu_block_shuffle":
        train_loader = BlockLoader(
            refiner.training_arrays(train_cache, columns, train_graph, recipe),
            device=device, batch_size=config["batch_size"], seed=downstream_seed,
            block_size=loading["block_size"], num_buffers=loading["num_buffers"])
    else:
        train_loader = refiner.create_loader(
            train_cache, columns, train_graph, shuffle=True, seed=downstream_seed, **options)
    val_loader = refiner.create_loader(
        val_cache, columns, val_graph, shuffle=False, seed=downstream_seed + 1000, **options)
    model = refiner.build(description, mean, std).to(device)
    _fit_refiner(
        study, run, recipe, downstream_seed, output=output, refiner=refiner,
        model=model, config=config, device=device,
        training=(train_loader, train_cache), validation=(val_loader, val_cache),
        batch_inputs=refiner.batch_inputs, graph_metadata=graph_metadata, loading=loading)


def _fit_refiner(study, run, recipe, downstream_seed, *, output, refiner, model,
                 config, device, training, validation, batch_inputs, graph_metadata, loading):
    """Fit the prepared model and publish the last checkpoint after validation."""
    graph = refiner.is_graph
    checkpoint = output / refiner.best_checkpoint
    marker = output / refiner.last_checkpoint
    train_loader, train_cache = training
    val_loader, val_cache = validation
    parameters = sum(parameter.numel() for parameter in model.parameters())
    log = (f"{'graph' if graph else 'DNN'} upstream_seed={run.seed} "
           f"downstream_seed={downstream_seed} recipe={recipe}")
    print(f"{log} parameters={parameters:,}")

    criterion = torch.nn.CrossEntropyLoss(weight=classification_class_weights(
        config["loss"]["class_weights"], 3, device))
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config.get("weight_decay", 0.0))
    scheduler, settings = create_lr_scheduler(optimiser, config.get("lr_scheduler"), default_patience=4)
    scheduler_metadata = {"config": settings, "metric": "b_val.weighted_cross_entropy"}
    identity = {"upstream_seed": run.seed, "downstream_seed": downstream_seed, "recipe": recipe,
                "loss": config["loss"], "lr_scheduler": scheduler_metadata}

    tensorboard = config.get("tensorboard", {})
    tensorboard_directory = output / tensorboard.get("subdir", "tensorboard")
    writer = create_tensorboard_writer(tensorboard_directory) if tensorboard.get("enabled", True) else None
    checkpoint_identity = [study.source_sha256, identity, config, train_cache.manifest,
                           val_cache.manifest, graph_metadata, device.type]
    if loading["strategy"] == "gpu_block_shuffle":
        checkpoint_identity.append({"data_loading": loading})
    progress = EpochCheckpoint(
        marker, checkpoint_identity,
        model, optimiser, scheduler, (train_loader, val_loader), device)
    training_started = time.perf_counter()
    try:
        history = progress.restore()
        best_epoch = history[-1]["best_epoch_so_far"] if history else None
        best = history[best_epoch - 1]["val_cross_entropy"] if best_epoch else float("inf")
        stale = len(history) - (best_epoch or 0)
        if history and history[-1]["saved_best"]:
            save_atomic(checkpoint, model.state_dict())
        previous_seconds = sum(row["epoch_seconds"] for row in history)
        for epoch in range(len(history) + 1, config["epochs"] + 1):
            if stale >= config["early_stopping_patience"]:
                break
            started = time.perf_counter()
            train = _run_epoch(model, train_loader, device, criterion, batch_inputs, optimiser=optimiser)
            val = evaluate_refiner(model, val_loader, device, criterion=criterion,
                                   batch_inputs=batch_inputs, collect=False)
            lr_update = step_lr_scheduler(optimiser, scheduler, val["loss"])
            improved = val["loss"] < best
            if improved:
                best, stale, best_epoch = val["loss"], 0, epoch
            else:
                stale += 1
            elapsed = {"epoch_seconds": time.perf_counter() - started}
            # Preserve the column order in each trainer's existing CSV.
            epoch_stats = {**elapsed, **lr_update} if graph else {**lr_update, **elapsed}
            row = {
                "epoch": epoch, **epoch_stats, "train_samples": train["samples"],
                "train_cross_entropy": train["loss"], "train_accuracy": train["accuracy"],
                "val_cross_entropy": val["loss"], "val_accuracy": val["accuracy"],
                "saved_best": improved, "best_epoch_so_far": best_epoch,
            }
            history.append(row)
            if writer is not None:
                log_tensorboard_scalars(writer, step=epoch, scalars={
                    "loss/train/cross_entropy": row["train_cross_entropy"],
                    "loss/validation/cross_entropy": row["val_cross_entropy"],
                    "metrics/train/accuracy": row["train_accuracy"],
                    "metrics/validation/accuracy": row["val_accuracy"],
                    "optimizer/learning_rate": lr_update["lr"],
                    "optimizer/learning_rate_next": lr_update["lr_next"],
                    "optimizer/lr_reduced": int(lr_update["lr_reduced"]),
                    "timing/epoch_seconds": row["epoch_seconds"],
                })
            save_history_csv(history, output / "training_history.csv")
            write_json_atomic(output / "training_history.json", {
                **identity, "data_loading": loading, "epochs": history,
            })
            progress.save(history)
            if improved:
                save_atomic(checkpoint, model.state_dict())
            print(f"{log} epoch={epoch} train_weighted_ce={train['loss']:.6f} "
                  f"val_weighted_ce={val['loss']:.6f} "
                  f"lr={lr_update['lr']:.6g} lr_next={lr_update['lr_next']:.6g}")
            if stale >= config["early_stopping_patience"]:
                break
    finally:
        if writer is not None:
            writer.close()

    # Keep the last-epoch weights while restoring the best weights for B-val exports.
    pending = marker.with_suffix(".pt.pending")
    try:
        torch.save(model.state_dict(), pending)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        selected = evaluate_refiner(model, val_loader, device, criterion=criterion, batch_inputs=batch_inputs)
        np.savez(output / "validation_predictions.npz", y=selected["labels"],
                 probabilities=selected["probabilities"],
                 source_index=np.asarray(val_cache.source_index),
                 event_number=np.asarray(val_cache.event_number))
        write_json_atomic(output / "validation_metrics.json", {
            "split": "b_val", "n_jets": len(selected["labels"]),
            "best_epoch": best_epoch, "loss": config["loss"],
            "weighted_cross_entropy": selected["loss"],
            "metrics": probability_metrics(selected["labels"], selected["probabilities"]),
        })
        if graph:
            metadata = graph_metadata
            wall_seconds = sum(row["epoch_seconds"] for row in history)
        else:
            metadata = {"artifacts": {
                "training_history_json": "training_history.json",
                "training_history_csv": "training_history.csv",
                "validation_metrics": "validation_metrics.json",
                "tensorboard": str(tensorboard_directory.relative_to(output)) if writer is not None else None,
            }}
            wall_seconds = previous_seconds + time.perf_counter() - training_started
        write_json_atomic(output / "run_manifest.json", {
            "model": refiner.model_name,
            "experiment_config": str(study.path),
            "experiment_config_sha256": study.source_sha256,
            "upstream_output_name": run.output_name,
            "upstream_checkpoint": str(study.checkpoint(run).resolve()),
            **identity, "data_loading": loading,
            "train_cache": train_cache.manifest, "validation_cache": val_cache.manifest,
            "parameters": parameters, "config": config, **metadata,
            "training_summary": {
                "epochs_completed": len(history), "best_epoch": best_epoch,
                "best_validation_cross_entropy": best, "wall_seconds": wall_seconds,
                "train_samples": len(train_cache.labels), "validation_samples": len(val_cache.labels),
            },
        })
        pending.replace(marker)
    finally:
        pending.unlink(missing_ok=True)


def _run_epoch(model, loader, device, criterion, batch_inputs, *,
               optimiser=None, collect=False):
    training = optimiser is not None
    model.train(training)
    total = correct = count = 0
    probabilities, labels = [], []
    started = time.perf_counter()
    with nullcontext() if training else torch.inference_mode():
        for step, batch in enumerate(loader, 1):
            inputs, target = batch_inputs(batch)
            inputs = tuple(value.to(device, non_blocking=True) for value in inputs)
            target = target.to(device, non_blocking=True)
            if training:
                optimiser.zero_grad(set_to_none=True)
            logits = model(*inputs)
            loss = criterion(logits, target)
            if training:
                loss.backward()
                optimiser.step()
            total += float(loss.detach()) * len(target)
            correct += int((logits.argmax(-1) == target).sum())
            count += len(target)
            if training and isinstance(loader, BlockLoader) and (
                    step == 1 or step % 128 == 0 or step == len(loader)):
                elapsed = time.perf_counter() - started
                print(f"step={step} samples={count}/{len(loader.dataset)} "
                      f"jets_per_s={count / elapsed:.1f} loss={total / count:.6f}", flush=True)
            if collect:
                probabilities.append(torch.softmax(logits, dim=-1).cpu())
                labels.append(target.cpu())

    result = {
        "samples": count, "loss": total / max(count, 1),
        "accuracy": correct / max(count, 1),
    }
    if collect:
        result["probabilities"] = torch.cat(probabilities).numpy()
        result["labels"] = torch.cat(labels).numpy()
    return result


def evaluate_refiner(model, loader, device, *, criterion, batch_inputs, collect=True):
    return _run_epoch(model, loader, device, criterion, batch_inputs, collect=collect)


def log_tensorboard_scalars(writer, *, step: int, scalars: dict[str, float]) -> None:
    """Write an arbitrary, explicitly named collection of scalar values."""
    for tag, value in scalars.items():
        writer.add_scalar(tag, value, step)
    writer.flush()
