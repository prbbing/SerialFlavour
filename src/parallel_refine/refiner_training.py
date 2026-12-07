"""Training, B-validation and artifact writing shared by the frozen refiners."""

from __future__ import annotations

from contextlib import nullcontext
import time

import numpy as np
import torch

from src.lr_scheduler import create_lr_scheduler, step_lr_scheduler
from src.losses import classification_class_weights
from src.parallel_refine.config import write_json_atomic
from src.parallel_refine.metrics import probability_metrics
from src.training import (
    create_tensorboard_writer, log_tensorboard_scalars, save_history_csv)

DNN_LAST_CHECKPOINT = "last_dnn.pt"
GRAPH_LAST_CHECKPOINT = "last_graph_refiner.pt"


def prepare_refiner_output(output, marker_name, *, skip_complete):
    marker = output / marker_name
    if skip_complete and marker.is_file():
        print(f"skip completed refiner: {marker}")
        return False
    # mkdir claims the directory before any artifact is written.
    output.mkdir(parents=True)
    return True


def _run_epoch(model, loader, device, criterion, batch_inputs, *,
               optimiser=None, collect=False):
    training = optimiser is not None
    model.train(training)
    total = correct = count = 0
    probabilities, labels = [], []
    with nullcontext() if training else torch.inference_mode():
        for batch in loader:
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


def train_refiner(study, run, recipe, downstream_seed, *, model, config, device,
                  training, validation, batch_inputs, graph_metadata=None):
    """Train one initialisation and publish the last checkpoint after validation."""
    graph = graph_metadata is not None
    output = study.refiner_directory(run, recipe, downstream_seed)
    checkpoint = output / ("best_graph_refiner.pt" if graph else "best_dnn.pt")
    marker = output / (GRAPH_LAST_CHECKPOINT if graph else DNN_LAST_CHECKPOINT)
    train_loader, train_cache = training
    val_loader, val_cache = validation
    parameters = sum(parameter.numel() for parameter in model.parameters())
    log = (f"{'graph' if graph else 'DNN'} parallel_seed={run.seed} "
           f"downstream_seed={downstream_seed} recipe={recipe}")
    print(f"{log} parameters={parameters:,}")

    criterion = torch.nn.CrossEntropyLoss(weight=classification_class_weights(
        config["loss"]["class_weights"], 3, device))
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config.get("weight_decay", 0.0))
    scheduler, settings = create_lr_scheduler(optimiser, config.get("lr_scheduler"), default_patience=4)
    scheduler_metadata = {"config": settings, "metric": "b_val.weighted_cross_entropy"}
    identity = {"parallel_seed": run.seed, "downstream_seed": downstream_seed, "recipe": recipe,
                "loss": config["loss"], "lr_scheduler": scheduler_metadata}

    tensorboard = config.get("tensorboard", {})
    tensorboard_directory = output / tensorboard.get("subdir", "tensorboard")
    writer = create_tensorboard_writer(tensorboard_directory) if tensorboard.get("enabled", True) else None
    history, best, stale, best_epoch = [], float("inf"), 0, None
    training_started = time.perf_counter()
    try:
        for epoch in range(1, config["epochs"] + 1):
            started = time.perf_counter()
            train = _run_epoch(model, train_loader, device, criterion, batch_inputs, optimiser=optimiser)
            val = evaluate_refiner(model, val_loader, device, criterion=criterion,
                                   batch_inputs=batch_inputs, collect=False)
            lr_update = step_lr_scheduler(optimiser, scheduler, val["loss"])
            improved = val["loss"] < best
            if improved:
                best, stale, best_epoch = val["loss"], 0, epoch
                torch.save(model.state_dict(), checkpoint)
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
                "history_version": "parallel_refine_graph_dnn_v1" if graph else "parallel_refine_dnn_v1",
                **identity, "epochs": history,
            })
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
            wall_seconds = time.perf_counter() - training_started
        write_json_atomic(output / "run_manifest.json", {
            "model": "graph_dnn_refiner" if graph else "dnn",
            "experiment_config": str(study.path),
            "experiment_config_sha256": study.source_sha256,
            "experiment_markers": study.experiment_markers,
            "parallel_output_name": run.output_name,
            "parallel_checkpoint": str(study.checkpoint(run).resolve()),
            **identity,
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
