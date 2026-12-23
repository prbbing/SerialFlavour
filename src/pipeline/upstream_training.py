"""Train the upstream Transformer with its jet, track-origin, and track-pair objectives."""

from __future__ import annotations

import json
from pathlib import Path
import time

import torch
import torch.nn as nn

from src.pipeline.experiment_config import active_upstream_config, materialize_upstream_config, seed_everything
from src.pipeline.checkpoints import EpochCheckpoint, save_atomic, training_state
from src.pipeline.block_loader import BlockLoader, training_loader_settings
from src.pipeline.data import create_loader, load_processed_split, load_split_bundle, write_json_atomic
from src.models.multi_task_losses import classification_class_weights, pair_vertex_loss, pair_vertex_loss_dense
from src.models.lr_scheduler import create_lr_scheduler, step_lr_scheduler
from src.pipeline.training_support import choose_device, create_tensorboard_writer, save_history_csv
from src.models.upstream_transformer import build_upstream_transformer


def train_upstream(study, run, *, patience, skip_complete):
    """Train one Transformer seed and publish its checkpoints and validation history."""
    output = study.upstream_directory(run)
    marker = output / "last.pt"
    status = training_state(marker)
    if status == "complete":
        if skip_complete:
            print(f"skip seed={run.seed}: {marker}")
            return
        raise FileExistsError(
            f"configured completion marker already exists: {marker}; "
            "use --skip-complete or choose another output_name")
    if status == "missing" and output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"refusing to mix with partial output directory: {output}")

    resolved = materialize_upstream_config(study, run, stage="upstream")
    print(
        f"train Upstream seed={run.seed} output_name={run.output_name} "
        f"config={resolved}")
    config = active_upstream_config(study, run, stage="upstream")
    output.mkdir(parents=True, exist_ok=True)
    bundle = load_split_bundle(config.split_dir, config=config)
    if status == "missing":
        write_json_atomic(output / "config.json", config._raw)
        write_json_atomic(output / "split_manifest.json", bundle.summary)

    device = choose_device(config)
    seed_everything(
        config.seed, [device.index] if device.type == "cuda" else ())
    settings = training_loader_settings(device, marker)
    print(f"seed={run.seed} data_loading={settings}", flush=True)
    identity = [study.source_sha256, run.seed, patience, config._raw, bundle.summary, device.type]
    if settings["strategy"] == "gpu_block_shuffle":
        identity.append({"data_loading": settings})
        arrays = load_processed_split(
            config, "a_train", progress=True, bundle=bundle,
            fields=("X", "jet_X", "mask", "y", "origin", "truth_pair"))
        train_loader = BlockLoader(
            arrays, device=device, batch_size=config.batch_size, seed=config.seed,
            block_size=settings["block_size"], num_buffers=settings["num_buffers"])
    else:
        train_loader, _ = create_loader(
            config, "a_train", progress=True, bundle=bundle)
    val_loader, _ = create_loader(
        config, "a_val", shuffle=False, progress=True, bundle=bundle)
    raw_model = build_upstream_transformer(config).to(device)
    parameter_count = int(sum(parameter.numel() for parameter in raw_model.parameters()))
    print(f"Upstream seed={run.seed} parameters={parameter_count:,}")
    model = raw_model
    if config.torch_compile and device.type == "cuda":
        model = torch.compile(raw_model, mode=config.torch_compile_mode)
        print(
            f"Upstream seed={run.seed} torch.compile mode="
            f"{config.torch_compile_mode}")
    optimiser = torch.optim.AdamW(
        raw_model.parameters(), lr=config.lr,
        weight_decay=config.weight_decay)
    scheduler, scheduler_config = create_lr_scheduler(
        optimiser, getattr(config, "lr_scheduler", None), default_patience=8)
    scheduler_metadata = {
        "config": scheduler_config, "metric": "a_val.jet_cross_entropy"}
    origin_criterion = nn.CrossEntropyLoss(
        ignore_index=-1,
        weight=origin_class_weights(config, device))
    jet_criterion = nn.CrossEntropyLoss(
        weight=jet_class_weights(config, device))
    loss_fn = lambda model_output, batch: upstream_losses(
        model_output, batch, config, jet_criterion, origin_criterion,
        dense_pair=config.dense_pair_loss)
    tensorboard_dir = output / config.tensorboard_subdir
    writer = (
        create_tensorboard_writer(tensorboard_dir)
        if config.tensorboard_enabled else None)
    checkpoint = EpochCheckpoint(
        marker, identity,
        raw_model, optimiser, scheduler, (train_loader, val_loader), device)

    def publish_weights(row, epoch):
        if row["saved_best_jet"]:
            save_atomic(output / "best_jet.pt", raw_model.state_dict())
        if row["saved_best_total"]:
            save_atomic(output / "best_total.pt", raw_model.state_dict())
        interval = getattr(config, "checkpoint_interval", None)
        if interval and epoch % interval == 0:
            save_atomic(output / f"epoch_{epoch}.pt", raw_model.state_dict())

    history_metadata = {
        "stage": "upstream",
        "experiment_name": study.experiment_name,
        "upstream_output_name": run.output_name,
        "seed": run.seed,
        "data_loading": settings,
        "train_split": "a_train",
        "validation_split": "a_val",
        "model_parameters": parameter_count,
        "validation_samples": int(len(val_loader.dataset)),
        "checkpoint_policy": {
            "best_jet.pt": "minimum validation jet cross-entropy",
            "best_total.pt": "minimum validation total loss",
        },
        "early_stopping": {
            "metric": "minimum validation jet cross-entropy",
            "patience": patience,
        },
        "lr_scheduler": scheduler_metadata,
    }
    try:
        history = checkpoint.restore()
        previous = history[-1] if history else {}
        best_jet = previous.get("best_jet_loss_so_far", float("inf"))
        best_total = previous.get("best_total_loss_so_far", float("inf"))
        best_jet_epoch = previous.get("best_jet_epoch_so_far")
        best_total_epoch = previous.get("best_total_epoch_so_far")
        stale_jet_epochs = previous.get("stale_jet_epochs", 0)
        stopped_early = stale_jet_epochs >= patience and len(history) < config.epochs
        if history:
            publish_weights(previous, len(history))
        for epoch in range(len(history) + 1, config.epochs + 1):
            if stopped_early:
                break
            epoch_start = time.perf_counter()
            model.train()
            totals = {}
            count = 0
            jet_correct = 0
            for step, raw in enumerate(train_loader, 1):
                batch = move_batch(raw, device)
                optimiser.zero_grad(set_to_none=True)
                model_output = model(
                    batch["X"], batch["jet_X"], batch["mask"])
                losses = loss_fn(model_output, batch)
                losses["total"].backward()
                optimiser.step()
                aggregate_losses(totals, losses, len(batch["y"]))
                jet_correct += int((
                    model_output["jet_logits"].argmax(-1) == batch["y"]).sum())
                count += len(batch["y"])
                if step == 1 or step % 256 == 0 or count == len(train_loader.dataset):
                    elapsed = time.perf_counter() - epoch_start
                    print(f"seed={run.seed} training_epoch={epoch} step={step} "
                          f"samples={count}/{len(train_loader.dataset)} "
                          f"jets_per_s={count / elapsed:.1f} loss={totals['total'] / count:.6f}",
                          flush=True)
            train = {
                name: value / max(count, 1) for name, value in totals.items()
            }
            train["jet_accuracy"] = jet_correct / max(count, 1)
            validation = evaluate_loss(
                raw_model, val_loader, device, loss_fn)
            lr_update = step_lr_scheduler(optimiser, scheduler, validation["jet"])
            saved_best_jet = validation["jet"] < best_jet
            saved_best_total = validation["total"] < best_total
            if saved_best_jet:
                best_jet = validation["jet"]
                best_jet_epoch = epoch
                stale_jet_epochs = 0
            else:
                stale_jet_epochs += 1
            if saved_best_total:
                best_total = validation["total"]
                best_total_epoch = epoch
            history.append({
                **lr_update,
                "epoch_seconds": time.perf_counter() - epoch_start,
                "train_samples": count,
                **{f"train_{key}": value for key, value in train.items()},
                **{f"val_{key}": value for key, value in validation.items()},
                "best_jet_loss_so_far": best_jet,
                "best_jet_epoch_so_far": best_jet_epoch,
                "best_total_loss_so_far": best_total,
                "best_total_epoch_so_far": best_total_epoch,
                "saved_best_jet": saved_best_jet,
                "saved_best_total": saved_best_total,
                "stale_jet_epochs": stale_jet_epochs,
            })
            if writer is not None:
                log_tensorboard_epoch(
                    writer,
                    epoch=epoch,
                    train=train,
                    validation=validation,
                    learning_rate=history[-1]["lr"],
                    epoch_seconds=history[-1]["epoch_seconds"],
                )
                writer.add_scalar(
                    "optimizer/learning_rate_next", lr_update["lr_next"], epoch)
                writer.add_scalar(
                    "optimizer/lr_reduced", int(lr_update["lr_reduced"]), epoch)
                writer.flush()
            save_history(history, output, metadata=history_metadata)
            checkpoint.save(history)
            publish_weights(history[-1], epoch)
            print(
                f"seed={run.seed} epoch={epoch} "
                f"train={train['total']:.6f} "
                f"val_jet={validation['jet']:.6f} "
                f"lr={lr_update['lr']:.6g} lr_next={lr_update['lr_next']:.6g}")
            if (
                    stale_jet_epochs >= patience
                    and epoch < config.epochs):
                stopped_early = True
                print(
                    f"early stop seed={run.seed} epoch={epoch} "
                    f"patience={patience} "
                    f"best_jet_epoch={best_jet_epoch} "
                    f"best_jet={best_jet:.6f}")
                break
    finally:
        if writer is not None:
            writer.close()
    _plot_training_history(history, output)
    write_json_atomic(output / "run_manifest.json", {
        "model": "upstream",
        "data_loading": settings,
        "experiment_config": str(study.path),
        "experiment_config_sha256": study.source_sha256,
        "upstream_seed": run.seed,
        "upstream_output_name": run.output_name,
        "checkpoint_policy": history_metadata["checkpoint_policy"],
        "lr_scheduler": scheduler_metadata,
        "parameters": parameter_count,
        "training_summary": {
            "epochs_completed": len(history),
            "best_jet_epoch": best_jet_epoch,
            "best_jet_loss": best_jet,
            "best_total_epoch": best_total_epoch,
            "best_total_loss": best_total,
            "wall_seconds": sum(row["epoch_seconds"] for row in history),
            "train_samples": int(len(train_loader.dataset)),
            "validation_samples": int(len(val_loader.dataset)),
        },
        "early_stopping": {
            "metric": "minimum validation jet cross-entropy",
            "patience": patience,
            "stopped_early": stopped_early,
            "stale_jet_epochs": stale_jet_epochs,
        },
        "artifacts": {
            "config": "config.json",
            "split_manifest": "split_manifest.json",
            "training_history_json": "training_history.json",
            "training_history_csv": "training_history.csv",
            "training_history_png": "training_history.png",
            "tensorboard": (
                str(tensorboard_dir.relative_to(output))
                if config.tensorboard_enabled else None),
            "best_jet_checkpoint": "best_jet.pt",
            "best_total_checkpoint": "best_total.pt",
            "last_checkpoint": "last.pt",
        },
        "config": config._raw,
    })
    save_atomic(marker, raw_model.state_dict())


def move_batch(batch, device):
    return {name: value.to(device) for name, value in batch.items()}


def upstream_losses(output, batch, config, jet_criterion, origin_criterion,
                    dense_pair=False):
    jet = jet_criterion(output["jet_logits"], batch["y"])
    origin = output["jet_logits"].new_tensor(0.0)
    if config.lambda_origin:
        origin = origin_criterion(
            output["origin_logits"].reshape(-1, config.n_origin_classes),
            batch["origin"].reshape(-1))
    pair = output["jet_logits"].new_tensor(0.0)
    if config.lambda_pair:
        pair_loss = pair_vertex_loss_dense if dense_pair else pair_vertex_loss
        pair = pair_loss(
            output["pair_logits"], batch["truth_pair"], batch["mask"])
    total = (
        config.lambda_jet * jet
        + config.lambda_origin * origin
        + config.lambda_pair * pair)
    return {"total": total, "jet": jet, "origin": origin, "pair": pair}


def aggregate_losses(totals, losses, batch_size):
    for name, value in losses.items():
        totals[name] = totals.get(name, 0.0) + float(value.detach()) * batch_size


@torch.no_grad()
def evaluate_loss(model, loader, device, loss_fn):
    model.eval()
    totals = {}
    count = 0
    jet_correct = 0
    for raw in loader:
        batch = move_batch(raw, device)
        output = model(batch["X"], batch["jet_X"], batch["mask"])
        aggregate_losses(totals, loss_fn(output, batch), len(batch["y"]))
        jet_correct += int((output["jet_logits"].argmax(-1) == batch["y"]).sum())
        count += len(batch["y"])
    result = {name: value / max(count, 1) for name, value in totals.items()}
    result["jet_accuracy"] = jet_correct / max(count, 1)
    return result


def jet_class_weights(config, device):
    return classification_class_weights(
        config.jet_class_weights, config.n_jet_classes, device)


def origin_class_weights(config, device):
    return classification_class_weights(
        config.origin_class_weights, config.n_origin_classes, device)


def log_tensorboard_epoch(
        writer, *, epoch: int, train: dict, validation: dict,
        learning_rate: float, epoch_seconds: float) -> None:
    """Write the stable scalar schema for one upstream training epoch."""
    for split, metrics in (("train", train), ("validation", validation)):
        for name in ("total", "jet", "origin", "pair"):
            writer.add_scalar(f"loss/{split}/{name}", metrics[name], epoch)
        writer.add_scalar(
            f"metrics/{split}/jet_accuracy", metrics["jet_accuracy"], epoch)
    writer.add_scalar("optimizer/learning_rate", learning_rate, epoch)
    writer.add_scalar("timing/epoch_seconds", epoch_seconds, epoch)
    writer.flush()


def save_history(history, output_dir, *, metadata=None):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = [{"epoch": epoch, **row} for epoch, row in enumerate(history, 1)]
    payload = {
        "metadata": metadata or {},
        "epochs": rows,
    }
    (output / "training_history.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    save_history_csv(rows, output / "training_history.csv")


def _plot_training_history(history, output_directory):
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = range(1, len(history) + 1)
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(12, 4.5))
    figure.suptitle("Transformer training history", fontweight="bold")
    for prefix, colour, label in (("train", "#1f77b4", "train"),
                                  ("val", "#d62728", "validation")):
        for key, style, component in (("total", "-", "total"),
                                      ("jet", "--", "jet CE"),
                                      ("origin", ":", "origin CE"),
                                      ("pair", "-.", "pair BCE")):
            values = [row.get(f"{prefix}_{key}") for row in history]
            if all(value is not None for value in values):
                loss_axis.plot(epochs, values, color=colour, linestyle=style,
                               label=f"{label} {component}")
        values = [row.get(f"{prefix}_jet_accuracy") for row in history]
        if all(value is not None for value in values):
            accuracy_axis.plot(epochs, values, color=colour, label=label)
    loss_axis.set(xlabel="Epoch", ylabel="Loss", yscale="log")
    loss_axis.legend(fontsize=7)
    loss_axis.grid(True, which="both", linestyle="--", alpha=0.3)
    accuracy_axis.set(xlabel="Epoch", ylabel="Jet accuracy", ylim=(0, 1))
    accuracy_axis.legend(fontsize=8)
    accuracy_axis.grid(True, linestyle="--", alpha=0.3)
    figure.tight_layout()
    figure.savefig(Path(output_directory) / "training_history.png", dpi=150,
                   bbox_inches="tight")
    plt.close(figure)
