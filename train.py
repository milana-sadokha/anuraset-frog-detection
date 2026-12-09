"""Trening DS-CNN (FP32) na przetworzonych cechach AnuraSet. Działa na GPU (Colab) i na CPU.

Przykład (Colab):
    python train.py --data-dir /content/processed --out-dir results/baseline --epochs 30

Dane (z preprocessing.ipynb): X_{train,val,test}_u8.npy, y_*.npy, classes.npy.
Cały zbiór uint8 trzyma się w pamięci (GPU, jeśli jest) - bez DataLoadera, więc trening jest szybki.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.metrics import compute_metrics, tune_thresholds
from src.model import DSCNN, count_parameters, estimate_peak_activation_bytes


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--out-dir", default="results/baseline")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--no-pos-weight", action="store_true")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def load_split(data_dir: Path, name: str, device):
    X = torch.from_numpy(np.load(data_dir / f"X_{name}_u8.npy"))  # uint8 (N, 64, 301)
    y = np.load(data_dir / f"y_{name}.npy").astype(np.float32)
    return X.to(device), y


def to_input(xb_u8: torch.Tensor) -> torch.Tensor:
    return (xb_u8.float() / 255.0).unsqueeze(1)  # (B, 1, 64, 301)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Augmentacje na GPU: losowa głośność + maskowanie pasm częstotliwości i czasu (SpecAugment)."""
    B, _, F, T = x.shape
    dev = x.device
    x = x + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.08  # +-8% skali ~ zmiana głośności
    fill = x.mean(dim=(1, 2, 3), keepdim=True)

    fw = torch.randint(0, 9, (B,), device=dev)           # szerokość maski częstotliwości 0..8
    f0 = (torch.rand(B, device=dev) * (F - fw)).long()
    fmask = (torch.arange(F, device=dev)[None] >= f0[:, None]) & (torch.arange(F, device=dev)[None] < (f0 + fw)[:, None])
    x = torch.where(fmask[:, None, :, None], fill, x)

    tw = torch.randint(0, 31, (B,), device=dev)          # szerokość maski czasu 0..30 ramek
    t0 = (torch.rand(B, device=dev) * (T - tw)).long()
    tmask = (torch.arange(T, device=dev)[None] >= t0[:, None]) & (torch.arange(T, device=dev)[None] < (t0 + tw)[:, None])
    x = torch.where(tmask[:, None, None, :], fill, x)
    return x.clamp(0.0, 1.0)


@torch.no_grad()
def predict(model, X_u8, batch_size, use_amp, device_type):
    model.eval()
    out = []
    for i in range(0, len(X_u8), batch_size):
        with torch.autocast(device_type=device_type, enabled=use_amp):
            logits = model(to_input(X_u8[i:i + batch_size]))
        out.append(logits.float().cpu())
    logits = torch.cat(out)
    return logits, torch.sigmoid(logits).numpy()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    use_amp = device.type == "cuda"
    print(f"Device: {device}  AMP: {use_amp}")

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    classes = [str(c) for c in np.load(data_dir / "classes.npy")]
    X_train, y_train = load_split(data_dir, "train", device)
    X_val, y_val = load_split(data_dir, "val", device)
    X_test, y_test = load_split(data_dir, "test", device)
    print(f"train {tuple(X_train.shape)}  val {tuple(X_val.shape)}  test {tuple(X_test.shape)}  classes {classes}")

    pos = y_train.sum(0)
    pos_weight = None if args.no_pos_weight else torch.tensor((len(y_train) - pos) / pos, dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = DSCNN(n_classes=len(classes), width=args.width).to(device)
    print(f"Parametry modelu: {count_parameters(model):,}")
    peak_kb = estimate_peak_activation_bytes(model.cpu()) / 1024
    model.to(device)
    print(f"Szacowana szczytowa pamięć aktywacji (int8): {peak_kb:.0f} KB  (Nano 33 BLE ma 256 KB RAM łącznie)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = int(np.ceil(len(X_train) / args.batch_size))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, epochs=args.epochs,
                                                    steps_per_epoch=steps_per_epoch)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    y_train_t = torch.from_numpy(y_train).to(device)
    y_val_t = torch.from_numpy(y_val)

    history, best_map = [], -1.0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(X_train), device=device)
        running, seen = 0.0, 0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb = to_input(X_train[idx])
            if not args.no_augment:
                xb = augment(xb)
            yb = y_train_t[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(xb).float(), yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * len(idx)
            seen += len(idx)

        val_logits, val_prob = predict(model, X_val, 256, use_amp, device.type)
        val_loss = nn.functional.binary_cross_entropy_with_logits(
            val_logits, y_val_t,
            pos_weight=None if pos_weight is None else pos_weight.cpu()).item()
        m = compute_metrics(y_val, val_prob, classes, 0.5)
        row = {"epoch": epoch, "train_loss": running / seen, "val_loss": val_loss,
               "val_mAP": m["mAP"], "val_macro_f1@0.5": m["macro_f1"]}
        history.append(row)
        flag = ""
        if m["mAP"] > best_map:
            best_map = m["mAP"]
            torch.save({"model": model.state_dict(), "classes": classes, "width": args.width,
                        "epoch": epoch}, out_dir / "best.pt")
            flag = "  <- best"
        print(f"epoch {epoch:3d}/{args.epochs}  train_loss {row['train_loss']:.4f}  val_loss {val_loss:.4f}  "
              f"val_mAP {m['mAP']:.4f}  val_F1@0.5 {m['macro_f1']:.4f}{flag}")

    train_minutes = (time.perf_counter() - t_start) / 60
    print(f"Czas treningu: {train_minutes:.1f} min")

    # ewaluacja najlepszego modelu
    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    _, val_prob = predict(model, X_val, 256, use_amp, device.type)
    _, test_prob = predict(model, X_test, 256, use_amp, device.type)

    thresholds = tune_thresholds(y_val, val_prob)  # progi dobrane na walidacji
    results = {
        "best_epoch": ckpt["epoch"],
        "params": count_parameters(model),
        "peak_activation_kb_int8_estimate": peak_kb,
        "train_minutes": train_minutes,
        "val": compute_metrics(y_val, val_prob, classes, thresholds),
        "test_thr0.5": compute_metrics(y_test, test_prob, classes, 0.5),
        "test_tuned_thr": compute_metrics(y_test, test_prob, classes, thresholds),
    }
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    np.save(out_dir / "test_probs_fp32.npy", test_prob)
    np.save(out_dir / "thresholds.npy", thresholds)

    print("\n=== TEST (najlepszy model) ===")
    print(f"mAP: {results['test_tuned_thr']['mAP']:.4f}")
    print(f"macro F1 @0.5: {results['test_thr0.5']['macro_f1']:.4f}   macro F1 @progi z walidacji: "
          f"{results['test_tuned_thr']['macro_f1']:.4f}")
    for c in classes:
        ap_c = results["test_tuned_thr"]["ap_per_class"][c]
        ap_txt = "brak pozytywów" if ap_c is None else f"{ap_c:.3f}"
        print(f"  {c}: AP {ap_txt}  F1 {results['test_tuned_thr']['f1_per_class'][c]:.3f}  "
              f"prog {thresholds[classes.index(c)]:.2f}")

    # wykresy 
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set(title="Funkcja kosztu (BCE)", xlabel="epoka"); ax[0].legend()
    ax[1].plot(ep, [h["val_mAP"] for h in history]); ax[1].set(title="Walidacja: mAP", xlabel="epoka")
    ax[2].plot(ep, [h["val_macro_f1@0.5"] for h in history]); ax[2].set(title="Walidacja: macro F1 @0.5", xlabel="epoka")
    plt.tight_layout(); plt.savefig(out_dir / "training_curves.png", dpi=150); plt.close()

    ap = [results["test_tuned_thr"]["ap_per_class"][c] or 0 for c in classes]
    f1 = [results["test_tuned_thr"]["f1_per_class"][c] for c in classes]
    x = np.arange(len(classes))
    plt.figure(figsize=(10, 4))
    plt.bar(x - 0.2, ap, 0.4, label="AP"); plt.bar(x + 0.2, f1, 0.4, label="F1 (progi z walidacji)")
    plt.xticks(x, classes, rotation=45); plt.title("Test: metryki per gatunek"); plt.legend()
    plt.tight_layout(); plt.savefig(out_dir / "test_per_class.png", dpi=150); plt.close()
    print(f"\nWyniki zapisane w: {out_dir}")


if __name__ == "__main__":
    main()
