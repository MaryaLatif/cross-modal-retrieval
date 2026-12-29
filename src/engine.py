from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import (
    PairDataset,
    RetrievalDataset,
    build_transforms,
    captions_from_row,
    load_split_frames,
)
from src.metrics import retrieval_metrics
from src.models import DualEncoder, info_nce
from src.utils import get_device, save_json, set_seed
from src.vocab import Vocab


@torch.no_grad()
def encode_split(model: DualEncoder, frame, vocab: Vocab, transform, max_len: int, batch_size: int, device):
    model.eval()
    img_ds = RetrievalDataset(frame, transform)
    img_loader = DataLoader(img_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    image_emb = []
    for images, _ in img_loader:
        image_emb.append(model.encode_image(images.to(device)).cpu())
    image_emb = torch.cat(image_emb, dim=0).numpy()

    captions = []
    for _, row in frame.iterrows():
        captions.extend(captions_from_row(row))
    text_emb = []
    for start in range(0, len(captions), batch_size):
        batch = captions[start : start + batch_size]
        tokens = torch.tensor([vocab.encode(c, max_len) for c in batch], dtype=torch.long, device=device)
        text_emb.append(model.encode_text(tokens).cpu())
    text_emb = torch.cat(text_emb, dim=0).numpy()
    return image_emb.astype(np.float32), text_emb.astype(np.float32)


def evaluate_frame(model, frame, vocab, transform, max_len, batch_size, device) -> dict:
    image_emb, text_emb = encode_split(model, frame, vocab, transform, max_len, batch_size, device)
    return retrieval_metrics(image_emb, text_emb, captions_per_image=5)


def train_one(cfg: dict, results_dir: Path, ckpt_dir: Path) -> dict:
    set_seed(int(cfg["seed"]))
    device = get_device()
    frames = load_split_frames(cfg["data_dir"])

    train_caps = []
    for _, row in frames["train"].iterrows():
        train_caps.extend(captions_from_row(row))
    vocab = Vocab.build(train_caps, min_freq=int(cfg["min_freq"]))

    train_tf = build_transforms(int(cfg["image_size"]), augment=bool(cfg["augment"]))
    eval_tf = build_transforms(int(cfg["image_size"]), augment=False)

    train_ds = PairDataset(frames["train"], vocab, train_tf, int(cfg["max_len"]), expand_captions=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["num_workers"]),
        drop_last=True,
    )

    model = DualEncoder(
        image_encoder=cfg["image_encoder"],
        vocab_size=len(vocab),
        embed_dim=int(cfg["embed_dim"]),
        pad_id=vocab.pad_id,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"{cfg['name']}.pt"
    history = []
    best_rsum = -1.0

    print(f"run={cfg['name']} device={device} vocab={len(vocab)} train_pairs={len(train_ds)}")
    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f"{cfg['name']} epoch {epoch}", leave=False)
        for images, tokens in pbar:
            images = images.to(device)
            tokens = tokens.to(device)
            img_z, txt_z = model(images, tokens)
            loss = info_nce(img_z, txt_z, float(cfg["temperature"]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
            pbar.set_postfix(loss=f"{np.mean(losses):.3f}")

        val_metrics = evaluate_frame(
            model, frames["val"], vocab, eval_tf, int(cfg["max_len"]), int(cfg["batch_size"]), device
        )
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val": val_metrics}
        history.append(row)
        print(
            f"epoch {epoch:02d} loss={row['train_loss']:.3f} "
            f"val_rsum={val_metrics['rsum']:.1f} "
            f"i2t R@1={val_metrics['i2t']['R@1']:.1f} t2i R@1={val_metrics['t2i']['R@1']:.1f}"
        )
        if val_metrics["rsum"] > best_rsum:
            best_rsum = val_metrics["rsum"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "vocab": vocab.stoi,
                    "cfg": cfg,
                    "epoch": epoch,
                    "val": val_metrics,
                },
                best_path,
            )

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_metrics = evaluate_frame(
        model, frames["test"], vocab, eval_tf, int(cfg["max_len"]), int(cfg["batch_size"]), device
    )
    payload = {
        "name": cfg["name"],
        "hypothesis": cfg.get("hypothesis", "").strip(),
        "config": cfg,
        "best_epoch": ckpt["epoch"],
        "val": ckpt["val"],
        "test": test_metrics,
        "history": history,
        "device": str(device),
        "n_train_images": int(len(frames["train"])),
        "n_val_images": int(len(frames["val"])),
        "n_test_images": int(len(frames["test"])),
        "vocab_size": len(vocab),
    }
    save_json(results_dir / f"{cfg['name']}.json", payload)
    print(f"TEST {cfg['name']} rsum={test_metrics['rsum']:.1f}")
    return payload
