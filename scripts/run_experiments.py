#!/usr/bin/env python3
"""Train the baseline and two variants, then write the experiment table."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine import train_one
from src.utils import load_config, save_json

CONFIGS = [
    ROOT / "configs" / "baseline.yaml",
    ROOT / "configs" / "aug.yaml",
    ROOT / "configs" / "resnet.yaml",
]


def fmt(metrics: dict) -> str:
    i2t, t2i = metrics["i2t"], metrics["t2i"]
    return (
        f"{i2t['R@1']:.1f} | {i2t['R@5']:.1f} | {i2t['R@10']:.1f} | "
        f"{t2i['R@1']:.1f} | {t2i['R@5']:.1f} | {t2i['R@10']:.1f} | "
        f"{metrics['rsum']:.1f}"
    )


def write_table(runs: list[dict], path: Path) -> None:
    lines = [
        "# Tableau d'expériences — amélioration de la baseline",
        "",
        "Jeu de test Flickr8k uniquement (1 000 images, 5 légendes). Métriques en % sauf rsum.",
        "Le checkpoint est choisi sur le **val rsum**, jamais sur le test.",
        "",
        "| Run | Hypothèse | Image encoder | Augmentation | Best epoch | i2t R@1 | i2t R@5 | i2t R@10 | t2i R@1 | t2i R@5 | t2i R@10 | rsum |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        cfg = run["config"]
        hyp = " ".join(run["hypothesis"].split())
        t = run["test"]
        lines.append(
            "| {name} | {hyp} | {enc} | {aug} | {ep} | {i1:.1f} | {i5:.1f} | {i10:.1f} | {t1:.1f} | {t5:.1f} | {t10:.1f} | {rsum:.1f} |".format(
                name=run["name"],
                hyp=hyp,
                enc=cfg["image_encoder"],
                aug="oui" if cfg["augment"] else "non",
                ep=run["best_epoch"],
                i1=t["i2t"]["R@1"],
                i5=t["i2t"]["R@5"],
                i10=t["i2t"]["R@10"],
                t1=t["t2i"]["R@1"],
                t5=t["t2i"]["R@5"],
                t10=t["t2i"]["R@10"],
                rsum=t["rsum"],
            )
        )
    lines.extend(["", "## Lecture", ""])
    if len(runs) >= 2:
        base = runs[0]["test"]["rsum"]
        for run in runs[1:]:
            delta = run["test"]["rsum"] - base
            direction = "hausse" if delta > 0 else "baisse"
            lines.append(
                f"- **{run['name']}** vs baseline : {direction} de {delta:+.1f} rsum. Hypothèse : {run['hypothesis']}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="config names to run")
    args = parser.parse_args()

    results_dir = ROOT / "results"
    ckpt_dir = ROOT / "checkpoints"
    results_dir.mkdir(exist_ok=True)

    runs = []
    for cfg_path in CONFIGS:
        cfg = load_config(cfg_path)
        if args.only and cfg["name"] not in args.only:
            existing = results_dir / f"{cfg['name']}.json"
            if existing.exists():
                import json

                runs.append(json.loads(existing.read_text()))
            continue
        runs.append(train_one(cfg, results_dir, ckpt_dir))

    save_json(results_dir / "experiments.json", {"runs": runs})
    write_table(runs, results_dir / "experiments.md")
    print(f"wrote {results_dir / 'experiments.md'}")


if __name__ == "__main__":
    main()
