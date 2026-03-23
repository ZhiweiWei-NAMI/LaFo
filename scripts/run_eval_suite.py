#!/usr/bin/env python3
"""
Run unified evaluation with consistent log/output paths.

Default targets (8 total):
  Scaling: scale_tiny, scale_little, scale_small, scale_base, scale_large
  Ablation: ablation_no_richtext, ablation_no_temporal, ablation_base_bge

Usage:
  nohup python scripts/run_eval_suite.py --devices cuda:2,cuda:1 > logs/eval_suite.out 2>&1 &
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass


DEFAULT_SCHEMA_LORA = "pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora.pt"
DEFAULT_SCHEMA_BASE = "pretrain/cache/schema_embeddings_BAAI_bge-m3_base.pt"
DEFAULT_GOAL_LORA = "pretrain/cache/goal_embeddings_BAAI_bge-m3+output_lora.pt"
DEFAULT_GOAL_BASE = "pretrain/cache/goal_embeddings_BAAI_bge-m3_base.pt"
DEFAULT_RAW_LORA = "pretrain/cache/raw_embeddings_BAAI_bge-m3+output_lora.pt"

DEFAULT_EVALS = {
    "scale_tiny": {
        "ckpt_dir": "results/scaling/ckpts/scale_tiny",
        "output": "results/eval/scale_tiny.json",
        "device": "cuda:0",
        "schema_cache": DEFAULT_SCHEMA_LORA,
        "goal_cache": DEFAULT_GOAL_LORA,
        "no_text_encoder": True,
    },
    "scale_little": {
        "ckpt_dir": "results/scaling/ckpts/scale_little",
        "output": "results/eval/scale_little.json",
        "device": "cuda:0",
        "schema_cache": DEFAULT_SCHEMA_LORA,
        "goal_cache": DEFAULT_GOAL_LORA,
        "no_text_encoder": True,
    },
    "scale_small": {
        "ckpt_dir": "results/scaling/ckpts/scale_small",
        "output": "results/eval/scale_small.json",
        "device": "cuda:0",
        "schema_cache": DEFAULT_SCHEMA_LORA,
        "goal_cache": DEFAULT_GOAL_LORA,
        "no_text_encoder": True,
    },
    "scale_base": {
        "ckpt_dir": "results/scaling/ckpts/scale_base",
        "output": "results/eval/scale_base.json",
        "device": "cuda:0",
        "schema_cache": DEFAULT_SCHEMA_LORA,
        "goal_cache": DEFAULT_GOAL_LORA,
        "no_text_encoder": True,
    },
    "scale_large": {
        "ckpt_dir": "results/scaling/ckpts/scale_large",
        "output": "results/eval/scale_large.json",
        "device": "cuda:0",
        "schema_cache": DEFAULT_SCHEMA_LORA,
        "goal_cache": DEFAULT_GOAL_LORA,
        "no_text_encoder": True,
        "batch_size": 1,
    },
    "ablation_no_richtext": {
        "ckpt_dir": "results/ablations/ckpts/ablation_no_richtext",
        "output": "results/eval/ablation_no_richtext.json",
        "device": "cuda:0",
        "schema_cache": DEFAULT_RAW_LORA,
        "goal_cache": DEFAULT_GOAL_LORA,
        "no_text_encoder": True,
    },
    "ablation_no_temporal": {
        "ckpt_dir": "results/ablations/ckpts/ablation_no_temporal",
        "output": "results/eval/ablation_no_temporal.json",
        "device": "cuda:0",
        "schema_cache": DEFAULT_SCHEMA_LORA,
        "goal_cache": DEFAULT_GOAL_LORA,
        "no_text_encoder": True,
    },
    "ablation_base_bge": {
        "ckpt_dir": "results/ablations/ckpts/ablation_base_bge",
        "output": "results/eval/ablation_base_bge.json",
        "device": "cuda:0",
        "schema_cache": DEFAULT_SCHEMA_BASE,
        "goal_cache": DEFAULT_GOAL_BASE,
        "no_text_encoder": True,
    },
}


def _parse_devices(devices_arg: str, evals: Dict[str, Dict[str, str]]) -> None:
    if not devices_arg:
        return
    devices = [d.strip() for d in devices_arg.split(",") if d.strip()]
    if not devices:
        return
    names = list(evals.keys())
    for idx, name in enumerate(names):
        evals[name]["device"] = devices[idx % len(devices)]


def _step_from_name(path: str) -> int:
    match = re.search(r"(?:step|final-step)-(\d+)\.pt$", os.path.basename(path))
    return int(match.group(1)) if match else -1


def _find_latest_checkpoint(ckpt_dir: str) -> str:
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return ""
    candidates = glob.glob(os.path.join(ckpt_dir, "step-*.pt"))
    candidates += glob.glob(os.path.join(ckpt_dir, "final-step-*.pt"))
    if not candidates:
        return ""

    def _sort_key(path: str) -> tuple:
        step = _step_from_name(path)
        is_final = 1 if "final-step" in os.path.basename(path) else 0
        return (step, is_final)

    return max(candidates, key=_sort_key)


def _apply_overrides(evals: Dict[str, Dict[str, str]], overrides: List[str], field: str) -> None:
    for item in overrides:
        if "=" not in item:
            continue
        name, value = item.split("=", 1)
        name = name.strip()
        if not name or name not in evals:
            continue
        evals[name][field] = value.strip()


def _resolve_checkpoints(evals: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    resolved: Dict[str, Dict[str, str]] = {}
    for name, config in evals.items():
        checkpoint = config.get("checkpoint", "")
        if not checkpoint:
            ckpt_dir = config.get("ckpt_dir", "")
            ckpt_dir_abs = os.path.join(PROJECT_ROOT, ckpt_dir) if ckpt_dir else ""
            checkpoint_abs = _find_latest_checkpoint(ckpt_dir_abs)
            if checkpoint_abs:
                checkpoint = os.path.relpath(checkpoint_abs, PROJECT_ROOT)
        if not checkpoint:
            ckpt_dir = config.get("ckpt_dir", "")
            print(f"[{name}] No checkpoint found in {ckpt_dir}; skipping.")
            continue
        resolved_config = config.copy()
        resolved_config["checkpoint"] = checkpoint
        resolved[name] = resolved_config
    return resolved


def _build_cmd(config: Dict[str, str], data: str, batch_size: int, samples: int, seed: int) -> List[str]:
    schema_cache = config.get('schema_cache', '')
    goal_cache = config.get('goal_cache', '')
    no_text_encoder = bool(config.get('no_text_encoder', False))
    bs = int(config.get('batch_size', batch_size))
    cmd = [
        sys.executable,
        os.path.join(PROJECT_ROOT, "scripts", "unified_eval.py"),
        "--checkpoint",
        config["checkpoint"],
        "--data",
        data,
        "--device",
        config["device"],
        "--batch-size",
        str(bs),
        "--samples",
        str(samples),
        "--seed",
        str(seed),
        "--split",
        "val",
        "--min-window-size",
        "2",
        "--max-window-size",
        "12",
        "--max-edges-per-state",
        "2000",
        "--output",
        config["output"],
        "--no-markdown",
        "--schema-cache",
        schema_cache,
        "--goal-cache",
        goal_cache,
    ]


    # NOTE: we intentionally disable runtime text encoder to match training (cache-only)
    # and to reduce GPU memory usage.
    if no_text_encoder:
        cmd.append("--no-text-encoder")
    return cmd


def _run_one(name: str, config: Dict[str, str], data: str, batch_size: int, samples: int, seed: int,
             log_dir: str, dry_run: bool) -> int:
    log_file = os.path.join(log_dir, f"eval_{name}.out")
    cmd = _build_cmd(config, data, batch_size, samples, seed)
    print(f"[{name}] log: {log_file}", flush=True)
    print(f"[{name}] output: {config['output']}", flush=True)
    print(f"[{name}] device: {config['device']}", flush=True)
    print(f"[{name}] cmd: {' '.join(cmd)}", flush=True)
    if dry_run:
        return 0

    os.makedirs(os.path.dirname(config["output"]), exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    with open(log_file, "w") as f:
        env = os.environ.copy()
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)

    if proc.returncode == 0 and os.path.exists(config["output"]):
        try:
            with open(config["output"], "r") as jf:
                out = json.load(jf)
            overall = (out.get("model") or {}).get("overall") or {}
            ld = overall.get("loss_nsp_bce", overall.get("loss_nsp", overall.get("loss")))
            lt = overall.get("loss_total")
            ln = overall.get("loss_nsp")
            lb = overall.get("loss_nsp_bce")
            base = overall.get("baseline_bce")
            acc = overall.get("accuracy")
            f1 = overall.get("f1")
            print(
                f"[{name}] summary: loss_display_nsp={ld} loss_total_aux={lt} "
                f"loss_nsp={ln} loss_nsp_bce={lb} baseline_bce={base} acc={acc} f1={f1}",
                flush=True,
            )
        except Exception as e:
            print(f"[{name}] summary read failed: {e}", flush=True)
    return proc.returncode


def _run_parallel(evals: Dict[str, Dict[str, str]], data: str, batch_size: int, samples: int, seed: int,
                  log_dir: str, dry_run: bool) -> int:
    os.makedirs(log_dir, exist_ok=True)

    by_device: Dict[str, List[str]] = defaultdict(list)
    for name, config in evals.items():
        by_device[config.get('device', 'cuda:0')].append(name)

    for dev, names in by_device.items():
        print(f"[scheduler] {dev}: {len(names)} job(s)", flush=True)

    if dry_run:
        for dev, names in by_device.items():
            for name in names:
                config = evals[name]
                log_file = os.path.join(log_dir, f"eval_{name}.out")
                cmd = _build_cmd(config, data, batch_size, samples, seed)
                print(f"[{name}] log: {log_file}", flush=True)
                print(f"[{name}] output: {config['output']}", flush=True)
                print(f"[{name}] device: {config['device']}", flush=True)
                print(f"[{name}] cmd: {' '.join(cmd)}", flush=True)
        return 0

    def _worker(device: str, names: List[str]) -> List[tuple]:
        results = []
        for name in names:
            ret = _run_one(name, evals[name], data, batch_size, samples, seed, log_dir, dry_run=False)
            results.append((name, ret))
        return results

    exit_code = 0
    with ThreadPoolExecutor(max_workers=len(by_device)) as ex:
        futures = {ex.submit(_worker, dev, names): dev for dev, names in by_device.items()}
        for fut in as_completed(futures):
            dev = futures[fut]
            try:
                res = fut.result()
                for name, ret in res:
                    if ret != 0:
                        exit_code = ret
                        print(f"[{name}] failed with code {ret} on {dev}", flush=True)
                    else:
                        print(f"[{name}] done on {dev}", flush=True)
            except Exception as e:
                exit_code = exit_code or 1
                print(f"[scheduler] worker failed on {dev}: {e}", flush=True)
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description="Run unified eval with consistent logs/output")
    parser.add_argument("--data", type=str, default="data/trace_pretrain", help="Dataset path")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--samples", type=int, default=1000, help="Sample count")
    parser.add_argument("--seed", type=int, default=123, help="Random seed")
    parser.add_argument("--devices", type=str, default="", help="Comma-separated devices in order")
    parser.add_argument("--log-dir", type=str, default="logs", help="Directory for log files")
    parser.add_argument("--only", type=str, default="", help="Comma-separated eval names to run")
    parser.add_argument("--parallel", action="store_true", help="Run all selected evals in parallel")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    parser.add_argument("--ckpt", action="append", default=[],
                        help="Override checkpoint: name=path (repeatable)")
    parser.add_argument("--device-map", action="append", default=[],
                        help="Override device: name=cuda:0 (repeatable)")
    args = parser.parse_args()

    evals = {k: v.copy() for k, v in DEFAULT_EVALS.items()}
    _parse_devices(args.devices, evals)

    _apply_overrides(evals, args.ckpt, "checkpoint")
    _apply_overrides(evals, args.device_map, "device")

    if args.only:
        requested = [name.strip() for name in args.only.split(",") if name.strip()]
        evals = {name: evals[name] for name in requested if name in evals}

    evals = _resolve_checkpoints(evals)

    if not evals:
        print("No evaluations selected (missing checkpoints).")
        return 1

    print("Selected evaluations:", flush=True)
    for name, config in evals.items():
        print(f"  - {name}: {config['checkpoint']} -> {config['output']}", flush=True)

    if args.parallel:
        return _run_parallel(evals, args.data, args.batch_size, args.samples, args.seed, args.log_dir, args.dry_run)

    exit_code = 0
    for name, config in evals.items():
        ret = _run_one(name, config, args.data, args.batch_size, args.samples, args.seed, args.log_dir, args.dry_run)
        if ret != 0:
            exit_code = ret
            print(f"[{name}] failed with code {ret}")
        else:
            print(f"[{name}] done")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
