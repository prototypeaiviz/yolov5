"""RAM over time of a past training, from the system metrics in its local .wandb file.

Output (bin/Run_<timestamp>_WandbMemoryCurve/):
  memory.csv     one row per stats sample: time, minutes since start, epoch, every memory key
  epochs.csv     wall-clock time of each logged epoch
  memory.png     RAM curves with epoch boundaries
  log            growth per hour (linear fit after analysis.skip_minutes) for each memory key

A steady rise through all epochs = leak. Flat with spikes = peaks (validation, report, other apps).
Settings: Config/wandb_memory_curve.yaml. Run from the repo root: python tools/wandb_memory_curve.py
"""
from datetime import datetime
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from omegaconf import OmegaConf
from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal import datastore


def prepare_logger(log_dir, log_filename):
    """Configure loguru logger with file output."""
    log_path = os.path.join(log_dir, log_filename)
    logger.remove()
    logger.add(log_path, format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}")
    logger.add(lambda msg: print(msg, end=""))


def read_records(path, key_words):
    """Return (stats rows, epoch times). stats row = {'t': unix time, key: value}; epoch time = (epoch, unix time)."""
    ds = datastore.DataStore()
    ds.open_for_scan(path)
    stats, epochs = [], []
    while True:
        data = ds.scan_data()
        if data is None:
            break
        rec = wandb_internal_pb2.Record()
        rec.ParseFromString(data)
        kind = rec.WhichOneof('record_type')
        if kind == 'stats':
            row = {'t': rec.stats.timestamp.seconds + rec.stats.timestamp.nanos / 1e9}
            for item in rec.stats.item:
                if any(w in item.key for w in key_words):
                    try:
                        row[item.key] = float(json.loads(item.value_json))
                    except (ValueError, TypeError):
                        pass
            stats.append(row)
        elif kind == 'history':
            vals = {i.key or '/'.join(i.nested_key): i.value_json for i in rec.history.item}
            if '_timestamp' in vals:
                ep = vals.get('epoch', vals.get('_step', len(epochs)))
                epochs.append((float(json.loads(ep)), float(json.loads(vals['_timestamp']))))
    return stats, epochs


def main(config):
    path = config.dataset.wandb_file
    if not os.path.exists(path):
        raise SystemExit(f'wandb file not found: {path}')
    stats, epochs = read_records(path, list(config.analysis.key_words))
    if not stats:
        raise SystemExit('No system stats in this wandb file (was system metrics logging disabled?)')
    t0 = stats[0]['t']
    keys = sorted({k for r in stats for k in r if k != 't'})
    logger.info(f'{len(stats)} stats samples over {(stats[-1]["t"] - t0) / 3600:.2f} h, {len(epochs)} epochs, keys: {keys}')

    ep_t = np.array([t for _, t in epochs])
    out = config.dataset.save_path
    with open(os.path.join(out, 'memory.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time', 'minutes', 'epoch', *keys])
        for r in stats:
            ep = int(np.searchsorted(ep_t, r['t'])) if len(ep_t) else ''
            w.writerow([datetime.fromtimestamp(r['t']).isoformat(timespec='seconds'), round((r['t'] - t0) / 60, 2),
                        ep, *[r.get(k, '') for k in keys]])
    with open(os.path.join(out, 'epochs.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'time', 'minutes'])
        for e, t in epochs:
            w.writerow([e, datetime.fromtimestamp(t).isoformat(timespec='seconds'), round((t - t0) / 60, 2)])

    fig, axes = plt.subplots(len(keys), 1, figsize=(14, 2.6 * len(keys)), sharex=True, squeeze=False)
    for ax, k in zip(axes[:, 0], keys):
        x = np.array([(r['t'] - t0) / 60 for r in stats if k in r])
        y = np.array([r[k] for r in stats if k in r])
        ax.plot(x, y, lw=0.8)
        for t in ep_t:
            ax.axvline((t - t0) / 60, color='0.85', lw=0.4, zorder=0)
        ax.set_ylabel(k, fontsize=8)
        keep = x > config.analysis.skip_minutes
        if keep.sum() > 10:
            slope = np.polyfit(x[keep] / 60, y[keep], 1)[0]
            logger.info(f'{k:<40} start {y[keep][0]:10.1f}  end {y[-1]:10.1f}  max {y.max():10.1f}  '
                        f'growth {slope:+.2f} per hour')
            ax.set_title(f'{k}: growth {slope:+.2f} per hour after {config.analysis.skip_minutes} min', fontsize=9)
    axes[-1, 0].set_xlabel('minutes since start (grey lines = epochs)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'memory.png'), dpi=110)
    logger.info(f'Saved {out}/memory.csv, epochs.csv, memory.png')
    return {'samples': len(stats), 'epochs': len(epochs)}


if __name__ == '__main__':
    config = OmegaConf.load('Config/wandb_memory_curve.yaml')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join('bin', f'Run_{timestamp}_{config.get("model_name", "WandbMemoryCurve")}')
    os.makedirs(run_dir, exist_ok=True)
    config.dataset.save_path = run_dir
    OmegaConf.save(config, os.path.join(run_dir, 'config_used.yaml'))
    prepare_logger(run_dir, 'wandb_memory_curve.log')
    main(config)
