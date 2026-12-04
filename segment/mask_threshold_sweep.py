"""Run the full model report once per mask threshold (and confidence threshold), for one or more models, to find the
best pixel.mask_thres and pixel.conf_thres.

A pixel belongs to a predicted mask when its mask probability is above the threshold (YOLOv5 default 0.5).
A higher threshold gives smaller masks: precision goes up, recall goes down. The threshold is post-processing
only, so the model and its speed do not change.

Settings come from Config/main_config.yaml: model, dataset, map and pixel as for segment/model_report.py,
plus the mask_sweep section:
    models      list of best.pt paths (empty = model.weights)
    data_yaml   dataset yaml for the sweep (empty = dataset.data_yaml)
    thresholds  mask thresholds to test
    conf_thresholds  confidence thresholds for IoU/Precision/Recall (empty = pixel.conf_thres); the mAP does not
                change with it (val.py always uses map.conf_thres)
    plots       false = no prediction plots (faster)
Run from the repo root:
    python segment/mask_threshold_sweep.py

Outputs in bin/Run_<timestamp>_mask_sweep/:
    config_used.yaml, sweep.log
    <model>/conf_<c>_thres_<t>/  full report for that model and thresholds (report.json, summary.md, sheet.csv, ...)
    mask_sweep.csv / .tsv   one row per model and thresholds: Model, Conf, Mask thres + the results-sheet columns
    worst_all.csv / .xlsx   every worst plot of every report: Model, Conf, Rank, Image file, Search text, FP, FN, ...
                            (.tsv pastes into Excel as separate cells)
"""
from datetime import datetime
import csv
import os
import sys

# Never let YOLOv5 pip-install missing packages into the shared environment. Must be set before utils.general loads.
os.environ.setdefault('YOLOv5_AUTOINSTALL', 'False')

from loguru import logger
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from segment import model_report  # noqa: E402

LABEL = 'Torch'


def model_name_of(weights):
    """Training run folder name, e.g. .../v18_yolov5s_seg_640/weights/best.pt -> v18_yolov5s_seg_640."""
    return os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(weights))))


def number(text):
    """'12' -> 12, '0.45' -> 0.45, anything else unchanged (CSV values are text; Excel should get numbers)."""
    for kind in (int, float):
        try:
            return kind(text)
        except (TypeError, ValueError):
            pass
    return text


def log_table(rows):
    logger.info(f"{'model':<34} {'conf':>5} {'thres':>6} {'IoU':>7} {'Prec':>7} {'Recall':>7} {'mAP50-95':>9} {'mAP75':>7} "
                f"{'Post ms':>8} {'InstP':>7} {'InstR':>7} {'FP':>6} {'FN':>6}")
    for r in rows:
        logger.info(f"{r['Model']:<34} {r['Conf']:>5.2f} {r['Mask thres']:>6.2f} {r[f'IoU {LABEL}']:>7.4f} "
                    f"{r[f'Precision {LABEL}']:>7.4f} {r[f'Recall {LABEL}']:>7.4f} "
                    f"{r[f'Mask mAP50-95 {LABEL}']:>9.4f} {r[f'Mask mAP75 {LABEL}']:>7.4f} "
                    f"{r[f'{LABEL} Post (ms)']:>8.2f} {r['Instance precision']:>7.4f} {r['Instance recall']:>7.4f} "
                    f"{r['Instance FP']:>6} {r['Instance FN']:>6}")


def main(config):
    sw = config.mask_sweep
    models = list(sw.get('models') or [config.model.weights])
    data_yaml = sw.get('data_yaml') or config.dataset.data_yaml
    confs = [float(c) for c in (sw.get('conf_thresholds') or [config.pixel.conf_thres])]
    for w in models + [data_yaml]:
        if not os.path.exists(w):
            raise SystemExit(f'Not found: {w}')

    rows = []
    for weights in models:
        name = model_name_of(weights)
        for c, t in [(c, float(t)) for c in confs for t in sw.thresholds]:
            cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
            cfg.model_name = name
            cfg.model.weights = weights
            cfg.dataset.data_yaml = data_yaml
            cfg.pixel.mask_thres = t
            cfg.pixel.conf_thres = c
            cfg.dataset.test_output = os.path.join(config.dataset.save_path, name, f'conf_{c:.2f}_thres_{t:.2f}')
            cfg.report.summary_csv = ''  # the sweep writes its own table
            if not sw.plots:
                cfg.plots.num_images = 0
                cfg.plots.num_worst = 0
            os.makedirs(cfg.dataset.test_output, exist_ok=True)

            logger.info(f'===== {name}: confidence {c:.2f}, mask threshold {t:.2f} =====')
            result = model_report.main(cfg)
            ex = result['extra']
            tp, fp, fn = ex['Instance TP/FP/FN']
            rows.append({'Model': name, 'Conf': c, 'Mask thres': t, 'Instance precision': ex['Instance precision'],
                         'Instance recall': ex['Instance recall'], 'Instance TP': tp, 'Instance FP': fp,
                         'Instance FN': fn, **result['sheet']})
            for fname, delim in (('mask_sweep.csv', ','), ('mask_sweep.tsv', '\t')):  # updated after each report
                model_report.write_csv(os.path.join(config.dataset.save_path, fname), rows, delimiter=delim)

    # One Excel with the worst-image lists of every report (one row per plot, with Conf / Mask thres columns)
    worst = []
    for r in rows:
        folder = os.path.join(config.dataset.save_path, r['Model'], f"conf_{r['Conf']:.2f}_thres_{r['Mask thres']:.2f}",
                              'worst_plots')
        path = os.path.join(folder, 'worst_list.csv')
        if os.path.exists(path):
            with open(path, newline='') as f:
                worst += [{'Model': r['Model'], 'Conf': r['Conf'], 'Mask thres': r['Mask thres'],
                           **{k: number(v) for k, v in w.items()},
                           'Plot path': os.path.join(folder, w['Plot file'])} for w in csv.DictReader(f)]
    if worst:
        model_report.write_csv(os.path.join(config.dataset.save_path, 'worst_all.csv'), worst)
        model_report.write_xlsx(os.path.join(config.dataset.save_path, 'worst_all.xlsx'), worst, 'worst',
                                {**model_report.WORST_WIDTHS, 'Model': 30, 'Plot path': 80})
        logger.info(f"Worst-image list of all reports: {os.path.join(config.dataset.save_path, 'worst_all.xlsx')}")

    logger.info('===== Mask threshold sweep =====')
    log_table(rows)
    for name in dict.fromkeys(r['Model'] for r in rows):
        mine = [r for r in rows if r['Model'] == name]
        best_iou = max(mine, key=lambda r: r[f'IoU {LABEL}'])
        best_map = max(mine, key=lambda r: r[f'Mask mAP50-95 {LABEL}'])
        logger.info(f"{name}: best by IoU conf {best_iou['Conf']:.2f} mask_thres {best_iou['Mask thres']:.2f} "
                    f"(IoU {best_iou[f'IoU {LABEL}']:.4f}), best by Mask mAP50-95 mask_thres "
                    f"{best_map['Mask thres']:.2f} (mAP50-95 {best_map[f'Mask mAP50-95 {LABEL}']:.4f})")
    logger.info(f"Table: {os.path.join(config.dataset.save_path, 'mask_sweep.tsv')}")
    return rows


if __name__ == '__main__':
    # Load configuration
    config = OmegaConf.load('Config/main_config.yaml')
    os.environ['CUDA_LAUNCH_BLOCKING'] = str(config.environment.cuda_launch_blocking)

    # Generate timestamp and run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoints_dir = os.path.join('bin', f'Run_{timestamp}_mask_sweep')
    os.makedirs(checkpoints_dir, exist_ok=True)

    # Update config paths
    config.dataset.save_path = checkpoints_dir
    config.dataset.test_output = checkpoints_dir

    # Save the config used for this run
    OmegaConf.save(config, os.path.join(checkpoints_dir, "config_used.yaml"))

    model_report.prepare_logger(checkpoints_dir, 'sweep.log')
    logger.info(f'Mask threshold sweep output directory: {checkpoints_dir}')
    main(config)
