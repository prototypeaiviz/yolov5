"""Understand YOLOv5-seg and our changes: step through one batch, or compare trained models side by side.

Settings: Config/debug_walkthrough.yaml. Run from the repo root:
    ~/venv/generic_env/bin/python segment/debug_walkthrough.py
Guide: docs/debug_guide_yolov5_seg.md

mode: walkthrough
    One batch through 6 stages (model, data, forward, target matching, loss, inference). With pause: true the
    script stops in pdb after each stage; inspect variables, then type c. Set variant to the name of a trained run
    (variants in the config) to use its best.pt and the exact settings it was trained with (from its opt.yaml).
mode: compare
    The same val images through every model of one compare set (compare_sets in the config). Per model: the
    architecture (prototype size, number of prototypes, parameters), the input shape, the time, the mask IoU on
    these images, and one picture with all predictions on the original image (white line = ground truth).

Every function called here is the same code that segment/train.py and segment/val.py use, so a breakpoint
inside utils/segment/dataloaders.py, models/yolo.py or utils/segment/loss.py is hit exactly as in training.
The dataloader runs with workers=0 so breakpoints inside the dataset code work.
"""
from datetime import datetime
import os
import sys
import time

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from loguru import logger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from models.yolo import SegmentationModel  # noqa: E402
from utils.general import check_dataset, init_seeds, intersect_dicts, non_max_suppression  # noqa: E402
from utils.segment.dataloaders import create_dataloader  # noqa: E402
from utils.segment.general import process_mask, process_mask_upsample, scale_image  # noqa: E402
from utils.segment.loss import ComputeLoss  # noqa: E402
from utils.torch_utils import select_device  # noqa: E402

CLASS_COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]  # BGR: class 0 red, 1 green


def prepare_logger(log_dir, log_filename):
    """Configure loguru logger with file output"""
    log_path = os.path.join(log_dir, log_filename)
    logger.remove()  # Remove default handler
    logger.add(log_path, format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}")
    logger.add(lambda msg: print(msg, end=""))  # Keep console output


def stage(name):
    logger.info('')
    logger.info(f'========== {name} ==========')


# ------------------------------------------------------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------------------------------------------------------
def variant_settings(dw, name):
    """Settings of one trained run, read from its opt.yaml (what train.py really used)."""
    if name not in dw.variants:
        # this is the experiments that we have set with there values.
        # like that you can switch very easily
        raise SystemExit(f'Unknown variant {name}; known: {list(dw.variants)}')
    v = dw.variants[name]
    #location of the run
    run_dir = os.path.join(dw.results_root, v.run)
    # load the opt of the run
    opt = OmegaConf.load(os.path.join(run_dir, 'opt.yaml'))
    imgsz = opt.imgsz if isinstance(opt.imgsz, int) else max(opt.imgsz)
    fixed_shape = opt.get('fixed_shape', None)
    # creating the omega conf as i want to create it.
    return OmegaConf.create({
        'name': name,
        'note': v.get('note', ''),
        'mask_map': v.get('mask_map', None),
        'weights': os.path.join(run_dir, 'weights', 'best.pt'),
        'cfg': '',  # architecture stored in best.pt
        'hyp': OmegaConf.to_container(opt.hyp, resolve=True),
        'imgsz': int(imgsz),
        'fixed_shape': list(fixed_shape) if fixed_shape else [],
        'mask_ratio': int(opt.mask_ratio),
        'overlap': not bool(opt.get('no_overlap', False)),
        'train_args': {k: opt.get(k) for k in ('weights', 'cfg', 'epochs', 'batch_size', 'optimizer', 'cos_lr',
                                               'seed', 'imgsz', 'fixed_shape', 'mask_ratio', 'no_overlap')},
    })


def manual_settings(dw):
    """Settings written directly in the config (variant: "")."""
    return OmegaConf.create({
        'name': 'manual', 'note': '', 'mask_map': None,
        'weights': dw.weights, 'cfg': dw.cfg,
        'hyp': OmegaConf.to_container(OmegaConf.load(dw.hyp), resolve=True),
        'imgsz': dw.imgsz, 'fixed_shape': list(dw.fixed_shape), 'mask_ratio': dw.mask_ratio, 'overlap': dw.overlap,
        'train_args': {},
    })


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def build_model(s, nc, device):
    """Same steps as segment/train.py (pretrained branch): build from yaml, copy the matching weights."""
    ckpt = torch.load(s.weights, map_location='cpu', weights_only=False)
    model = SegmentationModel(s.cfg or ckpt['model'].yaml, ch=3, nc=nc).to(device)
    exclude = ['anchor'] if s.cfg else []
    csd = intersect_dicts(ckpt['model'].float().state_dict(), model.state_dict(), exclude=exclude)
    model.load_state_dict(csd, strict=False)
    logger.info(f'Weights {s.weights}: transferred {len(csd)}/{len(model.state_dict())} tensors')
    if len(csd) < len(model.state_dict()):
        logger.warning('Not all tensors were transferred (other nc or other architecture): those layers are random, '
                       'so the inference stage shows poor predictions. Normal when starting from yolov5s-seg.pt.')
    return model


def attach_hyp(model,
               hyp,
               nc,
               imgsz,
               fixed_shape):
    """Same hyp scaling as segment/train.py before ComputeLoss is created."""
    nl = model.model[-1].nl
    hyp['box'] *= 3 / nl
    hyp['cls'] *= nc / 80 * 3 / nl
    area_ratio = fixed_shape[0] * fixed_shape[1] / 640 ** 2 if fixed_shape else (imgsz / 640) ** 2
    hyp['obj'] *= area_ratio * 3 / nl
    hyp['label_smoothing'] = 0.0
    model.nc = nc
    model.hyp = hyp
    logger.info(f"Scaled loss gains: box {hyp['box']:.4f}, obj {hyp['obj']:.4f}, cls {hyp['cls']:.4f}, "
                f"mask_max {hyp.get('mask_max', 0)}, seg_gain {hyp.get('seg_gain', 1.0)}, "
                f"dice_gain {hyp.get('dice_gain', 0.0)}, scale {hyp.get('scale')}, mosaic {hyp.get('mosaic')}")


def object_masks_of_image(masks, targets, image_index, overlap):
    """Binary training mask of every object of one image, in the order of its rows in targets."""
    rows = (targets[:, 0] == image_index).nonzero().squeeze(1)
    if overlap:  # one index map per image: pixel value k = object k (1-based), later objects paint over earlier
        index_map = masks[image_index]
        return [(index_map == k + 1) for k in range(len(rows))], rows
    return [masks[r].bool() for r in rows], rows  # one mask per object (rows of all images, concatenated)


def overlay(img_chw, obj_masks, classes, boxes_xyxy):
    """Image (CHW, RGB, uint8) with each object mask coloured by class and its box."""
    img = np.ascontiguousarray(img_chw.cpu().numpy().transpose(1, 2, 0)[:, :, ::-1])  # RGB CHW to BGR HWC
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    for m, c in zip(obj_masks, classes):
        m = cv2.resize(m.cpu().numpy().astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        out[m] = 0.6 * out[m] + 0.4 * np.array(CLASS_COLORS[int(c) % len(CLASS_COLORS)], dtype=np.float32)
    out = out.astype(np.uint8)
    for box, c in zip(boxes_xyxy, classes):
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(out, (x1, y1), (x2, y2), CLASS_COLORS[int(c) % len(CLASS_COLORS)], 1)
    return out


def make_loader(s, data_dict, split, gs, batch_size, augment, shuffle, mask_ratio, overlap):
    fixed_shape = tuple(s.fixed_shape) if s.fixed_shape else None
    loader, dataset = create_dataloader(data_dict[split], s.imgsz, batch_size, gs, hyp=dict(s.hyp), augment=augment,
                                        workers=0, shuffle=shuffle, mask_downsample_ratio=mask_ratio,
                                        overlap_mask=overlap, fixed_shape=fixed_shape, prefix='debug: ')
    return loader, dataset


# ------------------------------------------------------------------------------------------------------------------
# mode: walkthrough
# ------------------------------------------------------------------------------------------------------------------
def walkthrough(config, s, data_dict, device):
    dw = config
    nc = int(data_dict['nc'])
    fixed_shape = tuple(s.fixed_shape) if s.fixed_shape else None
    hyp = dict(s.hyp)
    if s.train_args:
        logger.info(f'Variant {s.name}: {s.note}  (mask mAP50-95 {s.mask_map})')
        logger.info(f'Trained with: {dict(s.train_args)}')

    # ---------------------------------------------------------------------------------------------------------
    stage('1. MODEL  (models/yolo.py SegmentationModel, Segment; models/common.py Proto)')
    model = build_model(s, nc, device)
    head = model.model[-1]  # Segment
    logger.info(f'Segment head: nc={head.nc}, nm={head.nm} mask coefficients, na={head.na} anchors per cell, '
                f'no={head.no} numbers per anchor (= 4 box + 1 obj + nc + nm)')
    logger.info(f'Strides {head.stride.tolist()}, anchors (in grid cells) {head.anchors.tolist()}')
    logger.info(f'Proto: {head.proto}')
    attach_hyp(model, hyp, nc, s.imgsz, fixed_shape)
    if dw.pause:
        breakpoint()  # try: p model.model[-1].proto ; p head.m ; p model.yaml

    # ---------------------------------------------------------------------------------------------------------
    stage('2. DATA  (utils/segment/dataloaders.py __getitem__, load_mosaic, polygons2masks*, collate_fn)')
    gs = max(int(model.stride.max()), 32)
    s_hyp = OmegaConf.merge(s, {'hyp': hyp})
    loader, dataset = make_loader(s_hyp, data_dict, dw.split, gs, dw.batch_size, dw.augment, dw.shuffle,
                                  s.mask_ratio, s.overlap)
    for n_skip, (imgs, targets, paths, shapes, masks) in enumerate(loader):  # first batch where every image has objects
        if all((targets[:, 0] == i).any() for i in range(imgs.shape[0])) or n_skip >= 50:
            break
    if n_skip:
        logger.info(f'Skipped {n_skip} batches with an image without objects (background images exist in the data)')
    logger.info(f'imgs    {tuple(imgs.shape)} {imgs.dtype} (batch, 3 RGB, height, width), values 0-255')
    logger.info(f'targets {tuple(targets.shape)}: one row per object [image index, class, x, y, w, h], '
                f'xywh normalised 0-1')
    for i, pth in enumerate(paths):
        n_i = int((targets[:, 0] == i).sum())
        cls_i = targets[targets[:, 0] == i, 1].long().bincount(minlength=nc).tolist()
        logger.info(f'  image {i}: {n_i} objects, per class {cls_i}, (first) image {os.path.basename(pth)}')
    if s.overlap:
        logger.info(f'masks   {tuple(masks.shape)} {masks.dtype}: OVERLAP mode, one index map per image '
                    f'(pixel = object number, 0 = background), size = image / mask_ratio {s.mask_ratio}')
    else:
        logger.info(f'masks   {tuple(masks.shape)} {masks.dtype}: NO-OVERLAP mode, one 0/1 mask per object '
                    f'(rows match targets rows), size = image / mask_ratio {s.mask_ratio}')
    obj_masks, rows = object_masks_of_image(masks, targets, 0, s.overlap)
    classes = targets[rows, 1].long()
    for c in range(nc):
        areas = [int(m.sum()) for m, k in zip(obj_masks, classes) if k == c]
        if areas:
            logger.info(f"  image 0, class {c} ({data_dict['names'][c]}): {len(areas)} masks, mean "
                        f"{np.mean(areas):.0f} mask pixels, {sum(a == 0 for a in areas)} masks empty")
    h, w = imgs.shape[2:]
    boxes = targets[rows, 2:6].clone()
    boxes_xyxy = torch.stack([(boxes[:, 0] - boxes[:, 2] / 2) * w, (boxes[:, 1] - boxes[:, 3] / 2) * h,
                              (boxes[:, 0] + boxes[:, 2] / 2) * w, (boxes[:, 1] + boxes[:, 3] / 2) * h], 1)
    gt_png = os.path.join(dw.save_dir, 'stage2_training_masks_image0.png')
    cv2.imwrite(gt_png, overlay(imgs[0], obj_masks, classes, boxes_xyxy))
    logger.info(f'Saved {gt_png}: the masks the loss really trains on ('
                f'{"overlap: an object inside another one cuts a hole in it" if s.overlap else "no-overlap: full masks"})')
    if dw.pause:
        breakpoint()  # try: p targets[:5] ; p masks[0].unique() ; p dataset.mosaic_border ; p dataset.fixed_shape

    # ---------------------------------------------------------------------------------------------------------
    stage('3. FORWARD, TRAIN MODE  (models/yolo.py Segment.forward, Detect.forward)')
    model.train()
    imgs_f = imgs.to(device).float() / 255  # same as train.py
    p, proto = model(imgs_f)
    for i, pi in enumerate(p):
        logger.info(f'p[{i}] {tuple(pi.shape)}: (batch, anchors, grid y, grid x, no), stride {int(head.stride[i])}')
    logger.info(f'proto {tuple(proto.shape)}: (batch, nm prototype masks, height, width) = input / '
                f'{imgs_f.shape[2] // proto.shape[2]}')
    if dw.pause:
        breakpoint()  # try: p p[0][0, 0, 40, 70] (the 4+1+nc+nm raw numbers of one anchor)

    # ---------------------------------------------------------------------------------------------------------
    stage('4. TARGET MATCHING  (utils/segment/loss.py ComputeLoss.build_targets)')
    compute_loss = ComputeLoss(model, overlap=s.overlap)
    targets_d, masks_d = targets.to(device), masks.to(device)
    tcls, tbox, indices, anchors, tidxs, xywhn = compute_loss.build_targets(p, targets_d)
    for i in range(head.nl):
        logger.info(f'layer {i} (stride {int(head.stride[i])}): {len(indices[i][0])} matched (anchor, cell) pairs '
                    f'for {len(targets)} objects; tidxs = which object (overlap: 1-based per image)')
    if dw.pause:
        breakpoint()  # try: b, a, gj, gi = indices[0] ; p tidxs[0][:10] ; p tcls[0][:10]

    # ---------------------------------------------------------------------------------------------------------
    stage('5. LOSS + BACKWARD  (utils/segment/loss.py __call__, single_mask_loss)')
    loss, loss_items = compute_loss((p, proto), targets_d, masks=masks_d)
    lbox, lseg, lobj, lcls = loss_items.tolist()
    logger.info(f'loss {loss.item():.4f} (= sum x batch {imgs.shape[0]}): box {lbox:.4f}, seg {lseg:.4f}, '
                f'obj {lobj:.4f}, cls {lcls:.4f}')
    loss.backward()
    for name, mod in (('proto.cv3', head.proto.cv3), ('head conv m[0]', head.m[0])):
        grads = [q.grad.flatten() for q in mod.parameters() if q.grad is not None]
        if grads:
            logger.info(f'gradient norm {name}: {torch.cat(grads).norm().item():.4f}')
    if torch.cuda.is_available():
        logger.info(f'peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')
    if dw.pause:
        breakpoint()  # try: step into compute_loss with  s  after setting a breakpoint in loss.py

    # ---------------------------------------------------------------------------------------------------------
    stage('6. INFERENCE  (eval forward, utils/general.py non_max_suppression, utils/segment/general.py process_mask)')
    model.eval()
    with torch.no_grad():
        preds, protos, _ = model(imgs_f)
    logger.info(f'preds {tuple(preds.shape)}: (batch, all anchors of all layers, 4 box xywh pixels + obj + nc '
                f'+ nm) - same as ONNX output0')
    logger.info(f'protos {tuple(protos.shape)} - same as ONNX output1')
    dets = non_max_suppression(preds, dw.conf_thres, dw.iou_thres, max_det=dw.max_det, nm=protos.shape[1])
    det0 = dets[0]
    logger.info(f'NMS image 0: {tuple(det0.shape)} = (detections, 4 box xyxy + conf + class + nm coefficients)')
    if len(det0):
        pred_masks = process_mask(protos[0], det0[:, 6:], det0[:, :4], imgs_f.shape[2:], upsample=True,
                                  thres=dw.mask_thres)
        logger.info(f'process_mask image 0: {tuple(pred_masks.shape)} = coefficients @ protos, sigmoid, crop to '
                    f'box, upsample, > {dw.mask_thres}')
        pred_png = os.path.join(dw.save_dir, 'stage6_predictions_image0.png')
        cv2.imwrite(pred_png, overlay(imgs[0], list(pred_masks), det0[:, 5].long(), det0[:, :4]))
        logger.info(f'Saved {pred_png}')
    else:
        logger.warning(f'No detections above conf {dw.conf_thres} (random head? see stage 1 warning)')
    if dw.pause:
        breakpoint()  # try: p det0[:3, :6] ; p pred_masks.sum((1, 2))[:10]
    logger.info('Done.')
    return loss_items


# ------------------------------------------------------------------------------------------------------------------
# mode: compare
# ------------------------------------------------------------------------------------------------------------------
def to_original(mask_hw, input_hw, shape):
    """Binary mask at network input size to the original image size (undo the letterbox)."""
    (h0, w0), ratio_pad = shape
    m = scale_image(tuple(input_hw), mask_hw.astype(np.float32)[:, :, None], (h0, w0), ratio_pad=ratio_pad)
    return m[:, :, 0] > 0.5


def proto_upsample_name(proto):
    """Which extra 2x upsample the Proto module has (models/common.py Proto, argument up)."""
    up2 = getattr(proto, 'up2', None)
    if up2 is None:
        return 'none (original, stride 4)'
    if isinstance(up2[0], torch.nn.ConvTranspose2d):
        return 'up=2: ConvTranspose 2x2'
    conv = up2[1].conv
    return 'resize_dw: bilinear + depthwise 3x3' if conv.groups > 1 else 'resize_conv: bilinear + 3x3'


def forward_ms(model, imgs_f, runs):
    one = imgs_f[:1]
    with torch.no_grad():
        for _ in range(3):
            model(one)
        if imgs_f.is_cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(runs):
            model(one)
        if imgs_f.is_cuda:
            torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000


def evaluate_variant(cfg_c, s, data_dict, device):
    """Predictions of one trained model on the compare images, mapped back to the original images."""
    ckpt = torch.load(s.weights, map_location='cpu', weights_only=False)
    model = ckpt['model'].float().to(device).eval()
    head = model.model[-1]
    gs = max(int(model.stride.max()), 32)
    # mask_ratio 1 and no-overlap: one full-resolution ground-truth mask per object, only for the IoU
    loader, _ = make_loader(s, data_dict, cfg_c.split, gs, cfg_c.n_images, False, False, 1, False)
    imgs, targets, paths, shapes, gt_masks = next(iter(loader))
    imgs_f = imgs.to(device).float() / 255
    with torch.no_grad():
        preds, protos, _ = model(imgs_f)
    dets = non_max_suppression(preds, cfg_c.conf_thres, cfg_c.iou_thres, max_det=cfg_c.max_det, nm=protos.shape[1])
    ms = forward_ms(model, imgs_f, cfg_c.timing_runs)
    per_image, obj_ious = [], []
    for i, det in enumerate(dets):
        input_hw = imgs.shape[2:]
        rows = targets[:, 0] == i
        gt_obj = gt_masks[rows].to(device).float()  # (m, H, W), one mask per ground-truth object
        if len(det):
            pm = process_mask_upsample(protos[i], det[:, 6:], det[:, :4], input_hw, thres=cfg_c.mask_thres)
            pred = pm.any(0).cpu().numpy()
            if len(gt_obj):  # per object: IoU with the best-matching prediction (what mAP50-95 is sensitive to)
                g, q = gt_obj.flatten(1), pm.float().flatten(1)
                inter = g @ q.T
                iou = inter / (g.sum(1, keepdim=True) + q.sum(1)[None] - inter).clamp(min=1)
                obj_ious += iou.max(1)[0].tolist()
        else:
            pred = np.zeros(tuple(input_hw), dtype=bool)
            obj_ious += [0.0] * len(gt_obj)
        gt = gt_obj.bool().any(0).cpu().numpy() if len(gt_obj) else np.zeros_like(pred)
        pred0, gt0 = to_original(pred, input_hw, shapes[i]), to_original(gt, input_hw, shapes[i])
        inter, union = np.logical_and(pred0, gt0).sum(), np.logical_or(pred0, gt0).sum()
        per_image.append({'path': paths[i], 'pred': pred0, 'gt': gt0, 'iou': inter / max(union, 1),
                          'n_pred': len(det), 'n_gt': int(rows.sum())})
    obj_ious = np.array(obj_ious)
    if cfg_c.save_protos:  # the prototype masks of the first image: what the masks are built from
        save_protos(protos[0], os.path.join(cfg_c.save_dir, f'protos_{s.name}.jpg'))
    info = {
        'name': s.name, 'note': s.note, 'mask_map': s.mask_map,
        'input': f'{imgs.shape[2]}x{imgs.shape[3]}', 'proto': f'{protos.shape[2]}x{protos.shape[3]}',
        'nm': int(head.nm), 'proto_up': proto_upsample_name(head.proto),
        'params_m': sum(p.numel() for p in model.parameters()) / 1e6, 'ms': ms,
        'mean_iou': float(np.mean([r['iou'] for r in per_image])),
        'obj_iou': float(obj_ious.mean()) if len(obj_ious) else 0.0,
        'obj_090': float((obj_ious >= 0.90).mean()) if len(obj_ious) else 0.0,
        'obj_095': float((obj_ious >= 0.95).mean()) if len(obj_ious) else 0.0,
        'n_obj': len(obj_ious),
        'mask_ratio': s.mask_ratio, 'mosaic': s.hyp.get('mosaic'), 'scale': s.hyp.get('scale'),
        'epochs': s.train_args.get('epochs'),
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return info, per_image


def save_protos(proto, path):
    """All prototype masks of one image in a grid, each scaled to 0-255 on its own."""
    p = proto.float().cpu().numpy()
    nm, h, w = p.shape
    cols = 8
    rows = (nm + cols - 1) // cols
    grid = np.zeros((rows * (h + 4), cols * (w + 4)), dtype=np.uint8)
    for k in range(nm):
        x = p[k]
        x = (x - x.min()) / max(float(x.max() - x.min()), 1e-6) * 255
        r, c = divmod(k, cols)
        grid[r * (h + 4):r * (h + 4) + h, c * (w + 4):c * (w + 4) + w] = x.astype(np.uint8)
    cv2.imwrite(path, cv2.applyColorMap(grid, cv2.COLORMAP_VIRIDIS))


def zoom_box(gt, zoom):
    """Box (x1, y1, x2, y2) around the ground-truth object nearest to the image centre, `zoom` times its size."""
    h, w = gt.shape
    n, _, stats, cent = cv2.connectedComponentsWithStats(gt.astype(np.uint8))
    if n < 2:
        return w // 3, h // 3, 2 * w // 3, 2 * h // 3
    k = 1 + int(np.argmin(((cent[1:] - (w / 2, h / 2)) ** 2).sum(1)))
    x, y, bw, bh = stats[k, :4]
    cx, cy, half = x + bw / 2, y + bh / 2, max(bw, bh) * zoom / 2
    return (int(max(cx - half, 0)), int(max(cy - half, 0)), int(min(cx + half, w)), int(min(cy + half, h)))


def draw_panel(img0, pred, gt, title, box):
    out = img0.astype(np.float32)
    out[pred] = 0.6 * out[pred] + 0.4 * np.array((0, 0, 255), dtype=np.float32)  # prediction: red
    out = out.astype(np.uint8)
    contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 1)  # ground truth: white line
    x1, y1, x2, y2 = box
    crop = out[y1:y2, x1:x2]
    h, w = out.shape[:2]
    full = out.copy()
    cv2.rectangle(full, (x1, y1), (x2, y2), (0, 255, 255), 3)
    full = cv2.resize(full, (900, int(900 * h / w)))
    crop = cv2.resize(crop, (int(full.shape[0] * (x2 - x1) / max(y2 - y1, 1)), full.shape[0]),
                      interpolation=cv2.INTER_NEAREST)
    panel = np.concatenate([full, crop], 1)
    cv2.rectangle(panel, (0, 0), (panel.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(panel, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def compare(config, data_dict, device):
    dw = config
    cfg_c = dw.compare
    names = list(dw.compare_sets[cfg_c.set])
    stage(f'COMPARE set "{cfg_c.set}": {names}')
    infos, results = [], []
    cfg_c.save_dir = dw.save_dir
    for name in names:
        s = variant_settings(dw, name)
        logger.info(f'{name}: {s.note}')
        info, per_image = evaluate_variant(cfg_c, s, data_dict, device)
        infos.append(info)
        results.append(per_image)
        logger.info(f"  input {info['input']}, prototypes {info['nm']} x {info['proto']} (extra upsample "
                    f"{info['proto_up']}), {info['params_m']:.2f} M parameters, {info['ms']:.1f} ms/image here, "
                    f"mask IoU on these {cfg_c.n_images} images {info['mean_iou']:.4f}, "
                    f"mask mAP50-95 (full val, report) {info['mask_map']}")

    header = ('| Variant | Change | Epochs | Input | Prototypes | mask_ratio | mosaic | scale | Params M | ms here '
              '| Object IoU | IoU>=0.90 | IoU>=0.95 | Mask mAP50-95 (report) |')
    lines = [header, '|' + '---|' * 14]
    for x in infos:
        lines.append(f"| {x['name']} | {x['note']} | {x['epochs']} | {x['input']} | {x['nm']} x {x['proto']} "
                     f"({x['proto_up']}) | {x['mask_ratio']} | {x['mosaic']} | {x['scale']} | {x['params_m']:.2f} "
                     f"| {x['ms']:.1f} | {x['obj_iou']:.4f} | {x['obj_090']:.1%} | {x['obj_095']:.1%} "
                     f"| {x['mask_map']} |")
    table_path = os.path.join(dw.save_dir, f'compare_{cfg_c.set}.md')
    with open(table_path, 'w') as fh:
        fh.write(f'# Compare set {cfg_c.set}\n\nData: {dw.data_yaml} ({cfg_c.split}, first {cfg_c.n_images} '
                 f'images). conf {cfg_c.conf_thres}, mask threshold {cfg_c.mask_thres}. "ms here" = this GPU, '
                 f'FP32, batch 1, not comparable with the report times. Object IoU = mask IoU of each ground-truth '
                 f'object with its best prediction (mean, and share of objects above 0.90 / 0.95); only '
                 f'{infos[0]["n_obj"]} objects, so small differences are noise. Mask mAP50-95 = full val '
                 f'report.\n\n' + '\n'.join(lines) + '\n')
    logger.info('\n' + '\n'.join(lines))
    logger.info(f'Saved {table_path}')

    for i in range(len(results[0])):
        img0 = cv2.imread(results[0][i]['path'])
        box = zoom_box(results[0][i]['gt'], cfg_c.zoom)
        panels = [draw_panel(img0, r[i]['pred'], r[i]['gt'],
                             f"{x['name']}: IoU {r[i]['iou']:.4f}, {r[i]['n_pred']} pred / {r[i]['n_gt']} GT, "
                             f"input {x['input']}, protos {x['nm']}x{x['proto']}", box)
                  for x, r in zip(infos, results)]
        width = max(p.shape[1] for p in panels)
        panels = [np.pad(p, ((0, 0), (0, width - p.shape[1]), (0, 0))) for p in panels]
        png = os.path.join(dw.save_dir, f'compare_{cfg_c.set}_image{i}_{os.path.splitext(os.path.basename(results[0][i]["path"]))[0]}.jpg')
        cv2.imwrite(png, np.concatenate(panels, 0))
        logger.info(f'Saved {png} (red = prediction, white line = ground truth, right = zoom of the yellow box)')
    return infos


def main(config):
    dw = config
    device = select_device(dw.device)
    init_seeds(dw.seed, deterministic=True)
    data_dict = check_dataset(dw.data_yaml)
    logger.info(f"Dataset {dw.data_yaml}: nc={data_dict['nc']}, names={data_dict['names']}")
    if dw.mode == 'compare':
        return compare(config, data_dict, device)
    s = variant_settings(dw, dw.variant) if dw.variant else manual_settings(dw)
    return walkthrough(config, s, data_dict, device)


if __name__ == '__main__':
    # Load configuration
    config = OmegaConf.load('Config/debug_walkthrough.yaml')
    os.environ['CUDA_LAUNCH_BLOCKING'] = str(config.environment.cuda_launch_blocking)

    # Generate timestamp and run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dw = config
    tag = f'compare_{dw.compare.set}' if dw.mode == 'compare' else (dw.variant or 'manual')
    run_dir = os.path.join('bin', f'Run_{timestamp}_debug_{tag}')
    os.makedirs(run_dir, exist_ok=True)
    dw.save_dir = run_dir
    OmegaConf.save(config, os.path.join(run_dir, 'config_used.yaml'))
    prepare_logger(run_dir, 'debug_walkthrough.log')

    main(config)
