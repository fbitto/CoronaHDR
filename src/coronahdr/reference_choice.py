"""Display-only reference quality estimates on masked registration images."""
import base64
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, binary_erosion

from .alignment_preview import thumbnail
from .registration import valid_mask

WEIGHTS = dict(detail=30, usable=25, exposure=20, overlap=15, limb=10)


def png(image):
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('Thumbnail encoding failed')
    return base64.b64encode(data).decode('ascii')


def rank_frames(images, inputs, recipe, factor):
    roi = recipe['processing'].get('registration_roi_xywh') or (0, 0)
    automatic = recipe['processing'].get('automatic_reference', recipe.get('reference'))
    entries, footprints = [], []
    for i, frame in enumerate(images):
        if frame is None:
            continue
        metadata = {**recipe['frames'][i].get('overrides', {}), **inputs[i]['metadata']}
        mono = frame.mono
        h, w = mono.shape
        good = valid_mask(frame) & (mono > 0) & np.isfinite(mono)
        disk = metadata.get('lunar_disk')
        if disk:
            x, y, radius = disk
            x, y = (x-roi[0])/factor, (y-roi[1])/factor
            radius /= factor
            yy, xx = np.ogrid[:h, :w]
            distance = (xx-x)**2 + (yy-y)**2
            ring = (distance > (1.05*radius)**2) & (distance < (3*radius)**2)
            inner = ring & (distance < (1.3*radius)**2)
        else:
            x, y = w/2, h/2
            inner = ring = np.ones_like(good)
        # Compare the same coarse field relative to the Moon across all frames.
        dy, dx = np.mgrid[-.5:.5:96j, -.5:.5:96j]
        iy, ix = np.rint(y+dy*h).astype(int), np.rint(x+dx*w).astype(int)
        footprints.append((iy>=0)&(iy<h)&(ix>=0)&(ix<w)&good[iy.clip(0,h-1), ix.clip(0,w-1)])
        mask = binary_erosion(good & ring, iterations=4)
        signal = np.log(np.where(good, mono, 1)).astype(np.float32)
        fine = gaussian_filter(signal, 1)
        structure = np.abs(fine-gaussian_filter(signal, 2))[mask]
        noise = np.abs(signal-fine)[mask]
        # A ratio retains distinctions even when sensor noise dominates fine structure.
        detail = float(np.percentile(structure, 90)/(np.median(noise)+1e-4)) if structure.size else 0.
        # A large usable outer field can hide a clipped inner corona.
        broad = float((good & ring).sum()/max(1,ring.sum()))
        near = float((good & inner).sum()/max(1,inner.sum()))
        usable = 2*near*broad/max(1e-12,near+broad)
        entries.append(dict(index=i, name=Path(inputs[i]['path']).name,
            automatic=i == automatic, thumbnail=png(thumbnail(frame, max(1,(max(w,h)+479)//480))),
            detail=detail, usable=usable, inner_fraction=near, field_fraction=broad,
            exposure=float(metadata.get('exposure_s') or frame.scale),
            limb=metadata.get('lunar_mask_fit_median_residual_px'), eligible=bool(mask.sum()>=256)))
    common = np.mean(footprints, axis=0)
    median = np.median(np.log([r['exposure'] for r in entries]))
    for row, footprint in zip(entries, footprints):
        row['overlap'] = float(common[footprint].sum()/max(1,common.sum()))
        row['quality'] = {}
    for key, weight in WEIGHTS.items():
        values = np.array([r[key] if r[key] is not None else np.nan for r in entries], float)
        if key == 'exposure':
            values = -abs(np.log(values)-median)
        if key == 'limb':
            values = -values
        valid = np.isfinite(values)
        scores = np.full(len(entries), 50.)
        if valid.any() and np.ptp(values[valid]) > 1e-10:
            scores[valid] = 100*(values[valid]-values[valid].min())/np.ptp(values[valid])
            if key == 'detail':
                # Do not stretch modest noise differences to the entire 30 point range.
                scores[valid] = 100*values[valid]/(values[valid]+np.median(values[valid])+1e-8)
        for r, score in zip(entries, scores):
            r['quality'][key] = round(float(score), 1)
    for r in entries:
        r['score'] = round(sum(r['quality'][k]*v for k,v in WEIGHTS.items())/100, 1)
    return sorted(entries, key=lambda r:(not r['eligible'], -r['score'], r['index']))


def choose(rows):
    if os.environ.get('CORONAHDR_INTERACTIVE') != '1':
        raise ValueError('Reference selection requires the desktop')
    folder = Path(os.environ['CORONAHDR_ALIGNMENT_DIR'])
    folder.mkdir(exist_ok=True)
    (folder/'candidates.json').write_text(json.dumps(rows,allow_nan=False))
    print('CORONAHDR_REFERENCE', flush=True)
    choice = json.loads(input())
    if type(choice) is not int or not any(r['eligible'] and r['index']==choice for r in rows):
        raise ValueError('Reference selection cancelled. Prepared images retained.')
    return choice
