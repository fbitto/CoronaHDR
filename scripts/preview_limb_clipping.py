"""Experimental display only. Preserve the measured master and all its masks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rawpy
import tifffile
from astropy.io import fits
from scipy.ndimage import maximum_filter
from coronahdr.aesthetic import apply_match, feather_reliability
from coronahdr.streaming import load_cached_run, sample_band


def validate(rgb, raw, available, threshold, white):
    """Simulate clipping all bright samples, training only on lower exposures within this frame."""
    train = available & (raw >= 4000) & (raw < threshold)
    held = available & (raw >= threshold) & (raw < white)
    target = available & (raw >= white)
    if train.sum() < 12 or held.sum() < 12 or not target.any():
        raise ValueError('Insufficient local comparison samples')
    def predict(training, query):
        color = np.log(rgb[training][:,1:])
        query_color = np.log(rgb[query][:,1:])
        distance = np.linalg.norm(query_color[:,None]-color[None],axis=2)
        nearest = np.argsort(distance,axis=1)[:,:12]
        ratio = np.log(rgb[training][:,0])-color.mean(axis=1)
        return np.exp(query_color.mean(axis=1)+np.median(ratio[nearest],axis=1))
    ratio = predict(train, held)/rgb[held][:,0]
    predicted = predict(train | held, target)
    return dict(training=int(train.sum()), held_out=int(held.sum()), test_threshold=threshold,
                median_absolute_relative_error=float(np.median(abs(ratio-1))),
                p90_absolute_relative_error=float(np.percentile(abs(ratio-1),90)),
                median_predicted_over_actual=float(np.median(ratio)),
                predicted_clipped_red=predicted.tolist(), recorded_clipped_red=rgb[target][:,0].tolist())


def mix(base, total, candidate, weight, eligible):
    """Never fill a gap or change a pixel outside the marked footprint."""
    active = eligible & (total > 0) & (weight > 0) & np.isfinite(base).all(axis=-1)
    if not np.isfinite(candidate[active]).all():
        raise ValueError('Invalid source data')
    share = np.zeros_like(total, dtype=float)
    share[active] = weight[active]/(weight[active]+total[active])
    result = base.copy()
    result[active] += (candidate[active]-base[active])*share[active,None]
    return result, share


def experiment(folder, output, index, center):
    report = json.loads((folder/'report.json').read_text())
    source = Path(report['source_product'])
    frames, inputs, _ = load_cached_run(source,json.loads((source/'report.json').read_text())['recipe'])
    j = report['accepted_indices'].index(index)
    transform = report['transformations'][j]
    item = inputs[index]
    f = frames[index]
    meta = report['output']
    match = json.loads((folder/'matching.json').read_text())
    record = match['records'][j]
    if (item['metadata']['source_sha256'] != report['inputs'][index]['metadata']['source_sha256']
            or transform['index'] != index or record['input_index'] != index
            or meta['weight_mode'] != 'feathered_reliability'):
        raise ValueError('Incompatible source, pose or weighting')
    white = np.unique(item['metadata']['white_level'])
    if len(white) != 1 or item['metadata']['state'] != 'linear_cfa':
        raise ValueError('Requires Bayer data with a common white level')
    white = float(white[0])
    cx, cy = center
    sy, sx = cy-96, cx-96
    area = np.s_[sy:sy+192,sx:sx+192]
    with rawpy.imread(item['path']) as sensor:
        if sensor.raw_image_visible.shape != f.data.shape[:2] or min(sy,sx)<0:
            raise ValueError('Invalid sensor coordinates')
        raw = sensor.raw_image_visible[area].copy()
        colors = np.array(list(sensor.color_desc.decode()))[sensor.raw_colors_visible[area]]
    if raw.shape != (192,192):
        raise ValueError('Patch reaches sensor edge')
    aux = {k:v[area] for k,v in f.auxiliary.items()}
    lunar = np.load(report['lunar_margin_masks'][str(index)],mmap_mode='r')[area]
    valid = aux['coverage'] & ~lunar & ~aux['defective'] & ~aux['low_signal']
    clipped = raw >= white
    red = colors == 'R'
    yy,xx = np.indices(raw.shape)-96
    roi = (abs(xx)<=14) & (abs(yy)<=40)
    bad_other = maximum_filter(clipped & ~red, size=3)
    rgb = f.data[area]
    available = roi & valid & red & ~bad_other & (rgb>0).all(axis=-1)
    evaluation = validate(rgb,raw,available,9000,white)
    sites = available & clipped & (abs(xx)<=8) & (abs(yy)<=8)
    if not sites.any() or not np.array_equal(sites,available & clipped):
        raise ValueError('Expected isolated red clipping near the requested location')
    # Preserve the measured green/blue channels. The calibrated red values in
    # these footprints are censored readings, never scientific measurements.
    affected = maximum_filter(sites,size=3)
    other = maximum_filter(clipped & ~sites,size=3)
    if np.any(affected & ~aux['saturation']):
        raise ValueError('Detector and preparation saturation maps disagree')
    allowed = valid & ~(aux['saturation'] & ~affected) & ~other
    eligible = aux['coverage'] & ~lunar & ~(aux['saturation'] & ~affected) & ~other
    weights = feather_reliability(aux['soft_weight'],eligible,meta['feather_native_px'],
                                  meta['weight_smoothing_sigma_native_px'])
    pose = np.asarray(transform['matrix_yx'])
    y,x = np.rint((pose @ [cy,cx,1])[:2]).astype(int)-32
    local = pose.copy()
    local[:2,2] += pose[:2,:2] @ [sy,sx]-[y,x]
    def sample(data):
        return sample_band(data,local,0,64,64)
    oy,ox = meta['origin_reference_yx']
    region = np.s_[y-oy:y-oy+64,x-ox:x-ox+64]
    base = tifffile.memmap(folder/'master.tiff',mode='r')
    original = base[region]
    total = fits.getdata(folder/'weight.fits',memmap=True)[region]
    existing = fits.getdata(folder/f'frame_{j:03d}'/'weight.fits',memmap=True)[region]
    use = (sample(affected)>1.e-9) & (sample(allowed)>=1-1.e-9) & (existing==0)
    if not use.any() or use[[0,-1]].any() or use[:,[0,-1]].any():
        raise ValueError('Empty or truncated preview footprint')
    ygrid,xgrid = np.ogrid[y:y+64,x:x+64]
    candidate = apply_match(sample(rgb)/f.scale,record['parameters'],ygrid,xgrid,match['domain_yx'])
    # Trial confidence, explicitly recorded rather than fitted to the output.
    confidence = .25
    out,share = mix(original,total,candidate,confidence*sample(weights),use)
    mask = share>0
    if not mask.any():
        raise ValueError('No supported display samples')
    output.mkdir(parents=True,exist_ok=False)
    label = 'Aesthetic experiment: censored red, not measured HDR'
    preview = tifffile.memmap(output/'experimental.tiff',shape=base.shape,dtype=base.dtype,
                               photometric='rgb',description=label)
    preview[:] = base
    preview[region] = out
    preview.flush()
    flags = np.zeros(base.shape[:2],dtype=np.uint8)
    flags[region] = mask
    tifffile.imwrite(output/'estimated-mask.tiff',flags*255,description='255 where clipped-red exposure contributes')
    with (folder/'master.tiff').open('rb') as stream:
        digest = hashlib.file_digest(stream,'sha256').hexdigest()
    audit = dict(qualification=label,source_master=str(folder),source_sha256=digest,frame=index,
        raw_source=item['path'],raw_sha256=item['metadata']['source_sha256'],
        sensor_sites_xy=np.column_stack([xx[sites]+cx,yy[sites]+cy]).tolist(),
        validation=evaluation,confidence=confidence,method='Recorded clipped red, no red extrapolation',
        changed_footprint=int(mask.sum()),maximum_share=float(share.max()),reference_origin_xy=[int(x),int(y)])
    (output/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
    np.save(output/'share_patch.npy',share)
    print(json.dumps(audit,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--index',type=int,required=True)
    parser.add_argument('--sensor-xy',type=int,nargs=2,required=True)
    args = parser.parse_args()
    experiment(args.folder,args.output,args.index,args.sensor_xy)
