"""Optional display estimates at isolated, red-clipped prominence seams."""
import csv
from pathlib import Path

import numpy as np
import rawpy
import tifffile
from astropy.io import fits
from scipy.ndimage import find_objects, label, maximum_filter

from .aesthetic import apply_match, feather_reliability
from .io import write_image
from .lunar import fitted_disk
from .streaming import load_cached_run, sample_band

CONFIDENCE = .25


def centers(saturation, disk):
    """Bound the search to small connected detector footprints near the limb."""
    cx, cy, radius = disk
    half = int(radius)+48
    y0, x0 = max(0,int(cy)-half), max(0,int(cx)-half)
    patch = saturation[y0:int(cy)+half, x0:int(cx)+half]
    components, _ = label(patch, np.ones((3,3)))
    for y,x in find_objects(components):
        if max(y.stop-y.start,x.stop-x.start) > 19:
            continue
        u,v = x0+(x.start+x.stop)//2, y0+(y.start+y.stop)//2
        if -2 <= np.hypot(u-cx,v-cy)-radius <= 12:
            yield u,v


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


def has_seam(red, existing, use):
    """A contributor disappears beside a measured drop of at least one stop."""
    adjacent = maximum_filter(np.where(existing>0, red, 0.),size=3,mode='constant')
    return bool(np.any(use & (red>0) & (adjacent > 2*red)))


def _patch(frame, lunar, sensor, center, white, transform, meta, match, base, total, existing):
    cx,cy = center
    sy,sx = cy-96,cx-96
    if min(sy,sx)<0:
        return
    area = np.s_[sy:sy+192,sx:sx+192]
    raw = sensor.raw_image_visible[area]
    if raw.shape != (192,192):
        return
    red = np.array(list(sensor.color_desc.decode()))[sensor.raw_colors_visible[area]] == 'R'
    aux = {k:v[area] for k,v in frame.auxiliary.items()}
    lunar = lunar[area]
    valid = aux['coverage'] & ~lunar & ~aux['defective'] & ~aux['low_signal']
    clipped = raw >= white
    sites = clipped & red & valid
    local = np.zeros_like(sites)
    local[88:105,88:105] = True
    sites &= local
    if not sites.any() or np.any((clipped & ~sites)[84:109,84:109]):
        return
    affected = maximum_filter(sites,size=3)
    if np.any(affected & ~aux['saturation']):
        return
    allowed = valid & ~(aux['saturation'] & ~affected)
    pose = np.asarray(transform['matrix_yx'])
    y,x = np.rint((pose @ [cy,cx,1])[:2]).astype(int)-32
    oy,ox = meta['origin_reference_yx']
    if min(y-oy,x-ox)<0 or y-oy+64>len(base) or x-ox+64>base.shape[1]:
        return
    region = np.s_[y-oy:y-oy+64,x-ox:x-ox+64]
    matrix = pose.copy()
    matrix[:2,2] += pose[:2,:2] @ [sy,sx]-[y,x]
    def sample(data):
        return sample_band(data,matrix,0,64,64)
    use = (sample(affected)>1.e-9) & (sample(allowed)>=1-1.e-9) & (existing[region]==0)
    if not has_seam(base[region][...,0],existing[region],use):
        return
    eligible = aux['coverage'] & ~lunar & ~(aux['saturation'] & ~affected)
    weights = feather_reliability(aux['soft_weight'],eligible,meta['feather_native_px'],
                                  meta['weight_smoothing_sigma_native_px'])
    yy,xx = np.ogrid[y:y+64,x:x+64]
    candidate = apply_match(sample(frame.data[area])/frame.scale,match['parameters'],yy,xx,match['domain'])
    return region,candidate,CONFIDENCE*sample(weights),use


def recover_red(target, known, use, donors, *, censored=True, limits=(2., .18, .20)):
    """Select a registered donor by local consistency. Scores are heuristic."""
    max_gain, max_scatter, max_error = limits
    result = target.copy()
    source = np.full(use.shape, -1, int)
    score = np.zeros(use.shape)
    available = np.zeros_like(source)
    yy,xx = np.indices(use.shape)
    positive = (target>0).all(-1) & np.isfinite(target).all(-1)
    for index, rgb, visible in donors:
        valid = visible & positive & (rgb>0).all(-1) & np.isfinite(rgb).all(-1)
        available += valid & use
        shared = valid & known & ~use
        for y,x in zip(*np.where(valid & use)):
            # Exclude the interpolation footprint and use similarly bright structure.
            d2 = (yy-y)**2 + (xx-x)**2
            g = target[y,x,1]
            ring = shared & (d2>=16) & (d2<=144) & (target[...,1]>g/4) & (target[...,1]<4*g)
            if ring.sum()<12:
                continue
            ratios = np.log(target[ring]/rgb[ring])
            offset = np.median(ratios,axis=0)
            scatter = np.median(abs(ratios-offset),axis=0).max()
            predicted = rgb[y,x]*np.exp(offset)
            error = abs(np.log(predicted[1:]/target[y,x,1:])).max()
            if abs(offset).max()>np.log(max_gain) or scatter>max_scatter or error>max_error:
                continue
            if censored and predicted[0]<target[y,x,0]:
                continue
            quality = np.exp(-scatter-error)
            if quality>score[y,x]:
                result[y,x,0] = predicted[0]
                source[y,x],score[y,x] = index,quality
    return result,source,score,available


def _donors(folder, report, frames, matches, region, index, use):
    oy,ox = report['output']['origin_reference_yx']
    y,x = region[0].start+oy,region[1].start+ox
    yy,xx = np.ogrid[y:y+64,x:x+64]
    for j,i in enumerate(report['accepted_indices']):
        if i==index:
            continue
        frame = frames[i]
        disk = fitted_disk(frame.metadata)
        if disk is None:
            continue
        pose = np.array(report['transformations'][j]['matrix_yx'],dtype=float)
        cx,cy,radius = disk
        v,u = (pose @ [cy,cx,1])[:2]
        # Require full RGB support for the independent G/B visibility check.
        weights = fits.getdata(folder/f'frame_{j:03d}'/'weight.fits',memmap=True)
        visible = (weights[region]>0) & (np.hypot(xx-u,yy-v)>radius+1)
        if not (visible & use).any():
            continue
        record = matches['records'][j]
        if record['input_index']!=i or report['transformations'][j]['index']!=i:
            raise ValueError('Donor frame order mismatch')
        pose[:2,2] -= [y,x]
        data = sample_band(frame.data,pose,0,64,64)/frame.scale
        yield i,apply_match(data,record['parameters'],yy,xx,matches['domain_yx']),visible


def export_estimate(folder, report, output_format, *, destination=None):
    """Write separate aesthetic and mask files. The standard master stays immutable."""
    folder = Path(folder)
    destination = Path(destination or folder)
    meta = report['output']
    if meta['weight_mode'] != 'feathered_reliability':
        raise ValueError('Highlight recovery requires standard feathered weights')
    source = Path(report['source_product'])
    frames, inputs, _ = load_cached_run(source,report['recipe'])
    if [v['metadata']['source_sha256'] for v in inputs] != [v['metadata']['source_sha256'] for v in report['inputs']]:
        raise ValueError('Highlight recovery source mismatch')
    import json
    matches = json.loads((folder/'matching.json').read_text())
    base = tifffile.memmap(folder/'master.tiff',mode='r')
    total = fits.getdata(folder/'weight.fits',memmap=True)
    mask = np.zeros(total.shape,np.uint8)
    result = None
    patches = []
    rows = []
    # Prefer the shortest exposure. Never mix overlapping estimates.
    for j in sorted(range(len(report['accepted_indices'])),
                    key=lambda n: frames[report['accepted_indices'][n]].metadata['exposure_s']):
        index = report['accepted_indices'][j]
        frame = frames[index]
        item = inputs[index]
        disk = fitted_disk(frame.metadata)
        white = np.unique(item['metadata']['white_level'])
        if disk is None or item['metadata']['state'] != 'linear_cfa' or len(white)!=1:
            continue
        hits = list(centers(frame.auxiliary['saturation'],disk))
        if not hits:
            continue
        pose = report['transformations'][j]
        match = dict(matches['records'][j],domain=matches['domain_yx'])
        if pose['index'] != index or match['input_index'] != index:
            raise ValueError('Highlight recovery frame order mismatch')
        path = report.get('lunar_margin_masks',{}).get(str(index))
        lunar = np.load(path,mmap_mode='r') if path else frame.auxiliary['lunar']
        existing = fits.getdata(folder/f'frame_{j:03d}'/'weight.fits',memmap=True)
        with rawpy.imread(item['path']) as sensor:
            if sensor.raw_image_visible.shape != frame.data.shape[:2]:
                continue
            for center in hits:
                patch = _patch(frame,lunar,sensor,center,float(white[0]),pose,meta,match,base,total,existing)
                if patch is None:
                    continue
                region, candidate, weight, use = patch
                use &= mask[region]==0
                donors = _donors(folder,report,frames,matches,region,index,use)
                rgb,indices,scores,counts = recover_red(candidate,existing[region]>0,use,donors)
                values,share = mix(base[region],total[region],rgb,weight,use)
                changed = (share>0) & (mask[region]==0) & (values!=base[region]).any(axis=-1)
                if not changed.any():
                    continue
                if result is None:
                    result = base.copy()
                result[region][changed] = values[changed]
                mask[region][changed] = 255
                for y,x in zip(*np.where(changed)):
                    donor = indices[y,x]
                    rows.append((region[1].start+x,region[0].start+y,index,
                                 donor if donor>=0 else '',scores[y,x],counts[y,x],share[y,x]))
                patches.append(dict(index=index,sensor_center_xy=center,pixels=int(changed.sum()),
                                    maximum_share=float(share[changed].max())))
    audit = dict(pixels=int(np.count_nonzero(mask)),patches=patches,weight_factor=CONFIDENCE,
                 donor_pixels=sum(1 for row in rows if row[3]!=''),
                 qualification='Aesthetic estimate with local red transfer or clipped fallback. See highlights_sources.csv.')
    if result is not None:
        with (destination/'highlights_sources.csv').open('x',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['output_x','output_y','target_index','donor_index','confidence','visible_candidates','share'])
            writer.writerows(rows)
        for ext in (('fits','tiff') if output_format=='both' else (output_format,)):
            write_image(destination/f'highlights.{ext}',result,dict(meta,qualification=audit['qualification']))
            write_image(destination/f'highlights_mask.{ext}',mask,dict(unit='mask',meaning='255 = estimated, 0 = unchanged',
                        origin_reference_yx=meta['origin_reference_yx']))
    return audit
