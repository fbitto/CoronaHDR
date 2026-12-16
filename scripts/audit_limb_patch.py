"""Measure exposure handovers and achievable RGB ranges on a native reference patch."""
import argparse
import csv
import json
from pathlib import Path

from astropy.io import fits
import numpy as np
import rawpy
import tifffile

from coronahdr.aesthetic import apply_match
from coronahdr.streaming import load_cached_run, sample_band


def clipping(raw, white, source_y, source_x):
    """Trace bilinear Bayer interpolation followed by bilinear registration."""
    y, x = np.floor(source_y).astype(int), np.floor(source_x).astype(int)
    a, labels = raw.raw_image_visible, raw.raw_colors_visible
    if y.min() < 1 or x.min() < 1 or y.max()+2 >= a.shape[0] or x.max()+2 >= a.shape[1]:
        raise ValueError('Patch crosses the sensor boundary')
    colors = np.array(list(raw.color_desc.decode()))
    clipped = np.zeros((*x.shape, 3), bool)
    for dy in (0, 1):
        for dx in (0, 1):
            yy, xx = y+dy, x+dx
            used = (np.abs(source_y-yy) < 1) & (np.abs(source_x-xx) < 1)
            center = colors[labels[yy, xx]]
            for j in (-1, 0, 1):
                for i in (-1, 0, 1):
                    phase = labels[yy+j, xx+i]
                    saturated = used & (a[yy+j, xx+i] >= white)
                    for k, color in enumerate('RGB'):
                        participates = (center != color) if i or j else (center == color)
                        clipped[..., k] |= saturated & participates & (colors[phase] == color)
    return clipped


def audit(folder, box, output):
    x, y, width, height = box
    r = json.loads((folder/'report.json').read_text())
    matches = json.loads((folder/'matching.json').read_text())
    oy, ox = r['output']['origin_reference_yx']
    region = np.s_[y-oy:y-oy+height, x-ox:x-ox+width]
    master = tifffile.memmap(folder/'master.tiff', mode='r')[region]
    if min(width,height) < 1 or x < ox or y < oy or master.shape != (height,width,3):
        raise ValueError('Invalid reference patch')
    source = Path(r['source_product'])
    frames, inputs, _ = load_cached_run(source, json.loads((source/'report.json').read_text())['recipe'])
    if [v['metadata']['source_sha256'] for v in inputs] != [v['metadata']['source_sha256'] for v in r['inputs']]:
        raise ValueError('Preparation differs from stack')
    yy, xx = np.mgrid[y:y+height, x:x+width]
    values, weights, rows = [], [], []
    for j, t in enumerate(r['transformations']):
        i = t['index']
        frame, item = frames[i], inputs[i]
        match = matches['records'][j]
        assert match['input_index'] == r['accepted_indices'][j] == i
        def read(name):
            return fits.getdata(folder/f'frame_{j:03d}'/f'{name}.fits', memmap=True)[region].copy()
        weight = read('weight')
        usable = (read('coverage') > 0) & ~(read('lunar') | read('defective') | read('low_signal')).astype(bool)
        if not usable.any():
            continue
        pose = np.asarray(t['matrix_yx'], float)
        pose[:2, 2] -= [y,x]
        samples = sample_band(frame.data, pose, 0, height, width)/frame.scale
        matched = apply_match(samples, match['parameters'], yy, xx, matches['domain_yx'])
        metadata = item['metadata']
        white = np.unique(metadata['white_level'])
        if len(white) != 1 or metadata['state'] != 'linear_cfa':
            raise ValueError('This diagnostic requires a Bayer sensor with a common white level')
        coords = np.linalg.inv(pose) @ np.stack([yy-y,xx-x,np.ones_like(xx)]).reshape(3,-1)
        with rawpy.imread(item['path']) as raw:
            if raw.raw_image_visible.shape != frame.data.shape[:2]:
                raise ValueError('RAW and prepared sensor coordinates differ')
            clipped = clipping(raw,white[0],*coords[:2].reshape(2,height,width))
        if np.any((weight > 0) & clipped.any(axis=-1)):
            raise ValueError('Clipped sample received positive weight')
        values.append(matched)
        weights.append(weight)
        for v,u in zip(*np.nonzero(usable)):
            rows.append([xx[v,u],yy[v,u],i,Path(item['path']).name,metadata['exposure_s'],weight[v,u],
                         ''.join(np.array(list('RGB'))[clipped[v,u]]),
                         *['' if bad else value for bad,value in zip(clipped[v,u],matched[v,u])]])
    if not values:
        raise ValueError('No unmasked observations in patch')
    w, data = np.stack(weights).astype(float), np.stack(values)
    good = w.sum(axis=0)>0
    assert np.array_equal(good,np.isfinite(master).all(axis=-1))
    w = w[...,None]
    reconstructed = (data*w).sum(axis=0)[good]/w.sum(axis=0)[good]
    np.testing.assert_allclose(reconstructed,master[good],rtol=1.e-5,atol=.01)
    low = np.where(w>0,data,np.inf).min(axis=0)
    high = np.where(w>0,data,-np.inf).max(axis=0)
    equal = np.where(w>0,data,0).sum(axis=0)/np.maximum((w>0).sum(axis=0),1)
    output.mkdir(parents=True,exist_ok=False)
    with (output/'observations.csv').open('x') as stream:
        writer = csv.writer(stream)
        writer.writerow(['reference_x','reference_y','index','file','exposure_s','weight','clipped_channels','R','G','B'])
        writer.writerows(rows)
    with (output/'bounds.csv').open('x') as stream:
        writer = csv.writer(stream)
        writer.writerow(['reference_x','reference_y','contributors','channel','master','minimum','maximum','equal_weight'])
        for v,u in zip(*np.nonzero(good)):
            for k,channel in enumerate('RGB'):
                writer.writerow([xx[v,u],yy[v,u],int((w[:,v,u,0]>0).sum()),channel,master[v,u,k],
                                 low[v,u,k],high[v,u,k],equal[v,u,k]])
    print(f'Checked {good.sum()} supported pixels against exported master')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reference-xywh', type=int, nargs=4, required=True)
    args = parser.parse_args()
    audit(args.folder,args.reference_xywh,args.output)
