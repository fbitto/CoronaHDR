"""Reusable empirical HDR from a prepared run and reviewed rigid geometry."""
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np

from .profiling import operation
from coronahdr.aesthetic import apply_match, feather_reliability, fit_green_gain
from coronahdr.empirical import fit_empirical_match
from coronahdr.io import write_image
from coronahdr.rigid import apply_points, lower_matrix
from coronahdr.recovery import analysis_image
from coronahdr.streaming import accumulate_tiled, cleanup_scratch, coverage_summary, load_cached_run, mapped, release_pages, sample_band
from coronahdr.performance import integration_rows, stage, peak_memory, workers_for, ordered_map


def mean4(a):
    h, w = a.shape[:2]
    h, w = h//4*4, w//4*4
    return a[:h, :w].reshape(h//4, 4, w//4, 4, *a.shape[2:]).mean(axis=(1, 3))


def select_frames(count, reference, matrices, indices=None):
    selected = sorted(int(i) for i in matrices) if indices is None else list(indices)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Select at least one frame; duplicate indices are not allowed')
    if reference not in selected:
        raise ValueError(f'Selection must include the prepared reference frame {reference}')
    for i in selected:
        if type(i) is not int or not 0 <= i < count or str(i) not in matrices:
            raise ValueError(f'Frame {i} has no reliable reviewed geometry or is outside the input list')
        matrix = np.asarray(matrices[str(i)], dtype=float)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or
                not np.allclose(matrix[2], [0, 0, 1]) or
                not np.allclose(matrix[:2, :2].T@matrix[:2, :2], np.eye(2), atol=1e-5) or
                not np.isclose(np.linalg.det(matrix[:2, :2]), 1, atol=1e-5)):
            raise ValueError(f'Frame {i}: expected a finite rigid source-to-reference matrix')
    return selected


def matching_image(frame, index):
    if frame.metadata.get('state') != 'linear_rgb' or frame.data.ndim != 3 or frame.data.shape[-1] != 3:
        raise ValueError(f'Frame {index}: aesthetic matching currently requires prepared linear RGB')
    if frame.metadata.get('lunar_disk') is None:
        raise ValueError(f'Frame {index}: declare lunar_disk geometry before coronal matching')
    image = analysis_image(frame, 8)
    release_pages(frame)
    return image


def recovery_errors(reference, corrected, mask, *, center_yx=None):
    """Test held-out samples in four regions around the reference lunar disk."""
    y, x = np.indices(mask.shape)
    cy, cx = center_yx if center_yx is not None else (np.array(mask.shape)-1)/2
    held = mask & ((x//16 + y//16) % 2 == 1)
    if held.sum() < 256:
        raise ValueError('Insufficient held-out support')
    def error(region):
        if region.sum() < 16:
            raise ValueError('Insufficient regional support')
        scale = np.median(np.abs(reference[region]), axis=0)
        residual = np.median(np.abs(corrected[region] - reference[region]), axis=0)
        if not (np.all(scale > 0) and np.isfinite(residual).all() and np.isfinite(scale).all()):
            raise ValueError('Invalid held-out samples')
        return float(np.max(residual / scale))
    regions = [error(held & a & b) for a in (x < cx, x >= cx)
               for b in (y < cy, y >= cy)]
    return dict(matched_error=error(held), matched_regional_error=max(regions), samples=int(held.sum()))


@operation('Match radiometry')
def match_frame(frames, i, pose, ref, reference, reference_mask, *, validate=False, allow_unqualified_gain=False):
    image, mask = matching_image(frames[i], i)
    h, w = frames[i].data.shape[:2]
    low = lower_matrix(pose, 8, [0, 0, w, h])
    y, x = np.indices(reference_mask.shape)
    aligned = sample_band(image, low, 0, len(y), y.shape[1])
    good = (sample_band(mask, low, 0, len(y), y.shape[1]) > 1-1e-9) & reference_mask
    for index, transform in ((ref, np.eye(3)), (i, pose)):
        cx, cy, radius = frames[index].metadata['lunar_disk']
        cy, cx = apply_points(transform, [[cy, cx]])[0]
        r = np.hypot(y*8+3.5-cy, x*8+3.5-cx)/radius
        good &= (r > 1.5) & (r < 4)
    reference, aligned, good = mean4(reference), mean4(aligned), mean4(good.astype(float)) == 1
    gain, fit = fit_green_gain(reference, aligned, good)
    if not .7 <= gain <= 1.4 and not allow_unqualified_gain:
        raise ValueError(f'Excessive empirical gain in input {i}: {gain}')
    corrected, plane = fit_empirical_match(reference, aligned*gain, good, 'plane')
    params = np.column_stack([np.full(3, gain), np.asarray(plane['parameters'])])
    diagnostic = dict(green_gain_fit=fit, shared_gain_source='green channel', plane_fit=plane)
    if allow_unqualified_gain and not .7 <= gain <= 1.4:
        diagnostic['gain_warning'] = f'User accepted empirical gain {gain:.6g} outside preferred range 0.7–1.4'
    if validate:
        # A bin32 sample at (y, x) represents native center (32*y+15.5, 32*x+15.5).
        ref_x, ref_y, _ = frames[ref].metadata['lunar_disk']
        center = (np.array([ref_y, ref_x])-15.5)/32
        diagnostic.update(recovery_errors(reference, corrected, good, center_yx=center))
    return params, diagnostic


def passes_recovery(fit):
    return fit['matched_error'] <= .15 and fit['matched_regional_error'] <= .20


def completed_cycle_checks(registration, index, metric):
    """Close triangles with later pair measurements, never composed child poses."""
    path = metric.get('path', [])
    factor = registration.get('auxiliary_bin')
    if len(path) < 2 or path[0] != index or not factor or factor <= 0:
        return []
    parent = path[1]
    allowed = set(registration['geometrically_registered_indices']) - set(path)
    edges = {}
    for edge in registration.get('edges', []):
        if not edge.get('accepted') or edge['parent'] not in (index, parent):
            continue
        shift = np.asarray(edge.get('shift_dy_dx'), dtype=float)
        if shift.shape == (2,) and np.isfinite(shift).all():
            edges[edge['parent'], edge['child']] = shift
    direct = edges.get((parent, index))
    if direct is None:
        return []
    checks = []
    for via in sorted(allowed):
        if (parent, via) in edges and (index, via) in edges:
            residual = edges[parent, via] - edges[index, via] - direct
            checks.append(dict(via=via, disagreement_px=float(np.linalg.norm(residual)*factor)))
    return checks


def assess_candidates(source, report, indices):
    candidates = report['registration'].get('photometric_candidates', {})
    pending = [i for i in indices if str(i) in candidates]
    if not pending:
        return {}
    if not set(pending).issubset(report['registration']['geometrically_registered_indices']):
        raise ValueError('Recovery requires measured registration')
    frames, _, _ = load_cached_run(source, report['recipe'])
    ref = report['reference']
    reference, mask = matching_image(frames[ref], ref)
    def assess(pair):
        number, i = pair
        print(f'Checking recovery {number}/{len(pending)} (frame {i})', flush=True)
        metric = candidates[str(i)]
        record = dict(qualified=False)
        disagreement = metric.get('cycle_disagreement_px')
        if disagreement is None:
            checks = completed_cycle_checks(report['registration'], i, metric)
            if checks:
                disagreement = max(check['disagreement_px'] for check in checks)
                record.update(completed_cycles=checks, cycle_disagreement_px=disagreement)
        if disagreement is None:
            record['reason'] = 'No second registration path'
            return record
        if not 0 <= disagreement <= report['recipe']['processing'].get('cycle_tolerance_px', .5):
            record['reason'] = 'Registration paths disagree beyond tolerance'
            return record
        pose = np.eye(3)
        pose[:2, 2] = metric['shift_dy_dx']
        try:
            params, fit = match_frame(frames, i, pose, ref, reference, mask, validate=True)
        except (ValueError, np.linalg.LinAlgError) as error:
            record['reason'] = str(error)
            return record
        record.update(fit, parameters=params.tolist())
        if passes_recovery(fit):
            record.update(qualified=True, matrix_yx=pose.tolist(), reason='Passed held-out aesthetic checks')
        else:
            record['reason'] = 'Excessive held-out disagreement'
        return record

    workers = workers_for('recovery', len(pending), 512 << 20)
    results = dict(zip(map(str, pending), ordered_map(assess, enumerate(pending, 1), workers)))
    return results


def build_aesthetic_hdr(source, review_path, output, *, indices=None, feather=192, weight_sigma=8, lunar_margin=None, work_directory=None, shared_crop=None, share_entry=False, adaptive_limb=False):
    from .lunar import apply_margin, validate_margin
    validate_margin(lunar_margin)
    if sys.version_info[:3] != (3, 14, 8):
        raise ValueError('CoronaHDR requires Python 3.14.8')
    source, review_path, output = Path(source).resolve(), Path(review_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    old = json.loads((source/'report.json').read_text())
    if lunar_margin is None:
        lunar_margin = old.get('output', {}).get('lunar_margin_px')
        validate_margin(lunar_margin)
    if not np.isfinite([feather, weight_sigma]).all() or feather <= 0 or weight_sigma < 0:
        raise ValueError('Feather must be positive and weight sigma nonnegative; both must be finite')
    review = json.loads(review_path.read_text())
    if review['input_source_sha256'] != [a['metadata']['source_sha256'] for a in old['inputs']]:
        raise ValueError('Geometry source hashes do not match')
    reference_index = old.get('reference', old['recipe'].get('reference'))
    if adaptive_limb and share_entry:
        raise ValueError('Choose only one experimental weighting method')
    use_entry = share_entry or adaptive_limb
    limb_disk = None
    if adaptive_limb:
        limb_disk = old['inputs'][reference_index]['metadata'].get('lunar_disk')
        if np.shape(limb_disk) != (3,) or not np.isfinite(limb_disk).all() or limb_disk[2] <= 0:
            raise ValueError('Adaptive weighting requires a fitted reference lunar disk')
    selected = select_frames(len(old['inputs']), reference_index, review['matrices_yx'], indices)
    preparation = Path(old.get('preparation_directory', source/'work'))
    if any(not (preparation/f'prepared_{i:03d}'/'data.npy').exists() for i in selected):
        raise ValueError('Aesthetic export requires an existing disk-backed prepared cache')
    frames, _, _ = load_cached_run(source, old['recipe'])
    poses = {i: np.linalg.inv(review['matrices_yx'][str(reference_index)])@np.asarray(review['matrices_yx'][str(i)]) for i in selected}
    manual = review.get('manual_frame_overrides', {})
    def user_match(i, frame_set, pose, reference, mask, recovered):
        if str(i) not in manual:
            p, diagnostic = match_frame(frame_set, i, pose, reference_index, reference, mask, validate=recovered)
            if recovered and not passes_recovery(diagnostic):
                raise ValueError(f'Frame {i} no longer passes post-matching checks')
            return p, diagnostic
        try:
            p, diagnostic = match_frame(frame_set, i, pose, reference_index, reference, mask,
                                        allow_unqualified_gain=True)
        except (ValueError, np.linalg.LinAlgError) as error:
            p = np.array([[1., 0, 0, 0]]*3)
            diagnostic = dict(user_override=True, matching_fallback=str(error),
                              interpretation='Unadjusted exposure-normalized camera response used')
            print(f'WARNING: Frame {i} empirical matching failed: {error}; using original relative response by user override.', flush=True)
        diagnostic['user_override'] = True
        if diagnostic.get('gain_warning'):
            print(f'WARNING: Frame {i}: {diagnostic["gain_warning"]}', flush=True)
        return p, diagnostic

    with stage('aesthetic matching'):
        reference, reference_mask = matching_image(frames[reference_index], reference_index)
        domain = [reference.shape[0]//4*32, reference.shape[1]//4*32]
        params, diagnostics = [], []
        def match(i):
            if i == reference_index:
                p = np.array([[1., 0, 0, 0]]*3)
                diagnostic = dict(reference=True)
            else:
                recovered = review.get('recovery', {}).get(str(i), {}).get('qualified', False)
                p, diagnostic = user_match(i, frames, poses[i], reference, reference_mask, recovered)
            return p, diagnostic

        # Older preparations may need a full sequential image read per match.
        # Limit concurrent readers of the external work volume.
        workers = workers_for('matching', len(selected), 512 << 20, cap=4)
        for n, (i, (p, diagnostic)) in enumerate(zip(selected, ordered_map(match, selected, workers)), 1):
            params.append(p)
            diagnostics.append(dict(input_index=i, parameters=p.tolist(), fit=diagnostic))
            print(f'Empirical match {n}/{len(selected)} (frame {i}) gain {p[0, 0]:.6f}', flush=True)
        del reference, reference_mask
    output.mkdir(parents=True)
    work = Path(work_directory).resolve() if work_directory is not None else output/'work'
    work.mkdir(parents=True)
    frames, lunar_masks = apply_margin(frames, lunar_margin, work)
    (output/'matching.json').write_text(json.dumps(dict(domain_yx=domain, records=diagnostics), indent=2)+'\n')
    chosen = []
    with stage('aesthetic feathering'):
        from . import feather_cache

        def process(i):
            frame = frames[i]
            aux = frame.auxiliary
            eligible = aux['coverage'] & ~aux['lunar'] & ~aux['saturation']
            path = work/f'feather_{i:03d}.npy'
            if not use_entry:
                cache = feather_cache.cache_path(preparation, frame, eligible, feather, weight_sigma, lunar_margin)
                weights = feather_cache.lookup(cache, eligible.shape)
                if weights is not None:
                    release_pages(frame)
                    return replace(frame, auxiliary=dict(frame.auxiliary, soft_weight=weights)), 'hit'
            weights = mapped(path, eligible.shape, np.float32)
            entry = mapped(work/f'entry_{i:03d}.npy', eligible.shape, np.float32) if use_entry else None
            try:
                feather_reliability(aux['soft_weight'], eligible, feather, weight_sigma, entry=entry, out=weights)
                weights.flush()
            finally:
                weights._mmap.close()
                if entry is not None:
                    entry._mmap.close()
            release_pages(frame)
            status = 'experimental'
            updated = dict(frame.auxiliary, soft_weight=np.load(path, mmap_mode='r'))
            if use_entry:
                updated['entry'] = np.load(work/f'entry_{i:03d}.npy', mmap_mode='r')
            else:
                status = 'saved' if feather_cache.publish(path, cache) else 'uncached'
            return replace(frame, auxiliary=updated), status

        pixels = max(int(np.prod(frames[i].data.shape[:2])) for i in selected)
        workers = 1 if use_entry else workers_for('feather', len(selected), pixels*64 + (64 << 20))
        for number, (item, status) in enumerate(ordered_map(process, selected, workers), 1):
            chosen.append(item)
            print(f'Feathering frame {number}/{len(selected)} (cache {status})', flush=True)
    limb_audit = None
    if review.get('rotation_refinement') and not use_entry:
        from .limb_coverage import protect_limb
        by_index = dict(zip(selected, chosen))
        with stage('rotation limb coverage'):
            limb_audit = protect_limb(by_index, poses, review['rotation_refinement'], reference_index)
        if limb_audit['rollbacks']:
            reference, reference_mask = matching_image(by_index[reference_index], reference_index)
            for change in limb_audit['rollbacks']:
                i = change['index']
                n = selected.index(i)
                recovered = review.get('recovery', {}).get(str(i), {}).get('qualified', False)
                params[n], diagnostic = user_match(i, by_index, poses[i], reference, reference_mask, recovered)
                diagnostics[n] = dict(input_index=i, parameters=params[n].tolist(), fit=diagnostic)
                print(f'Frame {i}: restored previous geometry for limb coverage', flush=True)
            del reference, reference_mask
            (output/'matching.json').write_text(json.dumps(dict(domain_yx=domain, records=diagnostics), indent=2)+'\n')
    if review.get('alignment') == 'ael_visual':
        from .streaming import output_canvas
        origin, shape = output_canvas(chosen, [poses[i] for i in selected], 'union')
        origin = np.array(origin)
        canvas = 'union'
    else:
        origin = np.array(old['output']['origin_reference_yx'])
        shape = tuple(old['output']['shape_yx'])
        canvas = 'fixed_source_run'
    if canvas == 'fixed_source_run' and all(np.allclose(poses[i][:2, :2], np.eye(2), atol=1e-10) for i in selected):
        from .streaming import output_canvas
        from .decisions import ask
        try:
            crop_origin, crop_shape = output_canvas(chosen, [poses[i][:2, 2] for i in selected], 'intersection')
        except ValueError:
            pass
        else:
            if tuple(crop_shape) == tuple(shape) and np.array_equal(origin, crop_origin):
                choice = 'Keep saved canvas'
            elif shared_crop is not None:
                choice = 'Crop to shared field' if shared_crop else 'Keep saved canvas'
            else:
                choice = ask(f'Aesthetic HDR: the saved geometry supports a shared detector field of {crop_shape[1]} × {crop_shape[0]} pixels. '
                    'Crop the final HDR? Lunar and saturation gaps can remain.',
                    ['Crop to shared field', 'Keep saved canvas'], 'Keep saved canvas')
            if choice == 'Crop to shared field':
                origin, shape, canvas = np.array(crop_origin), crop_shape, 'intersection'
    def correct(index, values, start, end):
        yy = np.arange(start, end)[:, None]+origin[0]
        xx = np.arange(shape[1])[None, :]+origin[1]
        return apply_match(values, params[index], yy, xx, domain)
    rows = integration_rows(shape[1], 384)
    if use_entry:
        # Budget roughly 128 MiB at 128 bytes per sample for sorting shares.
        rows = min(rows, max(1, (128 << 20) // (128 * len(chosen) * shape[1])))
    with stage('aesthetic integration and mask export'):
        master = accumulate_tiled(chosen, [poses[i] for i in selected], origin, shape, output, work, rows,
                                  radiance_correction=correct, share_entry=use_entry, limb_disk=limb_disk)
    metadata = dict(old.get('output', {}), method='aesthetic_weighted_empirical',
                    canvas=canvas, origin_reference_yx=origin.tolist(), shape_yx=list(shape),
                    qualification='Visual-quality priority; empirical response and background matching, not calibrated radiance',
                    matching='shared green-derived gain plus RGB additive planes at bin32',
                    feather_native_px=feather, weight_smoothing_sigma_native_px=weight_sigma,
                    reference=reference_index, normalization='none', stretch='none',
                    weight_mode='experimental_adaptive_limb' if adaptive_limb else 'experimental_normalized_shares' if share_entry else 'feathered_reliability')
    with stage('aesthetic master export'):
        for extension in ('fits', 'tiff'):
            write_image(output/f'master.{extension}', master, metadata)
    transforms = [dict(index=i, matrix_yx=poses[i].tolist()) for i in selected]
    warnings = [*[message for message in old.get('warnings', [])
                  if not message.startswith(('Relative radiance only;', 'No thermal dark correction unless'))], 'Aesthetic priority explicitly authorized; strict radiometric matching gates do not qualify this mode.',
                'Empirical planes may change broad coronal brightness and colour; original exposures retained.',
                'Only measured coverage contributes; no filled lunar or saturated gaps; no absolute radiance claim.',
                ('Canvas cropped to the shared detector footprint; masked gaps can remain.' if canvas == 'intersection' else
                 'Canvas includes the selected transformed detector footprints; masked gaps can remain.' if canvas == 'union' else
                 'Fixed canvas matches the source run, not the full selected-frame footprint union.'),
                'Noise improvement and fine-detail retention require measured comparison; no pixel denoising applied.']
    rejected = [dict(index=i, reason=review.get('recovery', {}).get(str(i), {}).get('reason', 'No reliable reviewed coronal geometry'))
                for i in range(len(old['inputs'])) if str(i) not in review['matrices_yx']]
    result = dict(old, reference=reference_index, output=metadata, accepted_indices=selected, requested_indices=selected, rejected_frames=rejected, transformations=transforms,
                  registration=dict(reference=reference_index, accepted_indices=selected,
                                    transformations={str(t['index']): t for t in transforms}, geometry_source=str(review_path)),
                  excluded_indices=[i for i in range(len(old['inputs'])) if i not in selected],
                  source_product=str(source), aesthetic_matching=diagnostics, coverage_summary=coverage_summary(output),
                  recipe=dict(old['recipe'], method='aesthetic_weighted_empirical',
                              aesthetic=dict(source_run=str(source), geometry_review=str(review_path),
                                             feather_native_px=feather, weight_smoothing_sigma_native_px=weight_sigma,
                                             work_directory=str(work), share_entry=share_entry, adaptive_limb=adaptive_limb),
                              processing=dict(old['recipe'].get('processing', {}), include_indices=selected)),
                  memory=dict(old.get('memory', {}), tile_rows=rows, work_directory=str(work), process_peak_rss_native_units=peak_memory()), warnings=warnings,
                  geometry_audit=str(review_path), geometry_audit_sha256=hashlib.sha256(review_path.read_bytes()).hexdigest(),
                  source_report_sha256=hashlib.sha256((source/'report.json').read_bytes()).hexdigest(),
                  auxiliary_provenance='Rebuilt from source-hash-verified prepared RGB; factor8 means, factor32 matching',
                  python='3.14.8', executable=sys.executable,
                  versions={name: version(name) for name in ('coronahdr', 'numpy', 'scipy', 'scikit-image', 'astropy', 'tifffile', 'rawpy')})
    if manual:
        result['manual_frame_overrides'] = {key: value for key, value in manual.items() if int(key) in selected}
        if result['manual_frame_overrides']:
            result['warnings'].append('User included rejected frames using measured experimental geometry or radiometric overrides; inspect the result for artefacts.')
            for diagnostic in diagnostics:
                fit = diagnostic['fit']
                if 'matching_fallback' in fit:
                    result['warnings'].append(f'Frame {diagnostic["input_index"]} used original relative response after empirical matching failed: {fit["matching_fallback"]}')
                elif 'gain_warning' in fit:
                    result['warnings'].append(f'Frame {diagnostic["input_index"]}: {fit["gain_warning"]}')
    if limb_audit is not None:
        result['limb_coverage'] = limb_audit
        if limb_audit['remaining_new_enclosed_pixels']:
            warnings.append('New enclosed limb gaps remain after checking available previous poses.')
    if 'rotation_refinement' in review:
        result['rotation_settings'] = review.get('rotation_settings', {})
        result['rotation_refinement'] = {str(i): review['rotation_refinement'][str(i)] for i in selected}
        result['recovered_indices'] = [i for i in selected if review.get('recovery', {}).get(str(i), {}).get('qualified')]
    if lunar_margin is not None:
        result['output']['lunar_margin_px'] = lunar_margin
        result['recipe']['aesthetic']['lunar_margin_px'] = lunar_margin
        result['lunar_margin_masks'] = lunar_masks
    (output/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (output/'recipe.json').write_text(json.dumps(result['recipe'], indent=2, allow_nan=False)+'\n')
    (output/'registration.json').write_text(json.dumps(result['registration'], indent=2)+'\n')
    master.flush()
    master._mmap.close()
    for item in chosen:
        item.auxiliary['soft_weight']._mmap.close()
        if use_entry:
            item.auxiliary['entry']._mmap.close()
    cleanup_scratch(work)
    for i in selected:
        (work/f'feather_{i:03d}.npy').unlink(missing_ok=True)
        if use_entry:
            (work/f'entry_{i:03d}.npy').unlink()
    return result
