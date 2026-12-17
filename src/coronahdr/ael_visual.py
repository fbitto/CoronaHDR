"""Create an AEL-style visual registration review from prepared camera frames."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from .ael_ecc import register
from .iterative_registration import RotationSettings
from .decisions import review_frames
from .registration import valid_mask
from .rigid import apply_points, control_points, lower_matrix, matrix_distance, measure_rigid
from .performance import available_memory, workers_for, ordered_map
from .streaming import load_cached_run, registration_auxiliary, release_pages


def check_rigid_agreement(reference, moving, matrix, factor, roi):
    """Check an ECC pose against an independently fitted, spatially split rigid pose."""
    reduced = lower_matrix(matrix, factor, roi)
    center = (np.array(reference.data.shape[:2])-1)/2
    initial = (apply_points(reduced, [center])[0]-center)*factor
    limit = min(4., float(factor))
    measured, quality = measure_rigid(reference, moving, initial, factor, roi, limit, max_angle=2.)
    error = factor*matrix_distance(reduced, lower_matrix(measured, factor, roi), control_points(reference.data.shape[:2]))
    return dict(disagreement_native_px=error, fit=quality, limit_native_px=limit, passed=error <= limit)


def bridge_parent(inputs, index, reference, poses):
    """Choose the closest exposure, breaking ties by proximity in capture order."""
    def exposure(i):
        return inputs[i]['metadata'].get('exposure_s')
    seconds = exposure(index)
    if not seconds or seconds <= 0:
        return None
    def distance(i):
        return abs(np.log2(exposure(i)/seconds)), abs(i-index)
    options = [int(i) for i in poses if int(i) != reference and (exposure(int(i)) or 0) > 0]
    if options:
        return min(options, key=distance)


def write_review(source, output, *, indices=None, settings=RotationSettings(), translations=None):
    if settings.passes == 3 and translations is None:
        raise ValueError('Three passes require a conservative translation review')
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    report = json.loads((source/'report.json').read_text())
    frames, _, _ = load_cached_run(source, report['recipe'])
    roi = report['recipe']['processing']['registration_roi_xywh']
    ref = report['reference']
    requested = list(range(len(frames))) if indices is None else list(indices)
    if ref not in requested or len(set(requested)) != len(requested) or any(type(i) is not int or not 0 <= i < len(frames) for i in requested):
        raise ValueError('Visual registration selection must contain unique valid indices and the reference')
    if any(frame.data.ndim != 3 or frame.data.shape[-1] != 3 for frame in frames):
        raise ValueError('AEL-style folder alignment requires prepared RGB camera frames')
    if translations is not None:
        if (translations['reference'] != ref or translations['input_source_sha256'] !=
                [item['metadata']['source_sha256'] for item in report['inputs']]):
            raise ValueError('Translation review does not match the prepared frames')
        for index in requested:
            seed = np.asarray(translations['matrices_yx'][str(index)])
            if (seed.shape != (3,3) or not np.isfinite(seed).all() or
                    not np.array_equal(seed[:, :2], np.eye(3)[:, :2]) or seed[2,2] != 1
                    or (index == ref and not np.array_equal(seed, np.eye(3)))):
                raise ValueError('Rotation refinement requires conservative translations')

    def auxiliary(index, factor=2):
        frame = frames[index]
        green = replace(frame, data=frame.data[..., 1], metadata=dict(frame.metadata, state='linear_mono'))
        result = registration_auxiliary(green, factor, roi)
        release_pages(frame)
        return result
    def moon(index):
        disk = report['inputs'][index]['metadata']['lunar_disk']
        if disk is None:
            raise ValueError('AEL-style alignment requires a measured lunar exclusion for each frame')
        return dict(xy=[(disk[0]-roi[0]-.5)/2, (disk[1]-roi[1]-.5)/2], r=disk[2]/2)
    reference = auxiliary(ref)
    ref_valid = valid_mask(reference)
    check_factor = report['recipe']['processing']['registration_bin']
    check_reference = auxiliary(ref, check_factor)
    swap = np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,1.]])
    poses, metrics, edges, rejected, candidates = {}, {}, [], [], {}
    workers = workers_for('visual registration', len(requested),
                          reference.data.size*128 + (256 << 20), cap=3)
    print(f'Visual registration workers: {workers}', flush=True)
    def pose(xy):
        affine = np.vstack([xy,[0.,0.,1.]])
        origin = np.array([roi[0],roi[1]])
        affine[:2,2] += origin-affine[:2,:2]@origin
        matrix = np.linalg.inv(swap@affine@swap)
        # OpenCV returns float32 rotations; project roundoff onto a proper rigid matrix.
        u, _, vt = np.linalg.svd(matrix[:2,:2])
        matrix[:2,:2] = u@vt
        if np.linalg.det(matrix[:2,:2]) <= 0:
            raise ValueError('Invalid AEL-style rigid rotation')
        return matrix

    def fit(index, parent=ref, target=reference, target_valid=ref_valid, audit=check_reference):
        try:
            moving = reference if index == ref else auxiliary(index)
            moving_valid = ref_valid if index == ref else valid_mask(moving)
            xy, quality = register(target.data, moving.data, moon(parent), moon(index),
                is_reference=index == ref, reference_valid=target_valid, moving_valid=moving_valid, settings=settings)
            matrix = pose(xy)
        except ValueError as error:
            if index == ref:
                raise ValueError(f'AEL-style reference registration failed: {error}') from error
            return dict(error=str(error))
        if index != ref:
            verifier = auxiliary(index, check_factor)

            def verify(transform):
                try:
                    return check_rigid_agreement(audit, verifier, transform, check_factor, roi)
                except ValueError as error:
                    return dict(passed=False, reason=str(error))

            check = verify(matrix)
            passes = quality.get('passes', [])
            if len(passes) == 2 and passes[1]['selected'] and not check['passed']:
                first, second = passes
                second['independent_check'] = check
                if first['heldout_correlation'] >= .65 and abs(first['angle_deg']) <= settings.max_angle:
                    fallback = pose(first['native_roi_matrix_xy'])
                    first['independent_check'] = verify(fallback)
                    if first['independent_check']['passed']:
                        matrix, check = fallback, first['independent_check']
                        first['selected'] = True
                        second.update(selected=False, reason='Refinement failed independent verification')
                        quality.update(ecc=None, status='registered', angle_deg=first['angle_deg'],
                                       heldout_correlation=first['heldout_correlation'])
            quality['independent_check'] = check
        else:
            check = dict(passed=True)
        return dict(matrix=matrix, quality=quality, check=check)
    if translations is not None:
        from .aesthetic_pipeline import match_frame, matching_image, passes_recovery
        recovery = translations.get('recovery', {})
        if any(recovery.get(str(i), {}).get('qualified') for i in requested):
            rgb, rgb_mask = matching_image(frames[ref], ref)

        features = {}
        cache_indices = set()
        if settings.passes == 3:
            from .stack_refinement import aligned_feature, propose, template
            disk = moon(ref)
            origin = np.asarray(disk['xy'][::-1], dtype=int)-400
            # Each aligned 800² feature is float32 with a one-byte support mask.
            budget = min(128 << 20, (available_memory() or 0)//32)
            cache_indices = set(requested[:budget//(800*800*5)])

        def refine(index):
            seed = translations['matrices_yx'][str(index)]
            decision = dict(translation_yx=seed, status='translation_fallback')
            if index == ref:
                return seed, dict(decision, status='reference'), None
            moving = None
            try:
                moving = auxiliary(index)
                _, quality = register(reference.data, moving.data, moon(ref), None,
                    reference_valid=ref_valid, moving_valid=valid_mask(moving),
                    initial_shift_yx=np.asarray(seed)[:2,2], settings=settings)
                decision['passes'] = quality['passes']
                chosen = next(row for row in quality['passes'] if row['selected'])
                gain = quality['heldout_correlation'] - chosen['translation_correlation']
                decision.update(candidate_angle_deg=quality['angle_deg'], correlation_gain=gain)
                if quality['status'] != 'registered' or abs(quality['angle_deg']) < .001:
                    raise ValueError('No reliable nonzero rotation within limits')
                if not np.isfinite(gain) or gain < .0001:
                    raise ValueError('No clear improvement over the original translation')
                matrix = pose(chosen['native_roi_matrix_xy'])
                check = check_rigid_agreement(check_reference, auxiliary(index, check_factor),
                                               matrix, check_factor, roi)
                decision['independent_check'] = check
                if not check['passed']:
                    raise ValueError('Independent rigid verification failed')
                if recovery.get(str(index), {}).get('qualified'):
                    _, diagnostic = match_frame(frames, index, matrix, ref, rgb, rgb_mask, validate=True)
                    if not passes_recovery(diagnostic):
                        raise ValueError('Rotation failed aesthetic recovery checks')
                solution = matrix.tolist()
                decision['status'] = 'rotated'
            except (ValueError, cv2.error, np.linalg.LinAlgError, FloatingPointError) as error:
                solution = seed
                decision['reason'] = str(error)
            cached = None
            if moving is not None and index in cache_indices:
                try:
                    cached = aligned_feature(moving, solution, roi, origin)
                except (ValueError, cv2.error, np.linalg.LinAlgError, FloatingPointError):
                    # Preserve the normal third-pass error handling on a cache miss.
                    pass
            return solution, decision, cached

        decisions = {}
        for index, (matrix, decision, cached) in zip(requested, ordered_map(refine, requested, workers)):
            if cached is not None:
                features[index] = cached
            key = str(index)
            poses[key] = matrix
            decisions[key] = decision
            metrics[key] = dict(translations.get('metrics', {}).get(key, {}), matrix_yx=matrix)
            print(f'Frame {index}: {decision["status"]} {decision.get("reason", "")}', flush=True)
        if settings.passes == 3:
            def feature_for(index):
                if index in features:
                    return features[index]
                return aligned_feature(auxiliary(index), poses[str(index)], roi, origin)

            # Freeze contributors before changing any pose. Bound memory on long sequences.
            trusted = [i for i in requested if decisions[str(i)]['status'] == 'rotated']
            anchors = {}
            if trusted:
                anchors[ref] = aligned_feature(reference, poses[str(ref)], roi, origin)
            for i in sorted(trusted, key=lambda i: decisions[str(i)]['correlation_gain'], reverse=True)[:11]:
                anchors[i] = feature_for(i)
            print(f'Stack refinement with {len(anchors)} verified contributors', flush=True)
            shared_target = template(anchors, None) if len(anchors) >= 3 else None
            # Every proposal reads frozen anchors and owns one frame. Commit
            # decisions in input order after the independent checks complete.
            def stack_candidate(index):
                key = str(index)
                decision = dict(decisions[key])
                record = decision['stack_pass'] = dict(selected=False, previous_status=decision['status'],
                    previous_matrix_yx=poses[key], contributors=[i for i in anchors if i != index])
                try:
                    if shared_target is None:
                        raise ValueError('Insufficient independent stack contributors')
                    target = template(anchors, index) if index in anchors else shared_target
                    current = anchors.get(index)
                    if current is None:
                        current = feature_for(index)
                    candidate = propose(current, target, anchors[ref], disk, origin, np.asarray(poses[key]),
                                        roi, settings.max_angle, record)
                    check = check_rigid_agreement(check_reference, auxiliary(index, check_factor),
                                                  candidate, check_factor, roi)
                    record['independent_check'] = check
                    if not check['passed']:
                        raise ValueError('Independent rigid verification failed')
                    if recovery.get(key, {}).get('qualified'):
                        _, diagnostic = match_frame(frames, index, candidate, ref, rgb, rgb_mask, validate=True)
                        if not passes_recovery(diagnostic):
                            raise ValueError('Stack refinement failed aesthetic recovery checks')
                    record['selected_matrix_yx'] = candidate.tolist()
                    record['selected'] = True
                    decision['status'] = 'rotated'
                    if 'reason' in decision:
                        record['previous_reason'] = decision.pop('reason')
                except (ValueError, cv2.error, np.linalg.LinAlgError, FloatingPointError) as error:
                    record['reason'] = str(error)
                return decision

            others = [i for i in requested if i != ref]
            for index, decision in zip(others, ordered_map(stack_candidate, others, workers)):
                key = str(index)
                decisions[key] = decision
                record = decision['stack_pass']
                if record['selected']:
                    poses[key] = metrics[key]['matrix_yx'] = record.pop('selected_matrix_yx')
                print(f'Stack pass {index}: {record.get("reason", "accepted")}', flush=True)

        review = dict(translations, matrices_yx=poses, metrics=metrics, rotation_refinement=decisions,
                      rotation_settings=vars(settings), alignment='ael_visual',
                      qualification='Aesthetic refinement of conservative translations with held-out verification')
        with output.open('x') as stream:
            stream.write(json.dumps(review, indent=2, allow_nan=False)+'\n')
        return output

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, result in zip(requested, executor.map(fit, requested)):
            if 'error' in result:
                reason = result['error']
                rejected.append(dict(index=index, reason=reason))
                edges.append(dict(parent=ref, child=index, accepted=False, reason=reason))
                print(f'Direct visual alignment failed for frame {index}: {reason}', flush=True)
                continue
            matrix, quality, check = result['matrix'], result['quality'], result['check']
            if quality['status'] != 'registered' or not check['passed']:
                if index == ref:
                    raise ValueError('AEL-style reference registration did not pass its checks')
                reason = (f'held-out correlation {quality["heldout_correlation"]:.3f} (minimum 0.650), '
                          f'rotation {quality["angle_deg"]:.3f}° (maximum absolute {settings.max_angle:.3f}°)')
                if not check['passed']:
                    reason += ('; independent rigid check: ' + (check.get('reason') or
                        f'{check["disagreement_native_px"]:.3f} native pixels disagreement (maximum {min(4., check_factor):.3f})'))
                candidates[index] = (matrix, quality, reason)
                print(f'AEL-style visual registration {index+1}/{len(frames)}: candidate — {reason}', flush=True)
                continue
            poses[str(index)] = matrix.tolist()
            metrics[str(index)] = dict(path=[index] if index == ref else [index, ref],
                reference=index == ref, matrix_yx=matrix.tolist(), **quality)
            if index != ref:
                edges.append(dict(parent=ref, child=index, accepted=True, quality=quality))
            print(f'AEL-style visual registration {index+1}/{len(frames)}: accepted', flush=True)
        # Only direct, automatically accepted poses may anchor a second edge.
        # Group by parent so release_pages never closes a shared active memmap.
        groups = {}
        for index in requested:
            if str(index) in poses:
                continue
            parent = bridge_parent(report['inputs'], index, ref, poses)
            if parent is not None:
                groups.setdefault(parent, []).append(index)
        for parent, children in groups.items():
            print(f'Trying {len(children)} visual alignments via frame {parent}', flush=True)
            target = auxiliary(parent)
            target_valid = valid_mask(target)
            audit = auxiliary(parent, check_factor)
            def retry(index):
                return fit(index, parent, target, target_valid, audit)
            for index, result in zip(children, executor.map(retry, children)):
                if 'error' in result:
                    edges.append(dict(parent=parent, child=index, accepted=False, reason=result['error']))
                    print(f'Bridge {index} via {parent}: {result["error"]}', flush=True)
                    continue
                quality = result['quality']
                matrix = np.asarray(poses[str(parent)]) @ result['matrix']
                total = float(np.degrees(np.arctan2(-matrix[0,1], matrix[0,0])))
                if quality['status'] != 'registered' or not result['check']['passed'] or abs(total) > settings.max_angle:
                    reason = f'Failed intermediate alignment checks (total rotation {total:.3f}°)'
                    edges.append(dict(parent=parent, child=index, accepted=False, quality=quality, reason=reason))
                    print(f'Bridge {index} via {parent}: {reason}', flush=True)
                    continue
                direct = candidates.pop(index, None)
                if direct:
                    edges.append(dict(parent=ref, child=index, accepted=False, reason=direct[2], quality=direct[1]))
                rejected = [item for item in rejected if item['index'] != index]
                poses[str(index)] = matrix.tolist()
                metrics[str(index)] = dict(quality, path=[index, parent, ref], reference=False,
                    matrix_yx=matrix.tolist(), edge_angle_deg=quality['angle_deg'], angle_deg=total)
                edges.append(dict(parent=parent, child=index, accepted=True, quality=quality,
                                  matrix_yx=result['matrix'].tolist()))
                print(f'Bridge {index} via {parent}: accepted, total {total:.3f}°', flush=True)
    reasons = {entry['index']: entry['reason'] for entry in rejected}
    def accepted_reason(index):
        path = metrics.get(str(index), {}).get('path', [])
        if len(path) == 3:
            return f'Passed visual alignment via {Path(report["inputs"][path[1]]["path"]).name}'
        return 'Passed visual alignment checks'

    rows = [dict(index=i, filename=Path(report['inputs'][i]['path']).name,
                 status='candidate' if i in candidates else 'accepted' if str(i) in poses else 'rejected',
                 reason=candidates[i][2] if i in candidates else reasons.get(i, accepted_reason(i)),
                 exposure_s=report['inputs'][i]['metadata'].get('exposure_s'),
                 reference=i == ref,
                 measurements=candidates[i][1] if i in candidates else metrics.get(str(i), {}))
            for i in requested]
    selected_candidates = set(review_frames(rows))
    for index, (matrix, quality, reason) in candidates.items():
        choice = 'Include experimental frame' if index in selected_candidates else 'Exclude frame'
        quality = dict(quality, user_decision=choice, rejection_criteria=reason)
        if index in selected_candidates:
            poses[str(index)] = matrix.tolist()
            metrics[str(index)] = dict(path=[index, ref], reference=False, matrix_yx=matrix.tolist(), **quality)
            edges.append(dict(parent=ref, child=index, accepted=True, quality=quality))
            print(f'WARNING: Frame {index} included by user despite AEL-style alignment criteria: {reason}', flush=True)
        else:
            rejected.append(dict(index=index, reason=reason, candidate_matrix_yx=matrix.tolist(), quality=quality))
            edges.append(dict(parent=ref, child=index, accepted=False, reason=reason, quality=quality))
            print(f'WARNING: AEL-style registration excluded frame {index}: {reason}', flush=True)
    if len(poses) < 2 and len(requested) > 1:
        raise ValueError('Fewer than two frames passed AEL-style visual registration')
    review = dict(input_source_sha256=[item['metadata']['source_sha256'] for item in report['inputs']],
        reference=ref, matrices_yx=poses, metrics=metrics, edges=edges, rejected_frames=rejected,
        factor=report['recipe']['processing']['registration_bin'], roi_xywh=roi,
        alignment="ael_visual", rotation_settings=vars(settings),
        qualification='AEL-style visual alignment; no independent graph or distortion correction; not scientific geometry')
    with output.open('x') as stream:
        stream.write(json.dumps(review, indent=2, allow_nan=False)+'\n')
    return output
