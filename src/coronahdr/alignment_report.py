"""Portable alignment records. All poses map source pixels into the reference."""
import csv
import io
import json
import math
from pathlib import Path

import numpy as np

from .alignment_preview import frequency_images, read_pair
from .reference_choice import png


def pose_fields(transform, shape):
    matrix = transform.get('matrix_yx')
    if matrix is None and 'shift_dy_dx' in transform:
        identity = np.eye(3)
        identity[:2,2] = transform['shift_dy_dx']
        matrix = identity.tolist()
    if matrix is None:
        return None, None, None, None
    m = np.asarray(matrix, float)
    angle = math.degrees(math.atan2(m[0,1], m[0,0]))
    if shape is None and abs(angle)>1e-10:
        return None, None, angle, matrix
    center = (np.array(shape if shape is not None else (1,1))-1)/2
    dy, dx = m[:2,:2]@center + m[:2,2] - center
    return float(dx), float(dy), angle, matrix


def pass_history(decision):
    """ECC samples an inverse XY warp. Show clockwise source-to-reference angles."""
    history = []
    for trial in decision.get('passes', []):
        angle = trial.get('angle_deg')
        history.append(dict(stage=trial['stage'], clockwise_deg=-angle if angle is not None else None,
            before=trial.get('translation_correlation'), after=trial.get('heldout_correlation'),
            selected=trial.get('selected',False), reason=trial.get('reason'), residual=trial.get('residual')))
    stack = decision.get('stack_pass')
    if stack:
        angle = stack.get('candidate_angle_deg')
        history.append(dict(stage=3, clockwise_deg=-angle if angle is not None else None,
            before=stack.get('stack',{}).get('before'), after=stack.get('stack',{}).get('after'),
            selected=stack['selected'], reason=stack.get('reason'), residual=stack.get('residual')))
    return history or None


def records(report, source, mode):
    transforms = {t['index']:t for t in report.get('transformations', [])}
    accepted = set(report['accepted_indices'])
    review = {r['index']:r for r in report.get('alignment_rows', [])}
    rejected = {r['index']:r['reason'] for r in report.get('rejected_frames', [])}
    reg = source.get('registration', {})
    initial = {**reg.get('photometric_candidates', {}), **reg.get('transformations', {})}
    shape = report.get('source_shape_yx') or source.get('source_shape_yx')
    ref = report['reference']
    for i, item in enumerate(report['inputs']):
        key = str(i)
        meta = item['metadata']
        row = review.get(i, {})
        measured = initial.get(key, report.get('manual_frame_overrides', {}).get(key, {}).get('measurement', {}))
        d = report.get('rotation_refinement', {}).get(key, {})
        x,y,a,m = pose_fields(transforms.get(i,{}) if i in accepted else {}, shape)
        seed = d.get('translation_yx')
        sx,sy,_,_ = pose_fields({'matrix_yx':seed} if seed is not None else measured, shape)
        status = ('reference' if i == ref else 'recovered' if i in report.get('recovered_indices',[]) else 'accepted')
        if i in accepted and key in report.get('manual_frame_overrides', {}):
            status = 'overridden'
        if i not in accepted:
            status = 'rejected' if row.get('status')=='rejected' or i in rejected else 'excluded'
        rotation = d.get('status') or ('rotated' if a else 'translation' if a is not None else None)
        if i == ref:
            rotation = 'reference'
        parent = measured.get('parent')
        coarse = measured.get('coarse_dy_dx')
        factor = reg.get('auxiliary_bin')
        coarse_y, coarse_x = (np.multiply(coarse, factor).tolist()
                              if coarse is not None and factor else (None,None))
        parent_shift = initial.get(str(parent),{}).get('shift_dy_dx')
        pair_x = pair_y = None
        if parent_shift is not None and sx is not None:
            pair_x, pair_y = sx-parent_shift[1], sy-parent_shift[0]
        checks = row.get('measurements', {})
        reason = d.get('coverage_rollback') or d.get('reason') or row.get('reason') or rejected.get(i)
        if status=='rejected' and i in rejected:
            reason = rejected[i]
        if status == 'overridden':
            reason = 'User override: ' + report['manual_frame_overrides'][key]['reason']
        if status == 'excluded':
            reason = 'Excluded from selection'
        if status == 'recovered' and not d.get('reason') and not d.get('coverage_rollback'):
            reason = 'Passed aesthetic recovery checks'
        history = pass_history(d)
        selected_pass = next((p['stage'] for p in reversed(history or []) if p['selected']),None)
        if rotation != 'rotated':
            selected_pass = None
        check = d.get('stack_pass') or {}
        verification = check.get('independent_check') if check.get('selected') else d.get('independent_check')
        yield dict(mode=mode,index=i,filename=Path(item['path']).name,exposure_s=meta.get('exposure_s'),
            iso=meta.get('iso'),aperture=meta.get('aperture'),reference=ref,status=status,
            rotation=rotation,reason=reason,path=measured.get('path'),parent=parent,
            pair_coarse_x_px=coarse_x,pair_coarse_y_px=coarse_y,pair_refined_x_px=pair_x,pair_refined_y_px=pair_y,
            initial_x_px=sx,initial_y_px=sy,
            x_px=x,y_px=y,angle_deg=a,matrix_yx=m,correlation=measured.get('correlation'),
            median_error=checks.get('median_error'),regional_error=checks.get('regional_error'),
            matched_error=checks.get('matched_error'),matched_regional_error=checks.get('matched_regional_error'),
            candidate_deg=-d['candidate_angle_deg'] if d.get('candidate_angle_deg') is not None else None,
            gain=d.get('correlation_gain'),applied_pass=selected_pass,
            relative_residual=measured.get('relative_residual'),cycle_error_px=measured.get('cycle_disagreement_px'),
            verification_error_px=(verification or {}).get('disagreement_native_px'),
            verification=verification,passes=history,stack_check=check.get('reference'),
            rollback=d.get('coverage_rollback'))


def csv_text(rows):
    def cell(value):
        if isinstance(value,(list,dict)):
            return json.dumps(value, separators=(',',':'),allow_nan=False)
        if isinstance(value,str) and value.lstrip().startswith(('=', '+', '-', '@')):
            return "'"+value
        return value
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({k:cell(v) for k,v in row.items()})
    return out.getvalue()


def load_pairs(root, reference):
    pairs = []
    for path in sorted(root.glob('pair-*.json')):
        try:
            pair = read_pair(path)
            if pair['path'][-1] != reference:
                continue
            pair['images'] = [png(image) for image in pair['images']]
            pair['scores'] = pair['scores'].tolist()
            if 'frequency' in pair:
                import cv2
                frequency = pair['frequency']
                pair['frequency'] = dict(bounds_yx=frequency['bounds_yx'], log_range=frequency['log_range'],
                    images=[png(cv2.cvtColor(image, cv2.COLOR_RGB2BGR)) for image in frequency_images(frequency)])
            pairs.append(pair)
        except (OSError,ValueError,KeyError,TypeError):
            print('WARNING: Unreadable FFT pair skipped', flush=True)
    return pairs


def write_reports(path, elapsed):
    from .desktop_jobs import output_base_name
    from .report_page import render
    job = json.loads(path.read_text())
    output = Path(job['destination'])
    root = Path(job['result'])
    base = output_base_name(job.get('output_base_name','')) or 'CoronaHDR'
    source = {}
    folder = job.get('original_profile_source') or job.get('profile_source') or job.get('source')
    if folder and (Path(folder)/'report.json').is_file():
        source = json.loads((Path(folder)/'report.json').read_text())
    mode = job.get('hdr_mode') or ('scientific' if job.get('method')=='weighted' else 'aesthetic')
    data = dict(name=base,seconds=round(elapsed,1),camera=job.get('camera_family'),rows=[],outputs={},
                ranking=source.get('reference_ranking',[]))
    for label in (['aesthetic','scientific'] if mode=='both' else [mode]):
        report = json.loads(((root/label if mode=='both' else root)/'report.json').read_text())
        data['rows'].extend(records(report,source or report,label))
        data['outputs'][label] = dict(coverage=report.get('coverage_summary'),
            limb=report.get('limb_coverage'),warnings=report.get('warnings',[]))
        data['ranking'] = data['ranking'] or report.get('reference_ranking',[])
    rows = data['rows']
    data['camera'] = data['camera'] or report.get('recipe',{}).get('camera_family')
    counts = {}
    for row in rows:
        if row['mode'] != rows[0]['mode']:
            continue
        category = row['status']
        if category == 'reference':
            category = 'accepted'
        counts[category] = counts.get(category,0)+1
        if row['rotation'] in ('rotated','translation','translation_fallback') and category in ('accepted','recovered','overridden'):
            key = 'rotated' if row['rotation']=='rotated' else 'translation only'
            counts[key] = counts.get(key,0)+1
    print('CORONAHDR_COUNTS '+json.dumps(counts), flush=True)

    camera_model = (report['inputs'][0]['metadata'].get('source_exif') or {}).get('Model')
    if camera_model:
        data['camera'] = str(camera_model)

    def web():
        # Older thumbnail records used the same deterministic binning and stride.
        processing = source.get('recipe',{}).get('processing',{})
        roi = processing.get('registration_roi_xywh')
        factor = processing.get('registration_bin')
        if roi and factor:
            for candidate in data['ranking']:
                candidate.setdefault('step_px',factor*max(1,(max(roi[2:])//factor+479)//480))
                candidate.setdefault('origin_xy',[v+(factor-1)/2 for v in roi[:2]])
        data['pairs'] = load_pairs(path.parent/'alignment',rows[0]['reference'])
        if not data['pairs'] and job.get('resumed_from'):
            data['pairs'] = load_pairs(Path(job['resumed_from']).parent/'alignment',rows[0]['reference'])
        return render(data)
    for ext,generate in [('csv',lambda:csv_text(rows)),('html',web)]:
        target = output/f'{base}_alignment.{ext}'
        try:
            content = generate()
            with target.open('x',encoding='utf-8',newline='') as stream:
                try:
                    stream.write(content)
                    stream.flush()
                except OSError:
                    stream.close()
                    target.unlink(missing_ok=True)
                    raise
            print('CORONAHDR_REPORT '+target.name,flush=True)
        except Exception as error:
            print(f'WARNING: Could not save {ext} alignment report: {error}',flush=True)
