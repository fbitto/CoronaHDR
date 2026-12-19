"""Folder processing with fresh preparation or an explicit legacy acquisition profile."""
import hashlib
from collections import Counter
import json
import os
from pathlib import Path

from .raw import FOLDER_RAW_EXTENSIONS, RAW_EXTENSIONS
from .performance import stage
from .profiling import operation
from .work_paths import JOB_DIRECTORIES, work_exclusion_root

ROLES = ('light', 'bias', 'dark', 'flat', 'dark_flat')


def progress_stage(name):
    if os.environ.get('CORONAHDR_INTERACTIVE') == '1':
        print('CORONAHDR_STAGE ' + name, flush=True)


def preview_ready(role, path=None, reason=None):
    if os.environ.get('CORONAHDR_INTERACTIVE') == '1':
        print('CORONAHDR_PREVIEW_READY ' + json.dumps(dict(role=role, path=str(path) if path else None, reason=reason)), flush=True)


def related_folders(lights, work=None):
    """Search the nearby tree, never working storage or symlinked directories."""
    lights = Path(lights).resolve()
    aliases = {'bias': {'bias', 'biases', 'offsets'}, 'dark': {'dark', 'darks'},
               'flat': {'flat', 'flats'}, 'dark_flat': {'darkflat', 'darkflats', 'flatdarks'}}
    result = {role: [] for role in aliases}
    work = Path(work).resolve() if work is not None else work_exclusion_root()
    for root, directories, _ in os.walk(lights.parent, followlinks=False):
        depth = len(Path(root).relative_to(lights.parent).parts)
        directories[:] = sorted(d for d in directories if depth < 2 and d not in ('CoronaHDR_Work', *JOB_DIRECTORIES)
            and not (Path(root)/d).is_symlink() and not (Path(root)/d).resolve().is_relative_to(work))
        for name in directories:
            path = Path(root)/name
            normalized = name.lower().replace('_', '').replace('-', '').replace(' ', '')
            for role, names in aliases.items():
                if normalized in names and path != lights:
                    result[role].append(path)
    return result


def discover(folder, work):
    folder, work = Path(folder).resolve(), Path(work).resolve()
    if not folder.is_dir() or folder.is_relative_to(work) or any(part in JOB_DIRECTORIES for part in folder.parts):
        raise ValueError(f'Select an original image folder outside the working directory: {folder}')
    extensions = RAW_EXTENSIONS | {'.fits', '.fit', '.fts', '.tif', '.tiff'}
    files = []
    for root, directories, names in os.walk(folder, followlinks=False):
        directories[:] = sorted(d for d in directories if d not in ('CoronaHDR_Work', *JOB_DIRECTORIES)
            and not (Path(root)/d).is_symlink() and not (Path(root)/d).resolve().is_relative_to(work))
        files.extend(Path(root)/name for name in sorted(names)
                     if Path(name).suffix.lower() in extensions and not (Path(root)/name).is_symlink())
    return files


def deduplicate_calibration_items(items):
    """Keep one copy of each identical RAW and matching sidecar per calibration role."""
    duplicates = []
    for role in ROLES[1:]:
        entries = items.get(role, [])
        sizes = Counter(Path(item['path']).stat().st_size for item in entries)
        seen, unique = {}, []
        for item in entries:
            path = Path(item['path'])
            if sizes[path.stat().st_size] == 1:
                unique.append(item)
                continue
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest not in seen:
                seen[digest] = item
                unique.append(item)
                continue
            original = seen[digest]
            original_path = Path(original['path'])
            sidecars = [p.with_suffix(p.suffix + '.json') for p in (original_path, path)]
            declarations = [json.loads(p.read_text()) if p.is_file() else {} for p in sidecars]
            if original.get('overrides') != item.get('overrides') or declarations[0] != declarations[1]:
                raise ValueError(f'Duplicate {role} RAWs have conflicting metadata: {original_path}, {path}')
            duplicates.append(dict(role=role, path=str(path), duplicate_of=str(original_path), source_sha256=digest))
        if entries:
            items[role] = unique
    if duplicates:
        print(f'WARNING: Excluded {len(duplicates)} duplicate calibration copies from master construction; originals retained.', flush=True)
    return duplicates


def verify_duplicate_master_sources(report):
    """Uniform repetitions in a median stack are equivalent to unique inputs."""
    for role, masters in report.get('calibration', {}).items():
        for master in masters:
            groups = {}
            for item in master['sources']:
                groups.setdefault(item['metadata']['source_sha256'], []).append(item['metadata'])
            counts = {len(metadata) for metadata in groups.values()}
            if not counts or max(counts) == 1:
                continue
            if len(counts) != 1 or any(any(value != group[0] for value in group[1:]) for group in groups.values()):
                raise ValueError(f'Saved {role} master has uneven duplicate weighting or conflicting metadata; rebuild a fresh preparation.')
            print(f'WARNING: Reusing {role} master with {max(counts)} identical copies of every unique exposure; median is unchanged.', flush=True)


@operation('Verify acquisition originals')
def match_profile(folders, source, work):
    source = Path(source)
    report = json.loads((source/'report.json').read_text())
    verify_duplicate_master_sources(report)
    known = {'light': [item['metadata']['source_sha256'] for item in report['inputs']]}
    for role in ROLES[1:]:
        known[role] = [item['metadata']['source_sha256']
            for master in report.get('calibration', {}).get(role, []) for item in master['sources']]
    selected, audit, role_hashes = [], {}, {}
    for role in ROLES:
        paths = discover(folders[role], work) if folders.get(role) else []
        family = report.get('recipe', {}).get('camera_family')
        if family in FOLDER_RAW_EXTENSIONS:
            extensions = FOLDER_RAW_EXTENSIONS[family]
            paths = [p for p in paths if p.suffix.lower() in extensions]
        if role == 'light' and not paths:
            raise ValueError('The lights folder contains no supported images')
        hashes = []
        for path in paths:
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            bias_alias = role in ('dark', 'dark_flat') and not known[role] and digest in known['bias']
            if digest not in known[role] and not bias_alias:
                raise ValueError(f'No validated automatic profile for {role} file: {path}. '
                                 'Prepare and validate this acquisition before reusing its profile.')
            hashes.append(digest)
        if role == 'light' and len(hashes) != len(set(hashes)):
            raise ValueError(f'Duplicate image content in {role} folder')
        if role == 'light':
            selected = sorted(known[role].index(digest) for digest in hashes)
        role_hashes[role] = set(hashes)
        audit[role] = []
        seen = {}
        for path, digest in zip(paths, hashes):
            entry = dict(path=str(path), source_sha256=digest)
            if role in ('dark', 'dark_flat') and digest in known['bias'] and not known[role]:
                entry.update(effective_role='bias', selected_role=role)
            if digest in seen:
                entry['duplicate_of'] = seen[digest]
            else:
                seen[digest] = str(path)
            audit[role].append(entry)
    aliases = {role for role in ('dark', 'dark_flat') if audit[role] and all(item.get('effective_role') == 'bias' for item in audit[role])}
    for role in ROLES[1:]:
        expected = set(known['bias'] if role in aliases else known[role])
        supplied = role_hashes[role]
        if role == 'bias' and not supplied and aliases:
            supplied = set.union(*(role_hashes[name] for name in aliases))
        if supplied != expected:
            raise ValueError(f'The selected {role} frames differ from the verified preparation. '
                             'Select the original calibration folder used for this dataset.')
    return selected, audit


def run_both_folders(job_path, job):
    """Run each policy independently, sharing the original preparation and geometry."""
    from .desktop_jobs import named_masters, required_result_files, final_output_names
    if job.get('resumed_from') and job.get('previous_result'):
        previous = Path(job['previous_result'])
        if all((previous/name).is_file() for name in required_result_files(job)):
            completed = json.loads((previous/'report.json').read_text())
            if completed.get('folder_processing', {}).get('hdr_mode') == 'both':
                from .streaming import load_cached_run
                source = Path(job['profile_source'])
                saved = json.loads((source/'report.json').read_text())
                load_cached_run(source, saved['recipe'])
                job['result'] = str(previous)
                job_path.write_text(json.dumps(job, indent=2)+'\n')
                print('Resumed completed HDR pair; publishing saved results', flush=True)
                return
    root, output = job_path.parent, Path(job['result'])
    output.mkdir(parents=True)
    shared_source = job.get('profile_source')
    shared_review = job.get('profile_review')
    requested_alignment = job.get('alignment', 'conservative')
    results, warnings = {}, []
    for mode in ('scientific', 'aesthetic'):
        print(f'Starting {mode} HDR', flush=True)
        if results:
            progress_stage(mode)
        child_root = root/mode
        child_root.mkdir()
        child = dict(job, hdr_mode=mode, work=str(child_root), result=str(output/mode),
                     profile_source=shared_source, profile_review=shared_review,
                     alignment='conservative' if mode == 'scientific' else requested_alignment,
                     output_base_name='', _shared_geometry=bool(results), _preview_main=(mode == 'aesthetic'))
        if mode == 'scientific':
            child['highlight_recovery'] = False
            child.pop('ael_visual_review', None)
        elif requested_alignment == 'conservative' and report.get('output', {}).get('canvas') in ('union', 'intersection'):
            child['shared_crop'] = dict(indices=report['accepted_indices'], crop=report['output']['canvas'] == 'intersection')
        for key in ('resumed_from', 'previous_result', 'defect_detection', 'defect_selection', 'original_profile_source'):
            child.pop(key, None)
        if not shared_source and not child.get('resume_acquisition'):
            job['resume_acquisition'] = str(child_root/'acquisition')
            job_path.write_text(json.dumps(job, indent=2)+'\n')
        child_path = child_root/'job.json'
        child_path.write_text(json.dumps(child, indent=2)+'\n')
        run_folders(child_path)
        child = json.loads(child_path.read_text())
        shared_source = child.get('original_profile_source', child['profile_source'])
        if mode == 'scientific' or requested_alignment == 'conservative':
            shared_review = child['profile_review']
        elif child.get('ael_visual_review'):
            job['ael_visual_review'] = child['ael_visual_review']
        if mode == 'aesthetic' and job.get('highlight_recovery'):
            job['highlight_pixels'] = child.get('highlight_pixels', 0)
        job.update(profile_source=shared_source, profile_review=shared_review)
        job_path.write_text(json.dumps(job, indent=2)+'\n')
        report = json.loads((output/mode/'report.json').read_text())
        results[mode] = dict(report=f'{mode}/report.json', accepted_indices=report['accepted_indices'],
                             defect_detection=report.get('defect_detection'))
        warnings.extend(report.get('warnings', []))
    base = job.get('output_base_name') or 'CoronaHDR'
    for mode in ('scientific', 'aesthetic'):
        results[mode]['named_masters'] = (list(final_output_names(mode, base, job.get('output_format', 'both'), highlights=bool(job.get('highlight_pixels'))))
            if job.get('publication') == 'standalone_final_files_v1' else named_masters(output/mode, output, base, mode))
    summary = dict(folder_processing=dict(hdr_mode='both', output_base_name=base, alignment=requested_alignment,
                                          output_format=job.get('output_format', 'both')), results=results,
                   warnings=list(dict.fromkeys(warnings)))
    (output/'report.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    job['warnings'] = summary['warnings']
    job_path.write_text(json.dumps(job, indent=2)+'\n')


def rejected_frame_geometry(report, review, indices):
    """Recover existing measured translations only, including failed cycle checks."""
    import numpy as np
    registration = report.get('registration', {})
    reference = report['reference'] if 'reference' in report else review.get('reference')
    known = {int(i): (np.asarray(matrix, dtype=float), review.get('metrics', {}).get(i, {}))
             for i, matrix in review['matrices_yx'].items()}
    candidates = {}
    rejected = {item['index']: item['reason'] for item in report.get('rejected_frames', [])}
    for key, metric in registration.get('photometric_candidates', {}).items():
        index = int(key)
        if 'geometrically_registered_indices' in registration and index not in registration['geometrically_registered_indices']:
            continue
        shift = np.asarray(metric.get('shift_dy_dx'), dtype=float)
        if shift.shape != (2,) or not np.isfinite(shift).all():
            continue
        pose = np.eye(3)
        pose[:2, 2] = shift
        known[index] = (pose, metric)
        if index in indices and index in rejected:
            candidates[index] = dict(matrix_yx=pose.tolist(), metric=dict(metric))
    factor = registration.get('auxiliary_bin')
    if not isinstance(factor, (int, float)) or not np.isfinite(factor) or factor <= 0:
        return candidates
    for index in indices:
        if index not in rejected or index in known or index in candidates:
            continue
        edges = []
        for edge in registration.get('edges', []):
            parent = edge.get('parent')
            if edge.get('child') != index or not edge.get('accepted') or parent not in known:
                continue
            pose, parent_metric = known[parent]
            shift = np.asarray(edge.get('shift_dy_dx'), dtype=float)
            residual = edge.get('relative_residual')
            if (pose.shape != (3, 3) or not np.isfinite(pose).all() or
                    not np.array_equal(pose[:, :2], np.eye(3)[:, :2]) or pose[2,2] != 1 or
                    shift.shape != (2,) or not np.isfinite(shift).all() or
                    not isinstance(residual, (int, float)) or not np.isfinite(residual)):
                continue
            path = parent_metric.get('path', [reference] if parent == reference else [])
            if not path or path[-1] != reference:
                continue
            composed = pose.copy()
            composed[:2,2] += shift*factor
            edges.append((residual, parent, composed, edge, path))
        if edges:
            _, parent, matrix, edge, path = min(edges, key=lambda value: (value[0], value[1]))
            metric = dict(edge, parent=parent, path=[index, *path], shift_dy_dx=matrix[:2,2].tolist(),
                          consistency_status='User-review candidate from measured pair; failed preparation checks')
            if len(edges) > 1:
                metric['cycle_disagreement_px'] = max(float(np.linalg.norm(matrix[:2,2]-candidate[2][:2,2])) for candidate in edges)
            candidates[index] = dict(matrix_yx=matrix.tolist(), metric=metric)
    return candidates


def run_folders(job_path):
    from .aesthetic_pipeline import build_aesthetic_hdr
    job_path = Path(job_path)
    job = json.loads(job_path.read_text())
    mode = job.get('hdr_mode', 'aesthetic')
    alignment = job.get('alignment', 'conservative')
    if alignment not in ('conservative', 'ael_visual') or (alignment == 'ael_visual' and mode == 'scientific'):
        raise ValueError('AEL-style visual alignment is available only for aesthetic output')
    if job.get('highlight_recovery') and mode == 'scientific':
        raise ValueError('Prominence highlight recovery requires aesthetic output')
    if mode == 'both':
        return run_both_folders(job_path, job)
    if mode not in ('aesthetic', 'scientific'):
        raise ValueError('HDR mode must be aesthetic or scientific')
    warnings = []

    def warn(message):
        if message not in warnings:
            warnings.append(message)
            print(f'WARNING: {message}', flush=True)

    if mode == 'aesthetic':
        warn('Aesthetic HDR uses empirical exposure/background matching; the output is not calibrated radiance.')
    else:
        warn('Scientific mode enforces radiometric rejection; it does not provide absolute radiometric calibration or a measured noise model.')
    print('Inspecting image folders and checking acquisition profile…', flush=True)
    reused_registration = bool(job.get('profile_source'))
    if not job.get('profile_source'):
        from .canon import prepare_canon
        if job.get('bias_fallback') and not job['folders'].get('bias'):
            raise ValueError('For a new acquisition, select actual bias frames in the bias folder; dark roles are not inferred')
        family = job.get('camera_family', 'Canon')
        cache = job.get('reference_cache')
        if cache and not job.get('resume_acquisition'):
            try:
                cached = json.loads((Path(cache)/'report.json').read_text())
                if not job.get('pick_reference'):
                    sources = [*cached['inputs'], *(item for group in cached['calibration'].values()
                               for master in group for item in master['sources'])]
                    if any('source_sidecar_sha256' not in item['metadata'] for item in sources):
                        raise ValueError('Saved preparation predates metadata sidecar verification')
                selected, cache_audit = match_profile(job['folders'], cache, Path(job['work']))
                if len(selected) != len(cached['inputs']):
                    raise ValueError('Different light frames')
                if not job.get('pick_reference') and (
                    {Path(item['path']).resolve() for items in cache_audit.values() for item in items}
                    != {Path(item['path']).resolve() for item in sources}):
                    raise ValueError('Different original paths or calibration copies')
                from .streaming import load_cached_run
                load_cached_run(Path(cache), cached['recipe'])
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f'Preparing fresh frames. Saved preparation unavailable: {error}', flush=True)
                cache = None
            if cache and not job.get('pick_reference'):
                from .decisions import ask
                reuse = 'Reuse verified preparation'
                if ask('The same light and calibration originals are available from a completed job. '
                       'Reuse its calibrated frames, including the saved dark exposure and temperature decisions?',
                       [reuse, 'Rebuild calibration and preparation'], reuse) != reuse:
                    cache = None
        else:
            cache = None
        if not cache and not job.get('resume_acquisition') and job.pop('reference_cache', None) is not None:
            job_path.write_text(json.dumps(job, indent=2)+'\n')
        with stage('preparation and initial registration'):
            source, review = prepare_canon(job['folders'], job['work'], job_path.parent/'acquisition',
                                           camera_family=family,
                                           **({'reference_cache': cache} if cache else {}),
                                           **({'pick_reference': True} if job.get('pick_reference') else {}),
                                           **({'resume_from': job['resume_acquisition']} if job.get('resume_acquisition') else {}))
        job.update(profile_source=str(source.resolve()), profile_review=str(review.resolve()))
        job_path.write_text(json.dumps(job, indent=2)+'\n')
    indices, audit = match_profile(job['folders'], job['profile_source'], job['work'])
    duplicate_count = sum('duplicate_of' in item for role in ROLES[1:] for item in audit.get(role, []))
    if duplicate_count:
        warn(f'{duplicate_count} duplicate calibration file copies represent the same original exposures; no independent calibration samples are added.')
    saved_report = json.loads((Path(job['profile_source'])/'report.json').read_text())
    identity_warning = saved_report.get('recipe', {}).get('camera_identity_warning')
    if identity_warning:
        warn(identity_warning)
    for key in ('dark_temperature_warnings', 'dark_exposure_warnings'):
        for message in saved_report.get('recipe', {}).get(key, []):
            warn(message)
    rejected = saved_report.get('rejected_frames', [])
    retryable = any(item.get('reason') != 'Reference-level radiometric disagreement' for item in rejected)
    if retryable and reused_registration and not job.get('ael_visual_review') and not job.get('_shared_geometry'):
        from .decisions import ask
        choice = ask(f'Saved registration excluded {len(rejected)} frames. Retry registration with larger shifts '
            'using the cached preparation? Quality checks remain enforced; a smaller shared field may be needed.',
            ['Retry registration with larger shifts', 'Keep saved registration'], 'Keep saved registration')
        if choice == 'Retry registration with larger shifts':
            from uuid import uuid4
            from .pipeline import run_manifest
            from .canon import write_translation_review
            retry = job_path.parent/f'registration-retry-{uuid4().hex[:12]}'
            recipe = json.loads(json.dumps(saved_report['recipe']))
            recipe['max_shift'] = max(recipe.get('max_shift', 256), max(saved_report['output']['shape_yx']))
            options = recipe.setdefault('processing', {})
            for key in ('rigid_review', 'registration_review'):
                options.pop(key, None)
            options.update(mode='disk', cache_from=job['profile_source'], include_indices=indices,
                           work_directory=str(retry/'work'), rejection_policy='exclude', decision_stage='Registration retry')
            manifest = retry.with_suffix('.json')
            manifest.write_text(json.dumps(recipe, indent=2)+'\n')
            updated = run_manifest(manifest, retry, prepare_only=True)
            review_path = retry/'geometry.json'
            write_translation_review(updated, recipe, review_path)
            job.update(profile_source=str(retry.resolve()), profile_review=str(review_path.resolve()))
            job.pop('ael_visual_review', None)
            # A changed registration requires a fresh HDR, even if an older result completed.
            job.pop('previous_result', None)
            job_path.write_text(json.dumps(job, indent=2)+'\n')
    if job.get('resumed_from') and job.get('previous_result'):
        from .streaming import load_cached_run
        saved = json.loads((Path(job['profile_source'])/'report.json').read_text())
        load_cached_run(Path(job['profile_source']), saved['recipe'])
        previous = Path(job['previous_result'])
        if (previous/'report.json').is_file() and all((previous/name).is_file() for name in ('master.fits', 'master.tiff')):
            try:
                completed = json.loads((previous/'report.json').read_text())
            except json.JSONDecodeError:
                completed = {}
            if 'folder_processing' in completed and (not job.get('save_intermediates') or 'intermediates' in completed):
                job['result'] = str(previous)
                job_path.write_text(json.dumps(job, indent=2)+'\n')
                print('Resumed completed HDR; publishing saved result', flush=True)
                return
    aliases = [role for role in ('dark', 'dark_flat') if audit.get(role) and
               all(item.get('effective_role') == 'bias' for item in audit[role])]
    if aliases:
        job['bias_fallback'] = True
        warn(f'Validated bias files selected as {", ".join(aliases)} are used as pedestal-only substitutes, once; no thermal-dark or hot-pixel correction is measured.')
    if job.get('bias_fallback'):
        if not job['folders'].get('bias') and not aliases:
            raise ValueError('Bias fallback requires validated bias frames')
        warn('Bias used as the missing-dark fallback: pedestal correction only, applied once; bias alone does not correct thermal dark signal or hot pixels.')
    else:
        if not job['folders'].get('dark'):
            warn('No thermal-dark correction. Bias subtraction, when supplied, removes only the pedestal.')
        if not job['folders'].get('dark_flat'):
            if saved_report.get('recipe', {}).get('processing', {}).get('shared_dark_folder'):
                print('Flat calibration uses masters from the shared Dark folder.', flush=True)
            else:
                warn('No dark-flat correction. Flat thermal signal may remain after bias correction.')
    job['bias_folder_aliases'] = aliases
    saved_visual = job.get('ael_visual_review') if alignment == 'ael_visual' else None
    geometry = saved_visual or job['profile_review']
    review = json.loads(Path(geometry).read_text())
    accepted = [i for i in indices if str(i) in review['matrices_yx']]
    overrides = [i for i in accepted if review.get('metrics', {}).get(str(i), {}).get('user_decision') == 'Include experimental frame']
    report = json.loads((Path(job['profile_source'])/'report.json').read_text())
    reference = report.get('reference', report['recipe'].get('reference'))
    if reference not in accepted:
        raise ValueError(f'The verified reference frame {reference} is absent from the lights folder')
    recovery = review.get('recovery', {}) if saved_visual else {}
    if not saved_visual:
        from .decisions import select_qualified_frames
        if mode == 'aesthetic' and report.get('registration', {}).get('photometric_candidates'):
            from .aesthetic_pipeline import assess_candidates
            with stage('aesthetic candidate validation'):
                recovery = assess_candidates(Path(job['profile_source']), report, indices)
        reasons = {item['index']: item for item in report.get('rejected_frames', [])}
        experimental = rejected_frame_geometry(report, review, indices)
        rows = []
        for i in indices:
            rejected = reasons.get(i, {})
            diagnostic = rejected.get('diagnostic', {})
            check = recovery.get(str(i), {})
            metric = (review.get('metrics', {}).get(str(i), {}) or
                      report.get('registration', {}).get('photometric_candidates', {}).get(str(i), {}) or
                      experimental.get(i, {}).get('metric', {}))
            radiometry = diagnostic or report.get('registration', {}).get('reference_radiometry', {}).get(str(i), {})
            median_error = radiometry.get('raw_relative_error')
            regional_error = max(radiometry.get('raw_regional_relative_errors') or [], default=None)
            reason = rejected.get('reason', 'No qualified geometry')
            if i in accepted:
                reason = 'Passed preparation checks'
                disagreement = max((value for value in (median_error, regional_error) if value is not None), default=0.)
                if disagreement >= .08:
                    reason = f'{disagreement:.1%} brightness disagreement with reference. Check for haze or inconsistent exposure.'
            rows.append(dict(index=i, filename=Path(report['inputs'][i]['path']).name,
                exposure_s=report['inputs'][i]['metadata'].get('exposure_s'), reference=i == reference,
                status='accepted' if i in accepted else 'recoverable' if check.get('qualified') else 'rejected',
                allow_override=i in experimental and i not in accepted and not check.get('qualified'),
                reason=reason if i in accepted else check.get("reason", reason),
                measurements=dict(correlation=metric.get('correlation'), matched_error=check.get('matched_error'),
                    matched_regional_error=check.get('matched_regional_error'),
                    median_error=median_error, regional_error=regional_error)))
        if alignment == 'ael_visual':
            for row in rows:
                row['include_recovered'] = row['status'] == 'recoverable'
        accepted = select_qualified_frames(rows)
        job['alignment_rows'] = rows
        manual = {str(row['index']): dict(reason=row['reason'], matrix_yx=experimental[row['index']]['matrix_yx'],
                                         measurement=experimental[row['index']]['metric'])
                  for row in rows if row['index'] in accepted and row['status'] == 'rejected' and row['allow_override']}
        if recovery or manual:
            # Keep original scientific geometry immutable. User-selected poses have their own review.
            from uuid import uuid4
            review['recovery'] = recovery
            for i in accepted:
                record = recovery.get(str(i), {})
                if record.get('qualified'):
                    review['matrices_yx'][str(i)] = record['matrix_yx']
                    review.setdefault('metrics', {})[str(i)] = report['registration']['photometric_candidates'][str(i)]
            if manual:
                review['manual_frame_overrides'] = manual
                for key, record in manual.items():
                    i = int(key)
                    review['matrices_yx'][key] = record['matrix_yx']
                    review.setdefault('metrics', {})[key] = dict(experimental[i]['metric'],
                        user_decision='Include experimental frame', rejection_criteria=record['reason'])
                    warn(f'Frame {i} included by explicit user override: {record["reason"]}. Inspect the result for alignment and radiometric artefacts.')
                overrides = sorted({*overrides, *map(int, manual)})
            if alignment == 'conservative':
                visual_review = job_path.parent/f'frame-selection-geometry-{uuid4().hex[:12]}.json'
                visual_review.write_text(json.dumps(review, indent=2, allow_nan=False))
                geometry = str(visual_review)
        by_exposure = {row['exposure_s'] for row in rows if row['exposure_s']}
        used = {row['exposure_s'] for row in rows if row['index'] in accepted}
        for exposure in sorted(by_exposure - used):
            warn(f'No selected frames at {exposure:g} s. This exposure bracket will be absent.')
        if len(accepted) < 2 and len(indices) > 1:
            raise ValueError('Select at least two qualified frames to build an HDR')
        if alignment == 'ael_visual':
            from uuid import uuid4
            from .ael_visual import write_review
            from .iterative_registration import RotationSettings
            review_path = job_path.parent/f'ael-visual-geometry-{uuid4().hex[:12]}.json'
            print('CORONAHDR_PHASE Refine', flush=True)
            with stage('aesthetic rotation refinement'):
                write_review(job['profile_source'], review_path, indices=accepted, translations=review,
                             settings=RotationSettings(passes=job.get('rotation_passes', 2)))
            geometry = job['ael_visual_review'] = str(review_path.resolve())
            job_path.write_text(json.dumps(job, indent=2)+'\n')
    if job.get('detect_hot_pixels'):
        from .defects import build_profile
        warn('Automatic defect detection is conservative and requires sensor-fixed recurrence plus scene displacement. Selective repair is interpolated data, not thermal calibration.')
        if job.get('defect_detection') is not None:
            previous_selection = job.get('defect_selection', job.get('accepted_indices'))
            if previous_selection is None or set(previous_selection) != set(accepted):
                raise ValueError('Saved hot-pixel detection used a different or unrecorded frame selection. Start a new job to change it.')
            detection = job['defect_detection']
            print('Reused completed defect handling', flush=True)
        else:
            with stage('hot-pixel detection and preparation'):
                profile, detection = build_profile(job['profile_source'], geometry, accepted,
                                                  job_path.parent/'defect-profile', mode, work_directory=job['work'])
            job['original_profile_source'] = job['profile_source']
            job['profile_source'] = str(profile.resolve())
            job['defect_detection'] = detection
            job['defect_selection'] = accepted
            job_path.write_text(json.dumps(job, indent=2)+'\n')
        warn(f'{detection["count"]} persistent detector defects confirmed; '
             f'{"masked" if mode == "scientific" else "selectively repaired where valid"} in the native grid before geometric resampling.')
        if detection.get('skipped_reason'):
            warn(detection['skipped_reason'])
        if detection['unconfirmed_motion_count']:
            warn(f'{detection["unconfirmed_motion_count"]} recurring candidates left unchanged because independent scene displacement is insufficient.')
    job.update(folder_inputs=audit, accepted_indices=accepted,
               rejected_indices=[i for i in indices if i not in accepted],
               method='aesthetic' if mode == 'aesthetic' else 'weighted', warnings=warnings)
    job_path.write_text(json.dumps(job, indent=2)+'\n')
    print(f'Using {len(accepted)} selected frames out of {len(indices)} inputs', flush=True)
    if len(accepted) != len(indices):
        warn(f'{len(indices)-len(accepted)} frames excluded by preparation checks or user selection; see the frame review and report for reasons.')
    print('CORONAHDR_PHASE Integrate', flush=True)
    progress_stage(mode)
    if mode == 'aesthetic':
        shared = job.get('shared_crop', {})
        reuse_crop = shared.get('indices') == accepted and job.get('_shared_geometry')
        with stage('aesthetic HDR'):
            result = build_aesthetic_hdr(job['profile_source'], geometry, job['result'], indices=accepted,
                **({'shared_crop': shared['crop']} if reuse_crop else {}),
                **({'lunar_margin': job['lunar_margin_px']} if job.get('lunar_margin_px') is not None else {}),
                work_directory=job_path.parent/'work')
    else:
        from .pipeline import run_manifest
        recipe = json.loads(json.dumps(report['recipe']))
        recipe.update(method='weighted', reference=reference)
        recipe['processing'] = dict(recipe.get('processing', {}), mode='disk',
            cache_from=job['profile_source'], rigid_review=geometry,
            include_indices=accepted, rejection_policy='exclude', work_directory=str(job_path.parent/'work'),
            decision_stage='Scientific HDR')
        if job.get('lunar_margin_px') is not None:
            recipe['processing']['lunar_margin_px'] = job['lunar_margin_px']
        path = job_path.parent/'recipe.json'
        path.write_text(json.dumps(recipe, indent=2)+'\n')
        print('Checking scientific radiometric consistency; incompatible exposures will be excluded…', flush=True)
        with stage('scientific HDR'):
            result = run_manifest(path, job['result'])
    result['alignment_rows'] = job.get('alignment_rows', [])
    included = result['accepted_indices']
    if review.get('manual_frame_overrides'):
        result['manual_frame_overrides'] = {key: value for key, value in review['manual_frame_overrides'].items() if int(key) in included}
    if recovery:
        result['aesthetic_recovery'] = recovery
        result['recovered_indices'] = [i for i in included if recovery.get(str(i), {}).get('qualified')]
    if job.get('highlight_recovery'):
        from .highlight_recovery import export_estimate
        with stage('prominence highlight recovery'):
            audit = export_estimate(job['result'], result, job.get('output_format', 'both'))
        result['highlight_recovery'] = audit
        job['highlight_pixels'] = audit['pixels']
        if audit['pixels']:
            warn(f"Separate prominence highlight copy estimates {audit['pixels']} pixels using clipped red readings. "
                 'The mask marks affected pixels. The measured master is unchanged.')
        else:
            print('No eligible prominence seams. No extra copy or mask created.', flush=True)
    if job.get('_preview_main', True):
        preview_ready('corona', Path(job['result'])/'master.tiff')
    if set(accepted)-set(included):
        warn(f'{len(set(accepted)-set(included))} additional frames rejected by radiometric quality checks.')
    from .streaming import coverage_summary
    folder = Path(job['result'])
    summary = result['coverage_summary'] = coverage_summary(folder)
    outside = summary['unsupported_outside_lunar']
    saturated = summary['unresolved_saturation']
    print(f"Valid coverage {summary['valid_fraction']:.3%}; lunar-region gaps {summary['unsupported_lunar']}; "
          f"other gaps {outside}; unresolved saturation {saturated}", flush=True)
    if saturated:
        overlap = summary['unresolved_saturation_lunar']
        location = ('lunar mask unavailable' if overlap is None else
                    f'{overlap} overlap lunar masks, {saturated-overlap} outside')
        warn(f'{saturated} pixels saturated in every eligible observation ({location}). '
             'These pixels are included in the gap counts.')
    if outside:
        warn(f'{outside} pixels without valid observations outside lunar masks; consult the support mask.')
    for message in result.get('warnings', []):
        if not str(message).startswith('No thermal dark correction unless'):
            warn(str(message))
    if overrides:
        warn(f'{len(overrides)} frame(s) were included by user despite preparation or visual alignment criteria; '
             'inspect coronal detail and hot-pixel handling carefully. See the geometry review for measurements.')
    if alignment == 'ael_visual':
        warn(f'AEL-style visual result uses {len(included)} of {len(indices)} selected frames. '
             'Inspect coronal detail and the lunar limb for misalignment or unsupported gaps; '
             'the alignment has no independent graph validation.')
    print(f'Final {mode} HDR: {len(included)}/{len(indices)} frames; '
          f'{len(result.get("recovered_indices", []))} recovered', flush=True)
    job.update(warnings=warnings, accepted_indices=included,
               rejected_indices=sorted(set(indices)-set(included)))
    job_path.write_text(json.dumps(job, indent=2)+'\n')
    result['folder_processing'] = dict(hdr_mode=mode, bias_fallback=job.get('bias_fallback', False),
        alignment=alignment,
        bias_folder_aliases=aliases,
        calibration_policy='bias pedestal only; no thermal-dark substitution' if job.get('bias_fallback') else 'verified preparation',
        warnings=warnings)
    if job.get('publication') == 'standalone_final_files_v1':
        from .desktop_jobs import final_output_names
        base = job.get('output_base_name') or 'CoronaHDR'
        result['folder_processing']['output_base_name'] = base
        result['folder_processing']['output_format'] = job.get('output_format', 'both')
        result['folder_processing']['named_masters'] = list(final_output_names(mode, base, job.get('output_format', 'both'), highlights=bool(job.get('highlight_pixels'))))
    elif job.get('output_base_name'):
        from .desktop_jobs import named_masters
        result['folder_processing']['output_base_name'] = job['output_base_name']
        result['folder_processing']['named_masters'] = named_masters(job['result'], job['result'],
                                                                    job['output_base_name'], mode)
    if 'defect_detection' in job:
        result['defect_detection'] = job['defect_detection']
        result['defect_profile'] = job['profile_source']
    result['warnings'] = list(dict.fromkeys([*result.get('warnings', []), *warnings]))
    if job.get('save_intermediates'):
        from .intermediates import export_intermediates
        print('Saving requested linear intermediate images in the temporary job folder…'
              if job.get('publication') == 'standalone_final_files_v1' else
              'Saving requested linear intermediate images in the output folder…', flush=True)
        result['intermediates'] = export_intermediates(job['profile_source'], result, job['result'],
            indices, job['save_intermediates'], warn=warn)
        job_path.write_text(json.dumps(job, indent=2)+'\n')
        result['warnings'] = list(dict.fromkeys([*result.get('warnings', []), *warnings]))
    (Path(job['result'])/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
