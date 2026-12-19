"""Build fresh camera-specific eclipse recipes and translation geometry."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter, label, map_coordinates
from scipy.optimize import least_squares

from .aesthetic_pipeline import mean4
from .folder_import import discover, deduplicate_calibration_items
from .raw import FOLDER_RAW_EXTENSIONS, RAW_EXTENSIONS, camera_exif, decode_raw, remember_light, reuse_lights


def lunar_disk(data):
    """Measure a closed lunar limb for exclusion only, never for registration."""
    image = gaussian_filter(mean4(data), 1.)
    candidates = []
    for percentile in (90, 95, 97, 98, 99, 99.5):
        bright = binary_closing(image > np.percentile(image, percentile), iterations=2)
        holes, _ = label(binary_fill_holes(bright) & ~bright)
        areas = np.bincount(holes.ravel())
        for component in np.flatnonzero((areas > 64) & (areas < image.size/4)):
            if component == 0:
                continue
            yy, xx = np.nonzero(holes == component)
            radius = np.sqrt(len(xx)/np.pi)
            cx, cy = float(xx.mean()), float(yy.mean())
            if min(cx, cy, image.shape[1]-1-cx, image.shape[0]-1-cy) > 1.4*radius:
                candidates.append((len(xx), cx, cy, radius))
    if not candidates:
        raise ValueError('No closed lunar limb found; supply an explicit recipe with measured lunar_disk')
    _, cx, cy, radius = max(candidates)
    angles = np.linspace(0, 2*np.pi, 360, endpoint=False)
    radii = np.arange(.65*radius, 1.35*radius, .25)
    for _ in range(3):
        profiles = map_coordinates(image, [cy+np.sin(angles[:, None])*radii,
                                          cx+np.cos(angles[:, None])*radii], order=1, mode='nearest')
        gradient = np.gradient(profiles, axis=1)
        peak = gradient.argmax(axis=1)
        strength = gradient[np.arange(len(angles)), peak]
        good = (strength > 0) & (peak > 2) & (peak < len(radii)-3)
        if good.sum() < .8*len(angles):
            raise ValueError('Incomplete lunar limb; supply explicit measured geometry')
        px = cx+np.cos(angles[good])*radii[peak[good]]
        py = cy+np.sin(angles[good])*radii[peak[good]]
        fit = least_squares(lambda p: np.hypot(px-p[0], py-p[1])-p[2], [cx, cy, radius],
                            loss='soft_l1', f_scale=.5,
                            bounds=([cx-radius/4, cy-radius/4, radii[0]],
                                    [cx+radius/4, cy+radius/4, radii[-1]]))
        cx, cy, radius = fit.x
    residual = float(np.median(np.abs(np.hypot(px-cx, py-cy)-radius))*4)
    if not fit.success or residual > max(2., .02*radius*4):
        raise ValueError(f'Unreliable lunar exclusion fit: {residual:.3f} native pixels')
    # A bin4 centre is native coordinate 4*i+1.5; preparation adds limb_margin_px once.
    return [float(cx*4+1.5), float(cy*4+1.5), float(radius*4)], residual


def camera_identity(camera_family, paths, metadata):
    """Keep an unverified detector identity local to one saved acquisition."""
    from uuid import uuid4
    from .decisions import ask

    identities = {item.get('sensor_id') for item in metadata.values()}
    if len(identities) != 1:
        raise ValueError('Camera serials differ or are missing from some files. Separate acquisitions or supply an explicit recipe.')
    models = set()
    for item in metadata.values():
        exif = item.get('source_exif', {})
        make = (exif.get('Make') or '').strip().casefold()
        model = (exif.get('Model') or '').strip()
        if make and make.split()[0] != camera_family.casefold():
            raise ValueError(f'Incompatible camera make for {camera_family} RAW files.')
        if None in identities and (not make or not model):
            raise ValueError('Missing body serial requires camera make and model. Supply explicit metadata in a recipe.')
        if model:
            models.add(model)
    if len(models) > 1:
        raise ValueError('Incompatible camera models. Separate acquisitions or supply an explicit recipe.')
    if None not in identities:
        return None, None
    model = models.pop()
    warning = f'{model} body serial unavailable. Camera identity is unverified and limited to this acquisition.'
    if any(role != 'light' for role in paths):
        confirm = 'Confirm same camera'
        if ask(warning + ' Did all lights and calibration frames come from the same camera body?',
               ['Stop', confirm], 'Stop') != confirm:
            raise ValueError('Calibration without a serial requires same-camera confirmation or an explicit recipe.')
        warning += ' User confirmed the same body for calibration.'
    print(f'WARNING: {warning}', flush=True)
    return f'{model} unverified acquisition {uuid4().hex}', warning


def dark_targets(items):
    """Use a dedicated dark-flat set when present, otherwise share the dark set."""
    if items.get('dark'):
        targets = ['light']
        if items.get('flat') and not items.get('dark_flat'):
            targets.append('flat')
        yield 'dark', targets
    if items.get('dark_flat'):
        if not items.get('flat'):
            raise ValueError('dark_flat supplied without flat frames')
        yield 'dark_flat', ['flat']


def raw_item_metadata(item, metadata_by_path):
    path = Path(item['path'])
    metadata = dict(metadata_by_path[path] if metadata_by_path is not None else camera_exif(path))
    sidecar = path.with_suffix(path.suffix + '.json')
    if sidecar.exists():
        metadata.update(json.loads(sidecar.read_text()))
    metadata.update(item['overrides'])
    exposure = metadata.get('exposure_s')
    if not isinstance(exposure, (int, float)) or not np.isfinite(exposure) or exposure <= 0:
        raise ValueError(f'{path}: a positive exposure_s is required for dark matching')
    return metadata


def confirm_dark_temperatures(items, metadata_by_path=None):
    """Record an acquisition-specific temperature assumption without inventing a reading."""
    from uuid import uuid4
    from .decisions import ask

    warnings = []
    for role, targets in dark_targets(items):
        pair = items[role] + [item for target in targets for item in items[target]]
        groups = {item['overrides'].get('confirmed_dark_temperature_group') for item in pair}
        if len(groups) == 1 and None not in groups:
            continue  # Previously confirmed and saved in the acquisition recipe.
        temperatures = []
        for item in pair:
            temperature = raw_item_metadata(item, metadata_by_path).get('temperature_c')
            if temperature is not None and (not isinstance(temperature, (int, float)) or not np.isfinite(temperature)):
                raise ValueError(f'{item["path"]}: invalid declared temperature_c')
            temperatures.append(temperature)
        if all(value is not None for value in temperatures):
            continue
        target_names = ' and '.join(targets)
        warning = (f'Sensor temperature is unavailable for {role} or {target_names} frames. '
                   'Dark correction depends on temperature. Confirm only if the frames were captured '
                   'under matching sensor temperature conditions. Missing temperatures remain unknown.')
        confirm = 'Confirm matching temperatures'
        if ask(warning, ['Stop', confirm], 'Stop') != confirm:
            raise ValueError(f'{role}: sensor temperature unavailable. Select matching temperature '
                             'conditions in the desktop or provide explicit temperature_c in RAW sidecars.')
        group = uuid4().hex
        for item in pair:
            item['overrides']['confirmed_dark_temperature_group'] = group
        warning = f'User confirmed matching temperature conditions for {role} and {target_names}; some sensor temperatures are unavailable.'
        print(f'WARNING: {warning}', flush=True)
        warnings.append(warning)
    return warnings


def confirm_dark_exposures(items, metadata_by_path=None):
    """Offer exposure alternatives once per target exposure and compatible candidate set."""
    from .calibration import check_dark_temperature
    from .decisions import ask

    warnings = []
    for role, targets in dark_targets(items):
        darks = [raw_item_metadata(item, metadata_by_path) for item in items[role]]
        for target in targets:
            decisions = {}
            for item in items[target]:
                metadata = raw_item_metadata(item, metadata_by_path)
                exposure = metadata['exposure_s']
                candidates = set()
                for dark in darks:
                    if any(metadata.get(key) != dark.get(key) for key in ('sensor_id', 'iso', 'gain')):
                        continue
                    try:
                        check_dark_temperature(metadata, dark)
                    except ValueError:
                        continue
                    candidates.add(dark['exposure_s'])
                if any(np.isclose(exposure, value, rtol=0, atol=1e-9) for value in candidates):
                    item['overrides'].pop('confirmed_dark_exposure_s', None)
                    continue
                if not candidates:
                    raise ValueError(f'No temperature- and camera-compatible {role} for {target} exposure {exposure:g}s')
                ordered = sorted(candidates, key=lambda value: (abs(value-exposure), value))
                key = (exposure, tuple(ordered))
                approved = item['overrides'].get('confirmed_dark_exposure_s', decisions.get(key))
                if approved not in candidates:
                    options = {f'Use {value!r} s {role.replace("_", "-")}': value for value in ordered}
                    message = (f'No exact {role.replace("_", "-")} for {target} exposure {exposure:g} s. '
                               f'The closest available exposure is {ordered[0]:g} s. Choose a master to subtract '
                               'at its original exposure. Approximate subtraction may leave residual thermal signal '
                               'or overcorrect it; exposure scaling is disabled.')
                    choice = ask(message, ['Stop', *options], 'Stop')
                    if choice not in options:
                        raise ValueError(f'No exact {role} exposure {exposure:g}s; choose an alternative in the desktop.')
                    approved = options[choice]
                item['overrides']['confirmed_dark_exposure_s'] = approved
                if key not in decisions:
                    warning = f'User confirmed approximate {role} correction for {target}: {exposure:g}s target, {approved:g}s dark; no exposure scaling.'
                    print(f'WARNING: {warning}', flush=True)
                    warnings.append(warning)
                decisions[key] = approved
    return warnings


def canon_recipe(folders, work, camera_family='Canon'):
    paths = {role: [p for p in discover(folder, work) if p.suffix.lower() in RAW_EXTENSIONS]
             for role, folder in folders.items() if folder}
    if set(paths.get('flat', ())) & (set(paths.get('dark', ())) | set(paths.get('dark_flat', ()))):
        raise ValueError('Flat frames must be separate from covered dark frames. Leave Dark Flat empty to reuse the Dark folder.')
    extensions = FOLDER_RAW_EXTENSIONS[camera_family]
    if any(p.suffix.lower() not in extensions for items in paths.values() for p in items):
        raise ValueError(f'Keep {camera_family} and other camera RAWs in separate acquisition folders')
    if not paths.get('light'):
        raise ValueError(f'No {camera_family} RAW light files found')
    for role, items in paths.items():
        if not items:
            raise ValueError(f'No {camera_family} RAW files in selected {role} folder')
    items = {role: [dict(path=str(path), overrides=dict(state='linear_cfa', role=role))
                    for path in group_paths] for role, group_paths in paths.items()}
    duplicate_inputs = deduplicate_calibration_items(items)
    paths = {role: [Path(item['path']) for item in entries] for role, entries in items.items()}
    metadata_by_path = {}
    for role, role_paths in paths.items():
        activity = f'Inspecting {role.replace("_", "-")} metadata'
        print(f'{activity}: 0/{len(role_paths)} frames', flush=True)
        for completed, path in enumerate(role_paths, 1):
            metadata_by_path[path] = camera_exif(path)
            print(f'{activity}: {completed}/{len(role_paths)} frames — {path.name}', flush=True)
    local_id, warning = camera_identity(camera_family, paths, metadata_by_path)
    if local_id:
        for metadata in metadata_by_path.values():
            metadata['sensor_id'] = local_id
    reference_metadata = metadata_by_path[paths['light'][0]]
    group_keys = ('sensor_id', 'iso', 'aperture', 'focal_length_mm')
    if any(key not in reference_metadata for key in group_keys):
        raise ValueError(f'{camera_family} camera identity, ISO, aperture and focal length are required; supply explicit metadata in a recipe')
    group = {key: reference_metadata[key] for key in group_keys}
    entries, calibration, disks, exposures = [], {}, [], []
    temperature_warnings = confirm_dark_temperatures(items, metadata_by_path)
    exposure_warnings = confirm_dark_exposures(items, metadata_by_path)
    for role, role_items in items.items():
        if role == 'light':
            print(f'Fitting lunar masks: 0/{len(role_items)} frames', flush=True)
        for item in role_items:
            path = Path(item['path'])
            metadata = metadata_by_path[path]
            keys = group_keys if role in ('light', 'flat') else ('sensor_id', 'iso')
            if any(metadata.get(key) != group[key] for key in keys):
                raise ValueError(f'Incompatible {camera_family} {role} acquisition: {path}')
            overrides = item['overrides']
            if local_id:
                overrides['sensor_id'] = local_id
            if role == 'light':
                data, decoded = decode_raw(path)
                remember_light(path, data, decoded)
                disk, residual = lunar_disk(data)
                shape = data.shape
                del data
                exposures.append(metadata['exposure_s'])
                disks.append(disk)
                overrides.update(response_group=json.dumps(group, sort_keys=True), lunar_disk=disk,
                    low_signal=2., limb_margin_px=8., lunar_mask_fit_median_residual_px=residual,
                    lunar_mask_provenance='closed-limb bin4 radial-gradient fit; exclusion only; unpadded radius; 8px limb_margin_px applied during preparation')
                print(f'Fitting lunar masks: {len(disks)}/{len(role_items)} frames — {path.name}, '
                      f'{camera_family} lunar mask fit residual {residual:.3f}px', flush=True)
            elif role in ('dark', 'dark_flat'):
                overrides['dark_contains_bias'] = True
            (entries if role == 'light' else calibration.setdefault(role, [])).append(item)
    # Keep the full output canvas; restrict only the registration auxiliary to corona.
    low = np.floor(np.min([[x-4*r, y-4*r] for x, y, r in disks], axis=0)).astype(int)
    high = np.ceil(np.max([[x+4*r, y+4*r] for x, y, r in disks], axis=0)).astype(int)
    low = np.maximum(low, 0); high = np.minimum(high, shape[::-1])
    roi = [int(low[0]), int(low[1]), int(high[0]-low[0]), int(high[1]-low[1])]
    recipe = dict(camera_family=camera_family, method='weighted', reference=int(np.argsort(exposures)[len(exposures)//2]),
        max_shift=1024, frames=entries, calibration=calibration,
        processing=dict(mode='disk', tile_rows=96, registration_bin=4,
                        registration_roi_xywh=roi, canvas='union', rejection_policy='exclude'))
    if warning:
        recipe['camera_identity_warning'] = warning
    if duplicate_inputs:
        recipe['duplicate_calibration_inputs'] = duplicate_inputs
    if temperature_warnings:
        recipe['dark_temperature_warnings'] = temperature_warnings
    if exposure_warnings:
        recipe['dark_exposure_warnings'] = exposure_warnings
    if items.get('dark') and items.get('flat') and not items.get('dark_flat'):
        recipe['processing']['shared_dark_folder'] = True
    return recipe


@reuse_lights()
def prepare_canon(folders, work, output, camera_family='Canon', *, resume_from=None, pick_reference=False, reference_cache=None):
    """Use the existing detector, registration, calibration and export engine."""
    from .pipeline import run_manifest
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    previous = Path(resume_from) if resume_from is not None else None
    if reference_cache:
        checkpoint = json.loads((Path(reference_cache)/'report.json').read_text())
        recipe = checkpoint['recipe']
        # The previous job may have chosen a different frame. Restore the same
        # median-exposure default as a fresh import, including exposure ties.
        exposure = [item['metadata']['exposure_s'] for item in checkpoint['inputs']]
        recipe['reference'] = int(np.argsort(exposure)[len(exposure)//2])
        recipe['processing']['cache_from'] = str(reference_cache)
        recipe['processing']['choose_again'] = bool(pick_reference)
        print('Reusing verified detector preparation for new registration', flush=True)
    elif previous is not None and (previous/'recipe.json').is_file():
        recipe = json.loads((previous/'recipe.json').read_text())
        if not (previous/'prepared/report.json').is_file() and not (previous/'prepared/preparation/report.json').is_file():
            items = dict(recipe.get('calibration', {}), light=recipe.get('frames', []))
            duplicates = deduplicate_calibration_items(items)
            if duplicates:
                recipe.setdefault('duplicate_calibration_inputs', []).extend(duplicates)
                recipe['calibration'] = {role: entries for role, entries in items.items() if role != 'light'}
            warnings = confirm_dark_temperatures(items)
            if warnings:
                recipe.setdefault('dark_temperature_warnings', []).extend(warnings)
            exposure_warnings = confirm_dark_exposures(items)
            if exposure_warnings:
                recipe['dark_exposure_warnings'] = exposure_warnings
            if items.get('dark') and items.get('flat') and not items.get('dark_flat'):
                recipe.setdefault('processing', {})['shared_dark_folder'] = True
    else:
        recipe = (canon_recipe(folders, work) if camera_family == 'Canon'
                  else canon_recipe(folders, work, camera_family))
    recipe.setdefault('processing', {})['decision_stage'] = 'Preparation and registration'
    recipe['processing']['reference_mode'] = 'pick' if pick_reference else 'automatic'
    if 'reference' in recipe:
        recipe['processing'].setdefault('automatic_reference',recipe['reference'])
    output.mkdir(parents=True)
    manifest = output/'recipe.json'
    manifest.write_text(json.dumps(recipe, indent=2)+'\n')
    source = output/'prepared'
    report = None
    if previous is not None and (previous/'prepared/report.json').is_file():
        try:
            report = json.loads((previous/'prepared/report.json').read_text())
        except json.JSONDecodeError:
            pass
    if report is not None:
        from .streaming import load_cached_run
        source = previous/'prepared'
        load_cached_run(source, report['recipe'])
        print('Resumed completed acquisition and registration', flush=True)
    else:
        recipe['max_shift'] = max(1024, recipe.get('max_shift', 1024))
        if previous is not None and (previous/'prepared/preparation/report.json').is_file():
            recipe['processing']['cache_from'] = str((previous/'prepared/preparation').resolve())
            recipe['processing'].pop('choose_again',None)
            print('Resuming from completed detector preparation', flush=True)
        manifest.write_text(json.dumps(recipe, indent=2)+'\n')
        report = run_manifest(manifest, source, prepare_only=True)
    review_path = output/'geometry.json'
    write_translation_review(report, recipe, review_path)
    return source, review_path


def write_translation_review(report, recipe, review_path):
    matrices, metrics = {}, {}
    # shortcut: automatic geometry fits translations, use a reviewed rigid recipe when rotation is measurable.
    for item in report['transformations']:
        matrix = np.eye(3)
        matrix[:2, 2] = item['shift_dy_dx']
        matrices[str(item['index'])] = matrix.tolist()
        metrics[str(item['index'])] = item
    review = dict(input_source_sha256=[i['metadata']['source_sha256'] for i in report['inputs']],
        reference=report['reference'], matrices_yx=matrices, metrics=metrics, edges=[],
        factor=recipe['processing'].get('registration_bin', 4), roi_xywh=recipe['processing']['registration_roi_xywh'],
        qualification='Automatically qualified coronal translations; no rotation fit or manual geometry review')
    review_path.write_text(json.dumps(review, indent=2)+'\n')
