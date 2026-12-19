"""Isolated desktop jobs; publish completed products without replacing destinations."""
import json
import os
from pathlib import Path
import sys
from coronahdr.locking import lock_job
import shutil
import hashlib
import signal
import time
from uuid import uuid4
from datetime import datetime, timezone

from .aesthetic_pipeline import select_frames
from .work_paths import JOB_DIRECTORY, job_records


def output_path(destination, *, allow_existing_products=False):
    if not str(destination).strip():
        raise ValueError('Choose an output folder')
    destination = Path(destination).absolute()
    if not destination.parent.is_dir():
        raise ValueError('Choose an existing parent folder for the output')
    if destination.is_dir():
        for name in (() if allow_existing_products else ('master.tiff', 'master.fits', 'report.json')):
            if (destination/name).exists() or (destination/name).is_symlink():
                raise ValueError(f'Output already contains {name}; existing files are never replaced')
        return destination.resolve()
    if destination.exists() or destination.is_symlink():
        raise ValueError('Choose an output directory; existing files are never replaced')
    return destination


def job_directories(destination, temporary, *, results_in_temporary=False):
    if temporary is not None and not str(temporary).strip():
        raise ValueError('Choose an existing temporary files folder')
    temporary = Path(temporary).resolve() if temporary else destination.parent.resolve()
    if not temporary.is_dir():
        raise ValueError('Choose an existing temporary files folder')
    base = temporary/JOB_DIRECTORY
    result_base = base if results_in_temporary else destination.parent/JOB_DIRECTORY
    if any(p.is_symlink() or p.is_junction() for p in (base, result_base)):
        raise ValueError('Choose a storage location without a linked CoronaHDR Jobs folder')
    if results_in_temporary and base.is_relative_to(destination.resolve()):
        raise ValueError('Choose a temporary files folder outside the output folder')
    identifier = uuid4().hex
    root = base/identifier
    result = result_base/identifier/'result'
    root.mkdir(parents=True)
    result.parent.mkdir(parents=True, exist_ok=True)
    return root, result


def create_recipe_job(recipe, base, destination, temporary=None):
    """Freeze an explicitly reviewed recipe; resolve paths before moving its base."""
    recipe = json.loads(json.dumps(recipe, allow_nan=False))
    base, destination = Path(base).resolve(), output_path(destination)
    frames = recipe.get('frames')
    if not isinstance(frames, list) or not frames:
        raise ValueError('Import at least one light frame')
    reference = recipe.get('reference')
    if reference is not None and (type(reference) is not int or not 0 <= reference < len(frames)):
        raise ValueError('Reference must be null (automatic) or a valid zero-based light index')
    if reference is None:
        recipe.pop('reference', None)
    calibration = recipe.get('calibration', {})
    if not isinstance(calibration, dict) or set(calibration)-{'bias', 'dark', 'flat', 'dark_flat'}:
        raise ValueError('Calibration roles must be bias, dark, flat or dark_flat')
    for entries in [frames, *calibration.values()]:
        if not isinstance(entries, list):
            raise ValueError('Each calibration role must contain a list of files')
        for item in entries:
            if not isinstance(item, dict) or not isinstance(item.get('path'), str):
                raise ValueError('Each input requires a file path')
            path = (base/item['path']).resolve()
            if not path.is_file():
                raise ValueError(f'Input file does not exist: {path}')
            if not isinstance(item.get('overrides', {}), dict):
                raise ValueError(f'Metadata overrides must be an object: {path}')
            item['path'] = str(path)
    if recipe.get('method', 'weighted') != 'weighted':
        raise ValueError('New import uses weighted HDR; aesthetic HDR requires prepared data and reviewed geometry')
    options = recipe.setdefault('processing', {})
    if not isinstance(options, dict):
        raise ValueError('Processing settings must be an object')
    options['mode'] = 'disk'
    for key in ('cache_from', 'rigid_review', 'registration_review'):
        if options.get(key):
            options[key] = str((base/options[key]).resolve())
    root, result = job_directories(destination, temporary)
    options['work_directory'] = str(root/'work')
    recipe_path = root/'recipe.json'
    recipe_path.write_text(json.dumps(recipe, indent=2)+'\n')
    job = dict(created_at=datetime.now(timezone.utc).isoformat(), destination=str(destination), result=str(result), method='weighted',
               arguments=['run', str(recipe_path), '--output', str(result)], status='ready')
    path = root/'job.json'
    path.write_text(json.dumps(job, indent=2)+'\n')
    return path, job


def output_base_name(value):
    if not isinstance(value, str):
        raise ValueError('Output base name must be text')
    value = value.strip()
    if os.name == 'nt' and any(c in value for c in '<>"|?*'):
        raise ValueError('Output base name contains invalid Windows filename characters')
    if (len(value) > 150 or len(value.encode('utf-8')) > 200 or value in ('.', '..') or any(c in value for c in '/\\:')
            or any(ord(c) < 32 for c in value)):
        raise ValueError('Output base name must be a single file name without path separators')
    return value


def named_masters(source, destination, base, mode):
    """Keep the engine's master files and add user-named files without replacing anything."""
    base = output_base_name(base)
    if not base or mode not in ('aesthetic', 'scientific'):
        raise ValueError('A valid output base name and HDR mode are required')
    names = []
    for extension in ('fits', 'tiff'):
        original = Path(source)/f'master.{extension}'
        target = Path(destination)/f'{base}_{mode}.{extension}'
        if not original.is_file():
            raise ValueError(f'Missing output master: {original}')
        try:
            os.link(original, target)
        except FileExistsError:
            raise
        except OSError:
            with original.open('rb') as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst, length=1024*1024)
        names.append(target.name)
    return names


class OutputNameConflict(ValueError):
    pass


def final_output_names(mode, base, output_format='both', highlights=False):
    if mode not in ('scientific', 'aesthetic', 'both'):
        raise ValueError('HDR mode must be aesthetic, scientific, or both')
    modes = ('scientific', 'aesthetic') if mode == 'both' else (mode,)
    if output_format not in ('fits', 'tiff', 'both'):
        raise ValueError('Output format must be FITS, TIFF, or both')
    extensions = ('fits', 'tiff') if output_format == 'both' else (output_format,)
    base = output_base_name(base or 'CoronaHDR')
    names = {f'{base}_{item}.{ext}': (f'{item}/master.{ext}' if mode == 'both' else f'master.{ext}')
            for item in modes for ext in extensions}
    if highlights and 'aesthetic' in modes:
        prefix = 'aesthetic/' if mode == 'both' else ''
        names[f'{base}_aesthetic_highlights_sources.csv'] = f'{prefix}highlights_sources.csv'
        for ext in extensions:
            for product in ('highlights', 'highlights_mask'):
                names[f'{base}_aesthetic_{product}.{ext}'] = f'{prefix}{product}.{ext}'
    return names


def final_log_name(base, mode):
    if mode not in ('scientific', 'aesthetic', 'both'):
        raise ValueError('HDR mode must be aesthetic, scientific, or both')
    return f'{output_base_name(base or "CoronaHDR")}_{mode}.log'


def validate_folder_targets(destination, mode, base, *, standalone=False, output_format='both', check_settings=True, highlights=False):
    if not destination.is_dir():
        return
    if standalone:
        names = (*final_output_names(mode, base, output_format, highlights), final_log_name(base, mode))
        if check_settings:
            names += tuple(f'{output_base_name(base or "CoronaHDR")}_{suffix}'
                           for suffix in ('settings.json','alignment.csv','alignment.html'))
        for name in names:
            target = destination/name
            if target.exists() or target.is_symlink():
                raise OutputNameConflict(f'Output already contains {name}. Choose a different base name.')
        return
    modes = ('scientific', 'aesthetic') if mode == 'both' else (mode,)
    base = output_base_name(base or ('CoronaHDR' if mode == 'both' else ''))
    names = list(modes) if mode == 'both' else []
    if base:
        names += [f'{base}_{item}.{ext}' for item in modes for ext in ('fits', 'tiff')]
    for name in names:
        target = destination/name
        if target.exists() or target.is_symlink():
            raise ValueError(f'Output already contains {name}; existing files are never replaced')


def validate_raw_folders(folders):
    from .raw import FOLDER_RAW_EXTENSIONS
    supported = {suffix for extensions in FOLDER_RAW_EXTENSIONS.values() for suffix in extensions}
    for role, folder in folders.items():
        if not folder:
            continue
        for item in Path(folder).iterdir():
            if not item.is_symlink() and item.is_file():
                if item.name == '.DS_Store' or item.suffix.lower() in supported:
                    continue
            label = 'Lights' if role == 'light' else role.replace('_', ' ').title()
            raise ValueError(f'Processing cannot start. {label} contains “{item.name}”. '
                             'Choose a folder containing only original RAW images and no subfolders.')


def create_folder_job(folders, *, mode='aesthetic', bias_fallback=False, save_intermediates=(), detect_hot_pixels=False, lunar_margin=0, temporary=None, destination=None, base_name='', alignment='conservative', output_format='both', rotation_passes=2, highlight_recovery=False, pick_reference=False):
    from .lunar import validate_margin
    from .work_paths import default_work_directory, work_exclusion_root
    validate_margin(lunar_margin)
    from .folder_import import ROLES, discover
    from .raw import FOLDER_RAW_EXTENSIONS
    artifacts = Path(__file__).resolve().parents[2]/'artifacts'
    if not folders.get('light'):
        raise ValueError('Select the lights folder')
    destination = output_path(destination if destination is not None else Path(folders['light']).absolute().parent/'HDR_output',
                              allow_existing_products=True)
    if mode not in ('aesthetic', 'scientific', 'both'):
        raise ValueError('HDR mode must be aesthetic, scientific, or both')
    if type(highlight_recovery) is not bool or (highlight_recovery and mode == 'scientific'):
        raise ValueError('Prominence highlight recovery requires aesthetic output')
    if type(rotation_passes) is not int or rotation_passes not in (1, 2, 3):
        raise ValueError('Choose one, two or three rotation passes')
    if alignment not in ('conservative', 'ael_visual'):
        raise ValueError('Unknown alignment choice')
    if alignment == 'ael_visual' and mode == 'scientific':
        raise ValueError('AEL-style visual alignment is available only for aesthetic output; choose conservative alignment for scientific output')
    base_name = output_base_name(base_name)
    final_output_names(mode, base_name, output_format)
    validate_folder_targets(destination, mode, base_name, standalone=True, output_format=output_format, highlights=highlight_recovery)
    if isinstance(save_intermediates, str) or set(save_intermediates)-{'calibrated', 'debayered', 'registered'}:
        raise ValueError('Unknown intermediate image stage')
    if type(bias_fallback) is not bool:
        raise ValueError('Bias fallback must be an explicit boolean')
    if type(detect_hot_pixels) is not bool:
        raise ValueError('Hot-pixel detection must be an explicit boolean')
    if bias_fallback and not any(folders.get(role) for role in ('bias', 'dark', 'dark_flat')):
        raise ValueError('Bias fallback requires a folder containing validated bias frames')
    for role, folder in folders.items():
        if role not in ROLES or (folder and not Path(folder).is_dir()):
            raise ValueError(f'Invalid {role} folder: {folder}')
    validate_raw_folders(folders)
    raw_files = discover(folders['light'], work_exclusion_root(artifacts))
    extensions = {p.suffix.lower() for p in raw_files}
    family = next((name for name, suffixes in FOLDER_RAW_EXTENSIONS.items()
                   if extensions and extensions.issubset(suffixes)), None)
    if family is None:
        raise ValueError('Automatic folder preparation requires a single Canon, Nikon or Sony RAW acquisition')
    root, result = job_directories(destination, temporary if temporary is not None else default_work_directory(artifacts),
                                   results_in_temporary=True)
    job = dict(created_at=datetime.now(timezone.utc).isoformat(), folders={role: str(Path(folder).resolve()) for role, folder in folders.items() if folder},
               profile_source=None, profile_review=None, camera_family=family, pick_reference=pick_reference,
               work=str(root), destination=str(destination), result=str(result),
               status='ready', kind='folders', hdr_mode=mode, bias_fallback=bias_fallback,
               save_intermediates=list(dict.fromkeys(save_intermediates)), detect_hot_pixels=detect_hot_pixels,
               lunar_margin_px=lunar_margin, output_base_name=base_name, alignment=alignment, rotation_passes=rotation_passes, highlight_recovery=highlight_recovery,
               publication='standalone_final_files_v1', output_format=output_format)
    # Only reuse a detector checkpoint. Geometry, crops and selections belong
    # to the old run. The worker verifies every original before offering reuse.
    for saved_path, saved in unfinished_jobs(root.parent.parent, include_completed=True):
        if saved.get('folders') != job['folders'] or saved.get('status') != 'completed' or saved.get('reference_cache'):
            continue
        cache = saved_path.parent/'acquisition'/'prepared'/'preparation'
        if (cache/'report.json').is_file():
            job['reference_cache'] = str(cache)
            break
    path = root/'job.json'
    settings_path = destination/f'{base_name or "CoronaHDR"}_settings.json'
    settings = dict(format='coronahdr-folder-settings', version=1, folders=job['folders'], settings=dict(
        mode=mode, bias_fallback=bias_fallback, save_intermediates=job['save_intermediates'],
        detect_hot_pixels=detect_hot_pixels, lunar_margin=lunar_margin, temporary=str(root.parent.parent),
        destination=str(destination), base_name=base_name, alignment=alignment, rotation_passes=rotation_passes, highlight_recovery=highlight_recovery, output_format=output_format))
    created_settings = False
    try:
        destination.mkdir(exist_ok=True)
        with settings_path.open('x', encoding='utf-8') as stream:
            created_settings = True
            json.dump(settings, stream, indent=2)
            stream.write('\n')
        job['settings_path'] = str(settings_path)
        path.write_text(json.dumps(job, indent=2)+'\n')
    except FileExistsError:
        shutil.rmtree(root)
        raise OutputNameConflict(f'Output already contains {settings_path.name}. Choose a different base name.') from None
    except BaseException:
        if created_settings:
            settings_path.unlink(missing_ok=True)
        shutil.rmtree(root)
        raise
    return path, job


def create_job(source, review, destination, indices, method, lunar_margin=0, temporary=None):
    from .lunar import validate_margin
    validate_margin(lunar_margin)
    source, review = Path(source).resolve(), Path(review).resolve()
    destination = output_path(destination)
    if method not in ('aesthetic', 'weighted'):
        raise ValueError('Unsupported desktop HDR method')
    report = json.loads((source/'report.json').read_text())
    geometry = json.loads(review.read_text())
    if geometry['input_source_sha256'] != [i['metadata']['source_sha256'] for i in report['inputs']]:
        raise ValueError('Geometry review does not match this prepared run')
    reference = report.get('reference', report['recipe'].get('reference'))
    selected = select_frames(len(report['inputs']), reference, geometry['matrices_yx'], indices)
    root, result = job_directories(destination, temporary)
    if method == 'aesthetic':
        arguments = ['aesthetic', str(source), '--geometry-review', str(review), '--output', str(result),
                     '--indices', *map(str, selected)]
        if lunar_margin is not None:
            arguments += ['--lunar-margin', str(lunar_margin)]
        arguments += ['--work-directory', str(root/'work')]
    else:
        recipe = dict(report['recipe'], method='weighted')
        recipe['reference'] = reference
        recipe['processing'] = dict(recipe.get('processing', {}), mode='disk', cache_from=str(source),
                                    rigid_review=str(review), include_indices=selected, rejection_policy='exclude',
                                    work_directory=str(root/'work'))
        if lunar_margin is not None:
            recipe['processing']['lunar_margin_px'] = lunar_margin
        recipe_path = root/'recipe.json'
        recipe_path.write_text(json.dumps(recipe, indent=2)+'\n')
        arguments = ['run', str(recipe_path), '--output', str(result)]
    job = dict(created_at=datetime.now(timezone.utc).isoformat(), source=str(source), review=str(review), destination=str(destination), result=str(result),
               indices=selected, method=method, arguments=arguments, status='ready')
    path = root/'job.json'
    path.write_text(json.dumps(job, indent=2)+'\n')
    return path, job


def set_job_status(path, status, message=''):
    path = Path(path)
    job = json.loads(path.read_text())
    job.update(status=status, message=message)
    temporary = path.with_suffix('.new')
    temporary.write_text(json.dumps(job, indent=2)+'\n')
    temporary.replace(path)


def unfinished_jobs(temporary, *, include_completed=False):
    """Inspect only job records, never recursively scan original image folders."""
    if not temporary or not str(temporary).strip():
        return []
    found = []
    for path in job_records(temporary):
        try:
            job = json.loads(path.read_text())
            if (job.get('kind') != 'folders' or job.get('status') == 'resumed' or
                    (not include_completed and (job.get('status') == 'completed' or is_published(job)))):
                continue
            with path.with_suffix('.lock').open('a') as lock:
                lock_job(lock)
            found.append((path, job))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(found, key=lambda item: item[0].stat().st_mtime, reverse=True)


def resume_folder_job(path, *, destination=None, base_name=None):
    """Retain all previous files; unfinished stages write to a fresh attempt."""
    path = Path(path).resolve()
    job = json.loads(path.read_text())
    completed = job.get('status') == 'completed' or is_published(job)
    if job.get('kind') != 'folders' or job.get('status') == 'resumed' or (completed and destination is None):
        raise ValueError('Select an unfinished folder job')
    with path.with_suffix('.lock').open('a') as lock:
        try:
            lock_job(lock)
        except BlockingIOError:
            raise ValueError('This job is still processing') from None
        standalone = job.get('publication') == 'standalone_final_files_v1'
        validate_raw_folders(job['folders'])
        destination = output_path(job['destination'] if destination is None else destination,
                                  allow_existing_products=standalone)
        base = output_base_name(job.get('output_base_name', '') if base_name is None else base_name)
        settings_path = destination/f'{base or "CoronaHDR"}_settings.json'
        existing_settings = job.get('settings_path') == str(settings_path)
        validate_folder_targets(destination, job.get('hdr_mode', 'aesthetic'), base, standalone=standalone,
                                output_format=job.get('output_format', 'both'), check_settings=not existing_settings,
                                highlights=job.get('highlight_recovery', False))
        root, result = job_directories(destination, path.parent.parent.parent, results_in_temporary=standalone)
        # Keep the earliest incomplete acquisition reachable over repeated retries.
        acquisition = path.parent/'acquisition'
        if (acquisition/'prepared/preparation/report.json').is_file() or (acquisition/'prepared/report.json').is_file():
            job['resume_acquisition'] = str(acquisition)
        else:
            job['resume_acquisition'] = job.get('resume_acquisition', str(acquisition))
        job.update(created_at=datetime.now(timezone.utc).isoformat(), result=str(result), work=str(root), status='ready', resumed_from=str(path),
                   previous_result=job['result'], destination=str(destination), output_base_name=base)
        job.pop('published_files', None)
        if completed and not standalone:
            job.pop('previous_result', None)
        if standalone and job.get('settings_path') and not existing_settings:
            old_settings = Path(job['settings_path'])
            settings = json.loads(old_settings.read_text())
            settings['settings'].update(destination=str(destination), base_name=base,
                                        temporary=str(path.parent.parent.parent))
            destination.mkdir(exist_ok=True)
            try:
                with settings_path.open('x', encoding='utf-8') as stream:
                    json.dump(settings, stream, indent=2)
                    stream.write('\n')
            except FileExistsError:
                shutil.rmtree(root)
                raise OutputNameConflict(f'Output already contains {settings_path.name}. Choose a different base name.') from None
            job['settings_path'] = str(settings_path)
        new_path = root/'job.json'
        new_path.write_text(json.dumps(job, indent=2)+'\n')
        if not completed:
            set_job_status(path, 'resumed', f'Continued in {new_path}')
    return new_path, job


def required_result_files(job):
    required = (('report.json', 'scientific/master.tiff', 'scientific/master.fits',
                 'scientific/report.json', 'aesthetic/master.tiff', 'aesthetic/master.fits',
                 'aesthetic/report.json') if job.get('hdr_mode') == 'both' else
                ('master.tiff', 'master.fits', 'report.json'))
    if job.get('publication') == 'standalone_final_files_v1':
        return required
    if job.get('hdr_mode') == 'both':
        base = output_base_name(job.get('output_base_name') or 'CoronaHDR')
        required += tuple(f'{base}_{mode}.{ext}' for mode in ('scientific', 'aesthetic') for ext in ('fits', 'tiff'))
    elif job.get('output_base_name'):
        base = output_base_name(job['output_base_name'])
        required += tuple(f'{base}_{job["hdr_mode"]}.{ext}' for ext in ('fits', 'tiff'))
    return required


def is_published(job):
    destination, result = Path(job['destination']), Path(job['result'])
    if job.get('publication') in ('standalone_final_files_v1', 'copied_results_v1'):
        recorded = job.get('published_files', {})
        expected = final_output_names(job.get('hdr_mode', 'aesthetic'), job.get('output_base_name', ''), job.get('output_format', 'both'),
                                      highlights=bool(job.get('highlight_pixels')))
        if job['publication'] == 'copied_results_v1':
            if not set(required_result_files(job)).issubset(recorded):
                return False
        elif set(recorded) != set(expected):
            return False
        for name, digest in recorded.items():
            target = destination/name
            if (target.is_symlink() or not target.is_file()
                    or not target.resolve().is_relative_to(destination.resolve())):
                return False
            with target.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    return False
        return True
    required = required_result_files(job)
    if not all((result/name).is_file() for name in required):
        return False
    return all((destination/entry.name).resolve() == entry.resolve() for entry in result.iterdir())


def publish_job(path):
    path = Path(path)
    job = json.loads(path.read_text())
    result, destination = Path(job['result']), Path(job['destination'])
    for filename in required_result_files(job):
        if not (result/filename).is_file():
            raise ValueError(f'Incomplete job: missing {filename}')
    json.loads((result/'report.json').read_text())
    if job.get('publication') == 'standalone_final_files_v1':
        return publish_final_files(path, job)
    if os.name == 'nt':
        if destination.is_symlink() or destination.is_junction() or destination.resolve().is_relative_to(result.resolve()):
            raise ValueError('Unsafe publication destination')
        files = {}
        for entry in result.rglob('*'):
            if entry.is_symlink() or entry.is_junction():
                raise ValueError(f'Linked result cannot be published: {entry}')
            if entry.is_file():
                name = entry.relative_to(result).as_posix()
                files[name] = name
        job['publication'] = 'copied_results_v1'
        return publish_final_files(path, job, files)
    if destination.is_dir() and not destination.is_symlink():
        entries = list(result.iterdir())
        for entry in entries:
            target = destination/entry.name
            if target.exists() or target.is_symlink():
                raise FileExistsError(f'Existing output is never replaced: {target}')
        published = []
        try:
            for entry in entries:
                target = destination/entry.name
                target.symlink_to(os.path.relpath(entry, destination), target_is_directory=entry.is_dir())
                published.append((target, entry))
        except BaseException:
            # Roll back only links created by this publication, preserving other files.
            for target, entry in reversed(published):
                if target.is_symlink() and target.resolve() == entry.resolve():
                    target.unlink()
            raise
    else:
        destination.symlink_to(os.path.relpath(result, destination.parent), target_is_directory=True)
    set_job_status(path, 'completed')


class _TransferReader:
    """Hash the bytes as they pass through the copy or verification loop."""
    def __init__(self, stream, action):
        self.stream = stream
        self.action = action
        self.hash = hashlib.sha256()
        self.size = os.fstat(stream.fileno()).st_size
        self.count = 0
        self.next_update = 0.

    def read(self, length):
        block = self.stream.read(length)
        self.hash.update(block)
        self.count += len(block)
        if os.environ.get('CORONAHDR_INTERACTIVE') == '1' and time.monotonic() >= self.next_update:
            print(f'CORONAHDR_STORAGE {self.action} {self.count} {self.size}', flush=True)
            self.next_update = time.monotonic()+1
        return block


def publish_final_files(path, job, files=None):
    """Copy only final images; never overwrite or depend on the temporary drive."""
    result, destination = Path(job['result']), Path(job['destination'])
    mode, base = job.get('hdr_mode', 'aesthetic'), job.get('output_base_name', '')
    output_format = job.get('output_format', 'both')
    if files is None:
        files = final_output_names(mode, base, output_format, highlights=bool(job.get('highlight_pixels')))
        validate_folder_targets(destination, mode, base, standalone=True, output_format=output_format, check_settings=False,
                                highlights=bool(job.get('highlight_pixels')))
    else:
        for name in files:
            target = destination/Path(name).parts[0]
            if target.exists() or target.is_symlink():
                raise FileExistsError(f'Existing output is never replaced: {target}')
    required = sum((result/relative).stat().st_size for relative in files.values())
    location = destination if destination.is_dir() else destination.parent
    if required > shutil.disk_usage(location).free:
        raise OSError('Not enough free space in the output location for the selected final files')
    destination.mkdir(exist_ok=True)
    created, digests, directories = [], {}, []
    previous = signal.getsignal(signal.SIGTERM)

    def cancelled(signum, frame):
        raise InterruptedError('Publication cancelled')

    signal.signal(signal.SIGTERM, cancelled)
    try:
        for name, relative in files.items():
            source, target = result/relative, destination/name
            try:
                if target.parent != destination:
                    for parent in reversed(target.parents):
                        if parent != destination and parent.is_relative_to(destination) and parent not in directories:
                            parent.mkdir()
                            directories.append(parent)
                # Windows rename is exclusive. Keep incomplete copies out of final filenames.
                staging = target.with_name(f'.{uuid4().hex}.tmp') if os.name == 'nt' else target
                with source.open('rb') as src, staging.open('xb') as dst:
                    stat = os.fstat(dst.fileno())
                    created.append((staging, stat.st_dev, stat.st_ino))
                    original = os.fstat(src.fileno())
                    reader = _TransferReader(src, 'Saving')
                    shutil.copyfileobj(reader, dst, length=1024*1024)
            except FileExistsError:
                raise OutputNameConflict(f'Output already contains {name}. Choose a different base name.') from None
            with staging.open('rb') as dst:
                verification = _TransferReader(dst, 'Verifying')
                while verification.read(1024*1024):
                    pass
                digest = reader.hash.hexdigest()
                current = source.stat()
                if (reader.count != original.st_size or verification.hash.hexdigest() != digest
                        or not os.path.samestat(original, current)
                        or (current.st_size, current.st_mtime_ns) != (original.st_size, original.st_mtime_ns)):
                    raise OSError(f'Copied output failed verification: {name}')
            digests[name] = digest
        if os.name == 'nt':
            for index, name in enumerate(files):
                staging, device, inode = created[index]
                target = destination/name
                try:
                    staging.rename(target)
                except FileExistsError:
                    raise OutputNameConflict(f'Output already contains {name}. Choose a different base name.') from None
                created[index] = (target, device, inode)
        settings_path = Path(job['settings_path']) if job.get('settings_path') else None
        if job.get('publication') == 'standalone_final_files_v1' or settings_path:
            job['eip_status'] = {name: 'Image only' for name in files}
        if settings_path and settings_path.is_file():
            from .exchange import make_context, settings_text
            settings = json.loads(settings_path.read_text(encoding='utf-8'))
            records = settings.setdefault('filter_data', {})
            for name in files:
                records.pop(name, None)
            cache = {}
            for name, relative in files.items():
                source = result/relative
                if source.stem in ('highlights_mask','highlights_sources'):
                    continue
                try:
                    if source.parent not in cache:
                        cache[source.parent] = make_context(source)
                    saved = cache[source.parent]
                    records[name] = dict(sha256=digests[name], context=saved)
                    limb = saved['limb']
                    if 'swept_bits' not in limb or 'warning' in limb or saved['margin'] is None:
                        status = 'Partial metadata'
                    else:
                        status = f"EIP ready ({limb['swept_pixels']} moving-limb pixels)"
                    job['eip_status'][name] = status
                except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                    job['eip_status'][name] = f'Image only ({error})'
                    print(f'WARNING: Could not preserve filter coverage for {name}: {error}', flush=True)
            if records:
                try:
                    payload = settings_text(settings)
                except ValueError:
                    # Preserve the linear images and the legacy geometry on very large jobs.
                    for name in files:
                        if name in records:
                            records[name]['context'].pop('limb', None)
                            job['eip_status'][name] = 'Partial metadata (export separately for moving-limb data)'
                    try:
                        payload = settings_text(settings)
                    except ValueError:
                        for name in files:
                            records.pop(name, None)
                            job['eip_status'][name] = 'Image only (EIP settings exceed 64 MiB)'
                        payload = settings_text(settings)
                temp_settings = settings_path.with_name(f'.{settings_path.name}.{uuid4().hex}.tmp')
                try:
                    with temp_settings.open('x', encoding='utf-8', newline='\n') as stream:
                        stream.write(payload)
                    if temp_settings.read_text(encoding='utf-8') != payload:
                        raise OSError('Failed to verify EIP settings')
                    temp_settings.replace(settings_path)
                finally:
                    temp_settings.unlink(missing_ok=True)
        job.update(status='completed', published_files=digests)
        temporary = Path(path).with_suffix('.new')
        temporary.write_text(json.dumps(job, indent=2)+'\n')
        temporary.replace(path)
    except BaseException:
        for target, device, inode in reversed(created):
            try:
                stat = target.stat(follow_symlinks=False)
                if (stat.st_dev, stat.st_ino) == (device, inode):
                    target.unlink()
            except FileNotFoundError:
                pass
        for directory in reversed(directories):
            try:
                directory.rmdir()
            except OSError:
                pass
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)


def save_completed_log(job_path, job):
    """Save the complete drained worker log without replacing existing files."""
    source = Path(job_path).parent/'process.log'
    mode = job.get('hdr_mode') or ('scientific' if job.get('method') == 'weighted' else 'aesthetic')
    target = Path(job['destination'])/final_log_name(job.get('output_base_name', ''), mode)
    created = None
    try:
        with source.open('rb') as src, target.open('xb') as dst:
            stat = os.fstat(dst.fileno())
            created = (stat.st_dev, stat.st_ino)
            shutil.copyfileobj(src, dst, length=1024*1024)
        with source.open('rb') as src, target.open('rb') as dst:
            if hashlib.file_digest(src, 'sha256').hexdigest() != hashlib.file_digest(dst, 'sha256').hexdigest():
                raise OSError('Copied job log failed verification')
    except BaseException:
        if created is not None:
            try:
                stat = target.stat(follow_symlinks=False)
                if (stat.st_dev, stat.st_ino) == created:
                    target.unlink()
            except FileNotFoundError:
                pass
        raise
    return target


def _watch_cancel(marker):
    import _thread
    import time
    while not marker.exists():
        time.sleep(.1)
    _thread.interrupt_main()


def main():
    if sys.version_info[:3] != (3, 14, 8):
        raise SystemExit('Desktop jobs require Python 3.14.8')
    path = Path(sys.argv[1])
    lock = path.with_suffix('.lock').open('a')
    try:
        lock_job(lock)
    except BlockingIOError:
        raise SystemExit('This job is already processing') from None
    job = json.loads(path.read_text())
    print(f'CORONAHDR_WORKER_PID {os.getpid()}', flush=True)
    if os.name == 'nt':
        from threading import Thread
        Thread(target=_watch_cancel, args=(path.with_suffix('.cancel'),), daemon=True).start()
    import time
    started = time.monotonic()
    os.environ['CORONAHDR_ALIGNMENT_DIR'] = str(path.parent/'alignment')
    from .profiling import profile
    from .performance import preset
    settings = {key: job[key] for key in ('camera_family', 'hdr_mode', 'alignment', 'rotation_passes',
                'detect_hot_pixels', 'highlight_recovery', 'lunar_margin_px', 'output_format') if key in job}
    settings['performance'] = preset()
    print(f'PERFORMANCE preset={preset()}', flush=True)
    with profile(path.parent, settings=settings):
        _run_job(path, job, started)


def _run_job(path, job, started):
    import time
    import cv2
    cv2.setNumThreads(1)
    set_job_status(path, 'running')
    try:
        from .folder_import import progress_stage
        if job.get('kind') == 'folders':
            from .folder_import import run_folders
            progress_stage('prepare')
            run_folders(path)
        else:
            progress_stage('build')
            from .cli import main as cli_main
            sys.argv = ['coronahdr', *job['arguments']]
            cli_main()
        from .performance import stage
        progress_stage('publish')
        with stage('publication'):
            publish_job(path)
        try:
            from .alignment_report import write_reports
            write_reports(path, time.monotonic()-started)
        except Exception as error:
            print(f'WARNING: Master saved. Alignment report unavailable: {error}', flush=True)
    except BaseException as error:
        if json.loads(path.read_text())['status'] != 'completed':
            status = 'cancelled' if isinstance(error, KeyboardInterrupt) else 'failed'
            set_job_status(path, status, str(error))
        raise


if __name__ == '__main__':
    main()
