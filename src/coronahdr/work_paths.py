"""Default work storage without depending on a particular checkout or drive."""
from pathlib import Path
import tempfile

JOB_DIRECTORY = 'CoronaHDR Jobs'
JOB_DIRECTORIES = (JOB_DIRECTORY, '.coronahdr-jobs')


def job_bases(location):
    """Include older hidden jobs without relocating their absolute paths."""
    for name in JOB_DIRECTORIES:
        base = Path(location)/name
        if not base.is_symlink() and not base.is_junction() and base.is_dir():
            yield base


def job_records(location):
    for base in job_bases(location):
        yield from base.glob('*/job.json')


def project_artifacts():
    return Path(__file__).resolve().parents[2]/'artifacts'


def default_work_directory(artifacts=None):
    artifacts = Path(artifacts) if artifacts is not None else project_artifacts()
    if artifacts.is_symlink() or artifacts.is_dir():
        return artifacts.absolute()
    directory = Path(tempfile.gettempdir())/'CoronaHDR-work'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def work_exclusion_root(artifacts=None):
    artifacts = Path(artifacts) if artifacts is not None else project_artifacts()
    if artifacts.is_symlink():
        return artifacts.resolve().parent
    return default_work_directory(artifacts).resolve()
