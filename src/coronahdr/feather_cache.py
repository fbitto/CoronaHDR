"""Optional, content-addressed standard weights owned by the preparation."""
import hashlib
import json
import os
import shutil
from uuid import uuid4

import numpy as np
import scipy


def cache_path(preparation, frame, eligible, width, sigma, margin):
    weight = frame.auxiliary['soft_weight']
    parameters = [np.__version__, scipy.__version__, frame.metadata.get('source_sha256'),
                  weight.shape, weight.dtype.str, float(width), float(sigma), margin]
    digest = hashlib.sha256(json.dumps(parameters).encode())
    for array in (weight, eligible):
        for row in range(0, len(array), 256):
            digest.update(np.ascontiguousarray(array[row:row+256]))
    return preparation/'feather-cache-v1'/(digest.hexdigest()+'.npy')


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def lookup(path, shape):
    try:
        if path.with_suffix('.sha256').read_text() == checksum(path):
            data = np.load(path, mmap_mode='r', allow_pickle=False)
            if data.shape == shape and data.dtype == np.float32:
                return data
            data._mmap.close()
    except (OSError, ValueError, EOFError):
        pass
    return None


def publish(source, path):
    temporary = path.with_suffix('.'+uuid4().hex)
    sidecar = temporary.with_suffix(temporary.suffix+'.sha256')
    try:
        path.parent.mkdir(exist_ok=True)
        if shutil.disk_usage(path.parent).free < source.stat().st_size + (2 << 30):
            return False
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        sidecar.write_text(checksum(temporary))
        temporary.replace(path)
        sidecar.replace(path.with_suffix('.sha256'))
        return True
    except OSError:
        return False
    finally:
        for file in (temporary, sidecar):
            try:
                file.unlink(missing_ok=True)
            except OSError:
                pass
