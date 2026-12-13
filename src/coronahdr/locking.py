import os

if os.name == 'nt':
    import msvcrt

    def lock_job(stream):
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError as exc:
            raise BlockingIOError(str(exc)) from exc
else:
    import fcntl

    def lock_job(stream):
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
