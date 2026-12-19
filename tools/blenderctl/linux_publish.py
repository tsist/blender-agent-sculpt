# SPDX-License-Identifier: GPL-3.0-or-later
"""Publish a verified Linux candidate from an owned inode, without replacement."""
import errno
import hashlib
import os
import stat

from protocol import Failure


def identity(info):
    return info.st_dev, info.st_ino


def publish(job, pending, expected, checkpoint):
    """Copy the leased Blender candidate to an unnamed inode in the private job.

    Link that exact descriptor into the new output name only after checking the
    copied bytes. O_TMPFILE and proc-fd linking are required; no named staging
    fallback is allowed. Keep the cold-checked source for diagnostic comparison.
    """
    name = "batch-candidate.blend"
    temp = None
    job_fd = os.open(job, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        original = os.fstat(job_fd)
        if original.st_uid != os.getuid() or stat.S_IMODE(original.st_mode) != 0o700:
            raise Failure("CONFLICT", "Linux publication needs a private, owned job directory (0700)")

        def confirm_job():
            checkpoint()
            if identity(os.stat(job, follow_symlinks=False)) != identity(original):
                raise Failure("CONFLICT", "Linux output directory changed")

        confirm_job()
        try:
            temp = os.open(".", os.O_TMPFILE | os.O_RDWR | os.O_CLOEXEC, 0o600, dir_fd=job_fd)
        except AttributeError as exc:
            raise Failure("UNSUPPORTED", "The Python host must support O_TMPFILE") from exc
        except OSError as exc:
            if exc.errno in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL, errno.EISDIR):
                raise Failure("UNSUPPORTED", f"The job filesystem must support O_TMPFILE: {exc}") from exc
            raise
        with os.fdopen(os.dup(temp), "wb") as output:
            for chunk in pending.chunks(confirm_job):
                output.write(chunk)
            output.flush()
            os.fsync(temp)

        actual = hashlib.sha256()
        offset = 0
        while True:
            confirm_job()
            chunk = os.pread(temp, 1024 * 1024, offset)
            if not chunk:
                break
            actual.update(chunk)
            offset += len(chunk)
        if not offset or offset != pending.size or actual.hexdigest() != expected:
            raise Failure("CONFLICT", "Staged output differs from the independently reopened candidate")

        confirm_job()
        pending.check()
        try:
            os.link(f"/proc/self/fd/{temp}", name, dst_dir_fd=job_fd, follow_symlinks=True)
        except FileExistsError as exc:
            raise Failure("CONFLICT", "Batch candidate already exists; refusing replacement") from exc
        except OSError as exc:
            if exc.errno in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EXDEV, errno.ENOENT, errno.EPERM):
                raise Failure("UNSUPPORTED", "The job filesystem must support publishing the owned proc-fd inode") from exc
            raise
        published_identity = identity(os.fstat(temp))
        try:
            os.fsync(job_fd)
            confirm_job()
            pending.check()
            if identity(os.stat(name, dir_fd=job_fd, follow_symlinks=False)) != published_identity:
                raise Failure("CONFLICT", "Published batch candidate was replaced")
        except BaseException:
            # Only retract the file created by this job, never an existing name.
            try:
                if identity(os.stat(name, dir_fd=job_fd, follow_symlinks=False)) == published_identity:
                    os.unlink(name, dir_fd=job_fd)
                    os.fsync(job_fd)
            except FileNotFoundError:
                pass
            raise
    finally:
        if temp is not None:
            os.close(temp)
        os.close(job_fd)
