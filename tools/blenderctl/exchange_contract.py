"""Validate local file descriptors with size bounds."""
from pathlib import Path
from protocol import Failure
from node_contract import FILE
from scene_contract import validate


def descriptor(d,max_bytes=256*1024*1024):
    validate(d,FILE);p=Path(d['file'])
    if not p.is_absolute():raise Failure('INVALID_REQUEST','Exchange inputs require absolute paths')
    if not p.is_file():raise Failure('NOT_FOUND','Input missing: '+str(p))
    if p.stat().st_size>max_bytes:raise Failure('UNSUPPORTED','Exchange input exceeds declared byte limit: '+str(max_bytes))
    return d
