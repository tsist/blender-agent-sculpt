"""Hold each declared input until the process and its verifier finish."""
from pathlib import Path
from protocol import Failure
from filesystem import FileGuard
from exchange_contract import descriptor


def protect(d,stack,checkpoint=lambda:None,max_bytes=256*1024*1024):
    descriptor(d,max_bytes)
    guard=stack.enter_context(FileGuard(d['file']))
    if Path(d['file']).stat().st_size>max_bytes:raise Failure('UNSUPPORTED','Review input exceeds bounded size')
    actual=guard.sha256(checkpoint)
    if actual!=d['expected_sha256']:raise Failure('CONFLICT','Reviewed file content changed: '+d['file'])
    return guard
