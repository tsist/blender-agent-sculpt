"""Local file descriptors."""
from scene_contract import obj
SHA={'type':'string','pattern':'^[0-9a-f]{64}$'}
TEXT={'type':'string','minLength':1,'maxLength':1024}
FILE=obj({'file':TEXT,'expected_sha256':SHA})
