"""Constrained post-subdivision pose recipe. No user-supplied Python or RNA paths."""
from protocol import Failure
from scene_contract import NAME, array, enum, integer, number, obj, validate


_AXIS = enum('X', 'Y', 'Z')
_INDEX = integer(0, 8_388_607)
_CONTROL = obj({'bone': NAME, 'axis': _AXIS, 'scale': number(-100, 100), 'weight': number(.0001, 100)})
_MANUAL = obj({'bone': NAME, 'axis': _AXIS, 'scale': number(.000001, 100)})
_LEVEL = obj({'level': integer(1, 4), 'indices': {**array(_INDEX, 1, 128), 'uniqueItems': True}})
_DIRECTION = obj({'anchors': {**array(_INDEX, 4, 4), 'uniqueItems': True},
                  'slope': number(-10, 10), 'distance_mm': number(.00001, 100)})
_FIELDS = {'layer': NAME, 'enabled': NAME, 'strength': NAME, 'armature': NAME,
           'controls': array(_CONTROL, 1, 5), 'threshold': number(.0001, 500),
           'span': number(.0001, 500), 'limit': number(1.00001, 5), 'fade': number(.00001, 2),
           'manual': _MANUAL, 'subdivision': NAME, 'group': NAME, 'min_weight': number(0, .999999),
           'levels': array(_LEVEL, 1, 4), 'direction': _DIRECTION,
           'signature': {'type': 'string', 'pattern': '^[0-9a-f]{64}$', 'minLength': 64, 'maxLength': 64}}
SPEC = obj(_FIELDS, [name for name in _FIELDS if name not in ('signature', 'manual')])


def normalize(spec):
    validate(spec, SPEC)
    def require(ok, message):
        if not ok:
            raise Failure('INVALID_REQUEST', 'Pose guard: '+message)
    channels = [(c['bone'], c['axis']) for c in spec['controls']]
    if 'manual' in spec:
        channels.append((spec['manual']['bone'], spec['manual']['axis']))
    require(len(set(channels)) == len(channels), 'duplicate control')
    require(all(abs(c['scale']) >= 1.e-6 for c in spec['controls']), 'invalid scale')
    require(spec['threshold'] + spec['span'] <= sum(c['weight'] for c in spec['controls']) + 1e-9,
            'full strength is unreachable')
    require(1 + spec['fade'] <= spec['limit'], 'fade overlaps calibrated range')
    require(len(set(level['level'] for level in spec['levels'])) == len(spec['levels']), 'duplicate level')
    require(len({spec['layer'], spec['enabled'], spec['strength']}) == 3, 'name collision')
    require(not any(spec[k].startswith('_') for k in ('enabled', 'strength')), 'reserved property')
    return spec
