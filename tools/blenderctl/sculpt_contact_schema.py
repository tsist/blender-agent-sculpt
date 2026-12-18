"""Strict contact replay contract. Call normalize after embedding SPEC in another schema."""
from protocol import Failure
from scene_contract import BOOL, NAME, array, enum, integer, number, obj, validate


def _mapping(item, limit, minimum=1):
    return {'type': 'object', 'propertyNames': NAME, 'additionalProperties': item,
            'minProperties': minimum, 'maxProperties': limit}


def _unique(item, low, high):
    return {**array(item, low, high), 'uniqueItems': True}


_AXIS = enum('X', 'Y', 'Z')
_CONTROL = obj({'bone': NAME, 'axis': _AXIS, 'scale': number(-100, 100)})
_REGION = obj({'materials': _unique(integer(0, 32767), 1, 64),
               'group': NAME, 'min_weight': number(0, 1),
               'island': obj({'axis': _AXIS, 'index': integer(0, 255), 'count': integer(1, 256)})}, [])
_PAIR = _unique(NAME, 2, 2)
_SAMPLE = obj({'id': NAME, 'values': _mapping(number(-100, 100), 64, 0),
               'requires_clear': array(_PAIR, 0, 32), 'pressure': BOOL}, ['id', 'values'])
_SWITCH = obj({'enabled': NAME, 'strength': NAME, 'amount': number(0, 1),
               'probe': obj({'modifier': NAME, 'input': {**NAME, 'pattern': '^Socket_[0-9]+$'}})},
              ['enabled', 'strength', 'amount'])
SPEC = obj({'object': NAME, 'armature': NAME, 'controls': _mapping(_CONTROL, 64),
            'samples': array(_SAMPLE, 1, 256), 'regions': _mapping(_REGION, 32, 2),
            'pairs': array(_PAIR, 1, 32), 'helpers': _unique(NAME, 0, 32),
            'landmarks': _unique(integer(0, 10_000_000), 0, 256),
            'subdivision': obj({'modifier': NAME, 'levels': _unique(integer(0, 4), 1, 5)}),
            'switch': _SWITCH, 'movable': NAME},
           ['object', 'armature', 'controls', 'samples', 'regions', 'pairs'])


def _require(value, message):
    if not value:
        raise Failure('INVALID_REQUEST', 'Contact sampling: '+message)


def _dynamic(values, schema):
    _require(schema['minProperties'] <= len(values) <= schema['maxProperties'], 'mapping size')
    for name, entry in values.items():
        validate(name, NAME)
        validate(entry, schema['additionalProperties'])


def normalize(spec):
    validate(spec, SPEC)
    for field in ('controls', 'regions'):
        _dynamic(spec[field], SPEC['properties'][field])
    names = set(spec['controls'])
    channels = [(c['bone'], c['axis']) for c in spec['controls'].values()]
    _require(len(set(channels)) == len(channels), 'duplicate bone channel')
    _require(all(c['scale'] != 0 for c in spec['controls'].values()), 'zero scale')
    regions = set(spec['regions'])
    _require(spec.get('movable', spec['pairs'][0][0]) in regions, 'unknown movable region')
    for entry in spec['regions'].values():
        _require('materials' in entry or 'group' in entry, 'region requires materials or group')
        _require('min_weight' not in entry or 'group' in entry, 'threshold without group')
        if 'island' in entry:
            _require(entry['island']['index'] < entry['island']['count'], 'island index')
    pairs = set(map(tuple, spec['pairs']))
    _require(len(set(map(frozenset, spec['pairs']))) == len(spec['pairs']), 'duplicate pair')
    _require(all(set(pair) <= regions for pair in pairs), 'unknown pair region')
    seen = set()
    for row in spec['samples']:
        _dynamic(row['values'], _SAMPLE['properties']['values'])
        _require(set(row['values']) <= names, 'unknown control')
        _require(row['id'] not in seen, 'duplicate sample')
        seen.add(row['id'])
        required = row.get('requires_clear', [])
        _require(set(map(tuple, required)) <= pairs and len(set(map(tuple, required))) == len(required),
                 'unknown or duplicate requires_clear pair')
    _require(any(not row.get('pressure') for row in spec['samples']), 'need a regular sample')
    _require(len(seen)*len(spec.get('subdivision', {}).get('levels', [None])) <= 512, 'pose budget')
    _require(not {spec['object'], spec['armature']}.intersection(spec.get('helpers', [])), 'overlapping helper')
    if 'switch' in spec:
        sw = spec['switch']
        _require(sw['enabled'] != sw['strength'], 'duplicate switch property')
    return spec
