"""Bounded request validation shared by the sculpt commands."""
import math,re
from protocol import Failure

def obj(properties,required=None):
    return {'type':'object','additionalProperties':False,'properties':properties,'required':list(properties) if required is None else required}
def enum(*values):return {'enum':list(values)}
def array(item,minimum=0,maximum=1000):return {'type':'array','items':item,'minItems':minimum,'maxItems':maximum}
def number(low=-1e9,high=1e9):return {'type':'number','minimum':low,'maximum':high}
def integer(low,high):return {'type':'integer','minimum':low,'maximum':high}
NAME={'type':'string','minLength':1,'maxLength':63,'pattern':r'^[^\x00-\x1f\x7f]+$'}
NULL_NAME={'oneOf':[NAME,{'type':'null'}]}
BOOL={'type':'boolean'};VEC=array(number(),3,3);POS=number(1e-6,1e6)

def validate(value,schema,path='$'):
    def fail(message):raise Failure('INVALID_REQUEST',path+': '+message)
    if 'oneOf' in schema:
        matches=0
        for s in schema['oneOf']:
            try:validate(value,s,path);matches+=1
            except Failure:pass
        if matches!=1:fail('does not match exactly one allowed shape')
        return
    types={'object':lambda v:isinstance(v,dict),'array':lambda v:isinstance(v,list),'string':lambda v:isinstance(v,str),'number':lambda v:type(v) is int or type(v) is float and math.isfinite(v),'integer':lambda v:type(v) is int,'boolean':lambda v:type(v) is bool,'null':lambda v:v is None}
    if 'type' in schema and not types[schema['type']](value):fail('invalid type')
    if 'const' in schema and value!=schema['const']:fail('invalid constant')
    if 'enum' in schema and value not in schema['enum']:fail('invalid enum')
    if type(value) in (int,float):
        if not schema.get('minimum',-math.inf)<=value<=schema.get('maximum',math.inf):fail('number outside range')
    if isinstance(value,str):
        if not schema.get('minLength',0)<=len(value)<=schema.get('maxLength',math.inf) or ('pattern' in schema and not re.search(schema['pattern'],value)):fail('invalid string')
        if schema==NAME and len(value.encode('utf-8'))>63:fail('name exceeds 63 UTF-8 bytes')
    if isinstance(value,list):
        if not schema.get('minItems',0)<=len(value)<=schema.get('maxItems',math.inf):fail('array outside bounds')
        for i,v in enumerate(value):validate(v,schema.get('items',{}),f'{path}/{i}')
        if schema.get('uniqueItems') and len(set(value))!=len(value):fail('duplicate items')
    if isinstance(value,dict):
        props=schema.get('properties',{})
        if set(schema.get('required',[]))-set(value) or schema.get('additionalProperties') is False and set(value)-set(props):fail('missing or unknown fields')
        for k,v in value.items():validate(v,props.get(k,{}),path+'/'+k)
