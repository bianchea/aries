"""Pure-state occupation classes using temperature_fixes same-slot semantics.

A pattern consists of occupation VALUES on distinct modes, never mode numbers.
Orthogonal initial assignments are separate results, not a coherent ensemble.
"""
from itertools import permutations
import re


def occupation_classes(text):
    result=[]
    for token in text.split(','):
        token=token.strip();match=re.fullmatch(r'(?:(?P<surface>[A-Za-z][A-Za-z0-9_]*):)?(?P<q>0|[1-9][0-9]*(?:-[1-9][0-9]*)*)',token)
        if not match:raise ValueError('expected occupation classes 0, 1, 2, 1-1, 2-1; optional surface:class')
        pattern=() if match['q']=='0' else tuple(map(int,match['q'].split('-')))
        entry=(match['surface'],pattern)
        if entry in result:raise ValueError('duplicate occupation class')
        result.append(entry)
    return tuple(result)


def occupation_pairs(initial,final,modes):
    """Expand paired initial and final vibrational occupations.

    Patterns are padded on the right, then the same distinct mode assignment
    applies to both endpoints. Equal (initial, final) slot pairs are quotiented.
    """
    size=max(len(initial),len(final));i=tuple(initial)+(0,)*(size-len(initial));f=tuple(final)+(0,)*(size-len(final))
    if size>modes:raise ValueError('occupation class requires more distinct modes than the molecule has')
    seen=set()
    for slots in permutations(range(modes),size):
        before=[0]*modes;after=[0]*modes
        for j,mode in enumerate(slots):before[mode]=i[j];after[mode]=f[j]
        pair=(tuple(before),tuple(after))
        if pair not in seen:seen.add(pair);yield pair
