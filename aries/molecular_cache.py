"""Exact bare molecular-row reuse in an atomic, non-pickled NPZ archive.

The execution parent owns the archive. Workers never write it. Clearing the
bounded resident dictionary checkpoints new rows instead of discarding them.
An exclusive lock rejects concurrent writers rather than risking lost results.
"""
from contextlib import AbstractContextManager
from hashlib import sha256
from pathlib import Path
import fcntl
import json
import os
import shutil
import struct
import tempfile
import zipfile
import numpy as np


def _feed(digest, value):
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,(tuple,list)):
        if value and value[0]=='callable-object':
            raise ValueError('persistent molecular caching requires stable default molecular providers')
        digest.update(b'T'+struct.pack('!Q',len(value)))
        for item in value:_feed(digest,item)
    elif isinstance(value,bytes):
        digest.update(b'B'+struct.pack('!Q',len(value))+value)
    elif value is None:digest.update(b'N')
    elif isinstance(value,str):
        encoded=value.encode();digest.update(b'S'+struct.pack('!Q',len(encoded))+encoded)
    elif isinstance(value,bool):digest.update(b'1' if value else b'0')
    elif isinstance(value,int):digest.update(b'I');_feed(digest,str(value))
    elif isinstance(value,float):digest.update(b'F'+struct.pack('!d',0. if value==0 else value))
    elif isinstance(value,complex):digest.update(b'C');_feed(digest,value.real);_feed(digest,value.imag)
    else:raise TypeError(f'unsupported persistent molecular identity: {type(value).__name__}')


class NPZMolecularCache(dict,AbstractContextManager):
    """Resident row dictionary with lazy archive lookup and atomic checkpoints."""
    def __init__(self,path,source_identity):
        super().__init__()
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.metadata=dict(schema='aries-molecular-rows/2',source_identity=source_identity,
                           contents='bare complex molecular tensors before interval damping and optical weights',
                           interval_units='atomic time',
                           kernel_identity='SHA256 of exact compiled molecular reuse key; input molecule remains required')
        self.archive=None;self.stored={};self.identities={};self.lock=None
        self.loaded_chunk=None;self.chunk_count=0
        self.hits=0;self.written=0

    def __enter__(self):
        self.lock=open(str(self.path)+'.lock','a+b')
        try:
            fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close();self.lock=None
            raise RuntimeError(f'molecular cache is in use by another writer: {self.path}') from None
        try:self._open()
        except BaseException:
            if self.archive is not None:self.archive.close();self.archive=None
            self.lock.close();self.lock=None;raise
        return self

    def _open(self):
        if not self.path.exists():return
        self.archive=np.load(self.path,allow_pickle=False)
        if 'metadata' not in self.archive.files:
            self.archive.close();self.archive=None
            raise ValueError('not an ARIES molecular row cache; the existing file is unchanged')
        if json.loads(str(self.archive['metadata']))!=self.metadata:
            self.archive.close();self.archive=None
            raise ValueError('molecular cache schema or implementation identity differs; use a new cache file')
        self.stored={};self.loaded_chunk=None;self.chunk_count=0
        for member in self.archive.files:
            if not member.startswith('keys_'):continue
            suffix=member[len('keys_'):]
            keys=self.archive[member]
            if keys.dtype!=np.dtype('S64') or keys.ndim!=1:
                raise ValueError('invalid molecular cache row index')
            self.chunk_count=max(self.chunk_count,int(suffix)+1)
            for row,key in enumerate(keys):
                name=key.decode('ascii')
                if len(name)!=64 or any(c not in '0123456789abcdef' for c in name) or name in self.stored:
                    raise ValueError('invalid or repeated molecular cache row identity')
                self.stored[name]=(suffix,row)

    def _name(self,key):
        if not (isinstance(key,tuple) and len(key)==3 and key[0]=='temporal_physical_row'):
            raise ValueError('persistent cache accepts only exact physical molecular-row keys')
        identity=key[1];cached=self.identities.get(id(identity))
        if cached is None:
            digest=sha256();_feed(digest,identity)
            cached=(identity,digest.digest());self.identities[id(identity)]=cached
        digest=sha256(cached[1]);_feed(digest,tuple(float(x) for x in key[2]))
        return digest.hexdigest()

    def __contains__(self,key):
        return dict.__contains__(self,key) or self._name(key) in self.stored

    def __getitem__(self,key):
        if dict.__contains__(self,key):return dict.__getitem__(self,key)
        name=self._name(key)
        if name not in self.stored:raise KeyError(key)
        suffix,row=self.stored[name]
        if self.loaded_chunk is None or self.loaded_chunk[0]!=suffix:
            chunk=self.archive['values_'+suffix]
            if chunk.dtype.kind not in 'fc' or not np.all(np.isfinite(chunk)):
                raise ValueError('invalid molecular tensor in NPZ cache')
            if len(chunk)!=len(self.archive['keys_'+suffix]):
                raise ValueError('molecular cache index and tensor rows differ')
            chunk.setflags(write=False);self.loaded_chunk=(suffix,chunk)
        self.hits+=1
        return self.loaded_chunk[1][row]

    def __setitem__(self,key,value):
        self._name(key)
        value=np.array(value,copy=True)
        if not np.all(np.isfinite(value)):raise ValueError('cannot cache a nonfinite molecular tensor')
        value.setflags(write=False);dict.__setitem__(self,key,value)

    def get(self,key,default=None):
        try:return self[key]
        except KeyError:return default

    def flush(self):
        if not dict.__len__(self):return
        pending={self._name(k):(k,v) for k,v in dict.items(self) if self._name(k) not in self.stored}
        if not pending:return
        fd,temporary_path=tempfile.mkstemp(prefix=self.path.name+'.',suffix='.tmp',dir=self.path.parent)
        os.close(fd)
        try:
            with zipfile.ZipFile(temporary_path,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as out:
                if self.path.exists():
                    with zipfile.ZipFile(self.path) as old:
                        for entry in old.infolist():
                            if entry.filename=='metadata.npy':continue
                            with old.open(entry) as src,out.open(entry.filename,'w',force_zip64=True) as dst:
                                shutil.copyfileobj(src,dst,1024*1024)
                def write(key,value):
                    with out.open(key+'.npy','w',force_zip64=True) as stream:
                        np.lib.format.write_array(stream,np.asarray(value),allow_pickle=False)
                write('metadata',np.asarray(json.dumps(self.metadata,sort_keys=True)))
                # Bounded homogeneous tensor chunks avoid one ZIP member per
                # time tuple and preserve arbitrary Cartesian tensor shapes.
                groups={}
                for name,(key,value) in pending.items():
                    groups.setdefault((value.shape,value.dtype.str,len(key[2])),[]).append((name,key,value))
                number=self.chunk_count
                for group in groups.values():
                    size=max(1,min(65536,8*1024**2//max(1,group[0][2].nbytes)))
                    for first in range(0,len(group),size):
                        items=group[first:first+size];suffix=f'{number:08d}';number+=1
                        write('keys_'+suffix,np.asarray([name for name,_,_ in items],dtype='S64'))
                        write('values_'+suffix,np.stack([value for _,_,value in items]))
                        write('intervals_'+suffix,np.asarray([key[2] for _,key,_ in items],float))
                        write('kernel_ids_'+suffix,np.asarray([self.identities[id(key[1])][1].hex() for _,key,_ in items],dtype='S64'))
            if self.archive is not None:self.archive.close();self.archive=None
            os.replace(temporary_path,self.path);self.written+=len(pending);self._open()
        finally:
            if os.path.exists(temporary_path):os.unlink(temporary_path)

    def clear(self):
        self.flush();dict.clear(self)

    def __exit__(self,kind,value,traceback):
        try:self.flush()
        finally:
            if self.archive is not None:self.archive.close()
            if self.lock is not None:self.lock.close()
        return False
