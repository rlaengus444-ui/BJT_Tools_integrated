"""Compare the exact shipped 1.14.0 implementation with current source on the same inputs."""
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
import time
import types
import zipfile

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'suite'))
from ir_feedback import slice_data as current


def original(path):
    code = Path(path).read_bytes()
    if hashlib.sha256(code).hexdigest() != '9d40401385303da4b56208caf4ed16baf6a2980e2d56e5bc10204ee8765007c3':
        raise ValueError('Expected unmodified 1.14.0 slice_data.py')
    module = types.ModuleType('ir_feedback.reference114')
    module.__package__ = 'ir_feedback'
    sys.modules[module.__name__] = module
    exec(compile(code,'reference114.py','exec'),module.__dict__)
    return module


def inputs(path, fmt, size, count):
    w,h=size
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as arc:
        for i in range(count):
            img=Image.new('L',size)
            draw=ImageDraw.Draw(img)
            if i % 23:
                for j in range(32):
                    x=(i*17+j*101)%(w-140)
                    y=(i*19+j*73)%(h-150)
                    draw.ellipse((x,y,x+135,y+131),fill=255-(i+j)%61)
            buf=BytesIO()
            img.save(buf,fmt,compress_level=1)
            arc.writestr(f'job/layer_{i+1:05}.{fmt.lower()}',buf.getvalue())


def run(reference):
    if current.slice_native.backend() is None:
        raise RuntimeError('Benchmark must use production native DLL')
    result=[]
    with tempfile.TemporaryDirectory() as folder:
        folder=Path(folder)
        for fmt,size,count in [('PNG',(1536,1024),120),('BMP',(2048,1536),64)]:
            path=folder/'layers.zip'
            inputs(path,fmt,size,count)
            def timed(module):
                c=module.SliceConfig(18.,400.,500.,True,73)
                t=time.perf_counter()
                data=module.analyze([path],c)
                elapsed=time.perf_counter()-t
                return data, elapsed
            ref,_=timed(reference)
            hits=[]
            saved=current.slice_native.measure
            def traced(*args):
                value=saved(*args)
                if value is not None:
                    hits.append(1)
                return value
            current.slice_native.measure=traced
            try:
                test,_=timed(current)
            finally:
                current.slice_native.measure=saved
            if len(hits)!=len(set(r.sha256 for r in ref.records)):
                raise RuntimeError('Unexpected native fallback or repeat')
            for i,data in enumerate([ref,test]):
                data.export_csv(folder/f'{i}.csv')
            if ((folder/'0.csv').read_bytes()!=(folder/'1.csv').read_bytes() or
                [asdict(r) for r in ref.records]!=[asdict(r) for r in test.records] or
                ref.fingerprint!=test.fingerprint or any(ref.features(i)!=test.features(i) for i in range(count+2))):
                raise RuntimeError('Layer, CSV, feature or hash mismatch')
            times={reference:[],current:[]}
            for pair in [(reference,current),(current,reference),(reference,current)]:
                for mod in pair:
                    got,t=timed(mod)
                    if got != (ref if mod is reference else test):
                        raise RuntimeError('Repeated run changed result')
                    times[mod].append(t)
            a,b=median(times[reference]),median(times[current])
            result.append(dict(fmt=fmt,size=size,layers=count,unique_native_calls=len(hits),
                               workers=current._workers(*size),before_s=round(a,4),after_s=round(b,4),
                               speedup=round(a/b,3),identical=True))
            print('IR_SLICE_RESULT',json.dumps(result[-1]),flush=True)
    return result


if __name__=='__main__':
    values=run(original(sys.argv[1]))
    if len(sys.argv)>2:
        Path(sys.argv[2]).write_text(json.dumps(values,indent=2),encoding='utf8')
