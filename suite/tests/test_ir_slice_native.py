"""Offline reference and queue regression tests. No workbook or printer required."""
from io import BytesIO
from pathlib import Path
import os
import random
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ir_feedback import slice_data as sd
from ir_feedback import slice_native as sn


def frame(mode='L', fmt='PNG', seed=1, size=(59, 43), **kwargs):
    w,h = size
    stride = (w+7)//8 if mode == '1' else w*len(mode)
    img = Image.frombytes(mode, size, random.Random(seed).randbytes(h*stride))
    out = BytesIO()
    img.save(out, fmt, **kwargs)
    return out.getvalue()


class SliceChecks(unittest.TestCase):
    def setUp(self):
        self.config = sd.SliceConfig(3, 92, 130)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_parallel_queue_must_commit_in_order(self):
        data = [frame(seed=i) for i in range(4)]
        seq = [0, 1, 2, 1, 3, 0]
        path = self.root/'s.zip'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as arc:
            for j, i in enumerate(seq):
                arc.writestr(str(2*j)+'.png',data[i])
        with patch.object(sd,'_workers',return_value=1),patch.object(sn,'backend',return_value=None):
            ref = sd.analyze([path], self.config)
        original = sd._measure
        signal = threading.Event()
        seen = []
        def slow(raw,*args):
            seen.append(raw)
            if raw == data[1]:
                self.assertTrue(signal.wait(10))
            if raw == data[2]:
                signal.set()
            return original(raw,*args)
        progress=[]
        with patch.object(sd,'_workers',return_value=4),patch.object(sd,'_measure',side_effect=slow):
            got = sd.analyze([path],self.config,progress=lambda i,n:progress.append((i,n)))
        self.assertEqual(progress,[(i,6) for i in range(1,7)])
        self.assertEqual(len(seen),4)
        self.assertEqual(got,ref)
        for i,dataset in enumerate((ref,got)):
            dataset.export_csv(self.root/f'{i}.csv')
        self.assertEqual((self.root/'0.csv').read_bytes(),(self.root/'1.csv').read_bytes())

    def test_fallback_and_size(self):
        raw = frame('RGB','PNG',transparency=(42,43,44))
        with Image.open(BytesIO(raw)) as im:
            self.assertIn('transparency',im.info)
            self.assertIsNone(sn.measure(raw, im, self.config, (im.size,*sd._circle(*im.size,self.config))))
        with patch.object(sn,'backend',return_value=None):
            ref=sd._measure(raw,self.config)[0]
        self.assertEqual(sd._measure(raw,self.config)[0],ref)
        self.assertEqual(sd._workers(12000,10000),1)
        self.assertLessEqual(sd._workers(10,10),6)
        with patch.object(sn.rust_parser,'backend',return_value=None):
            sn.backend.cache_clear()
            self.assertIsNone(sn.backend())
        sn.backend.cache_clear()

    def test_mismatched_layer_precedes_later_read_failure(self):
        mapped = [(1,'a'),(2,'b'),(3,'c')]
        def read(name):
            if name == 'c':
                raise OSError('late read')
            return frame(size=(59 if name=='a' else 60,43))
        with patch.object(sd,'_workers',return_value=3),self.assertRaisesRegex(ValueError,'픽셀 크기'):
            list(sd._frames(mapped,read,self.config,None))

    def test_native_exact_pixels(self):
        if sn.backend() is None:
            if os.getenv('BJT_RELEASE_COMMIT'):
                self.fail('release must load the slice library')
            self.skipTest('optional native IR slice library absent')
        for fmt,modes in [('PNG',['1','L','LA','RGB','RGBA']),('BMP',['1','L','RGB','RGBA'])]:
            for mode in modes:
                raw = frame(mode,fmt)
                for white in [True,False]:
                    for th in [0,1,73,127,254]:
                        c=sd.SliceConfig(3,92,130,white,th)
                        with self.subTest(fmt=fmt,mode=mode,white=white,threshold=th):
                            with patch.object(sn,'backend',return_value=None):
                                ref,g=sd._measure(raw,c)
                            with Image.open(BytesIO(raw)) as img:
                                self.assertEqual(sn.measure(raw,img,c,g),ref)
                            self.assertEqual(sd._measure(raw,c)[0],ref)

    def test_cancel_drains_workers(self):
        paths=[]
        for i in range(7):
            path=self.root/f'{i}.png'
            path.write_bytes(frame(seed=i))
            paths.append(path)
        stop=threading.Event()
        calls=[]
        def progress(i,total):
            calls.append(i)
            if i==2:
                stop.set()
        with patch.object(sd,'_workers',return_value=4),self.assertRaises(InterruptedError):
            sd.analyze(paths,self.config,cancel=stop,progress=progress)
        self.assertEqual(calls,[1,2])

    def test_decline_malformed_or_oversized_inflate(self):
        raw=frame()
        with Image.open(BytesIO(raw)) as im:
            self.assertIsNone(sn._png(raw[:-1],im))
            with patch.object(sn,'MAX_RAW',16):
                self.assertIsNone(sn._png(raw,im))
            damaged=bytearray(raw)
            damaged[50]^=1
            self.assertIsNone(sn._png(bytes(damaged),im))
