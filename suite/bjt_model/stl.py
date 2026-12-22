"""Write binary STL records, measure output, and verify edge incidence and winding."""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from numba import njit

from .common import Logger, _bjt_memory_available, check_cancel, format_bytes, format_seconds


class CancelledError(Exception):
    pass


def check_writer_cancel(event: Optional[threading.Event]) -> None:
    if event is not None and event.is_set():
        raise CancelledError("작업이 사용자에 의해 중단되었습니다.")


class BinarySTLWriter:
    """고속 Binary STL writer.

    기존 구현은 triangle 하나마다 NumPy 배열 3개와 cross/norm 계산을 만들어
    복잡한 격자 형상에서 Python/NumPy 호출 비용이 병목이 되었습니다.
    이 writer는 예상 법선을 그대로 사용하고, winding 확인은 scalar 연산으로만
    수행하며, 레코드를 메모리 버퍼에 모아서 한 번에 기록합니다.
    """

    TRI_STRUCT = struct.Struct("<12fH")

    def __init__(
        self,
        final_path: Path,
        header: str = "2D slice stack reconstructed STL",
        buffer_bytes: int = 8 * 1024 * 1024,
    ):
        self.final_path = Path(final_path)
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        self.temp_path = self.final_path.with_suffix(self.final_path.suffix + ".part")
        self.f = open(self.temp_path, "wb", buffering=1024 * 1024)
        raw_header = header.encode("ascii", errors="ignore")[:80]
        self.f.write(raw_header + b" " * (80 - len(raw_header)))
        self.count_pos = self.f.tell()
        self.f.write(struct.pack("<I", 0))
        self.tri_count = 0
        self._completed = False
        self._buffer = bytearray()
        self._buffer_limit = max(50 * 1024, int(buffer_bytes))

    def _flush_buffer(self) -> None:
        if self._buffer:
            self.f.write(self._buffer)
            self._buffer.clear()

    def _append_triangle(
        self,
        a: Sequence[float],
        b: Sequence[float],
        c: Sequence[float],
        normal: Sequence[float],
        reverse: bool,
    ) -> None:
        if reverse:
            b, c = c, b
        self._buffer.extend(self.TRI_STRUCT.pack(
            float(normal[0]), float(normal[1]), float(normal[2]),
            float(a[0]), float(a[1]), float(a[2]),
            float(b[0]), float(b[1]), float(b[2]),
            float(c[0]), float(c[1]), float(c[2]),
            0,
        ))
        self.tri_count += 1
        if len(self._buffer) >= self._buffer_limit:
            self._flush_buffer()

    def write_triangle(
        self,
        a: Sequence[float],
        b: Sequence[float],
        c: Sequence[float],
        expected_normal: Sequence[float],
    ) -> None:
        # 실제 법선의 크기는 STL에 필요하지 않습니다. winding 확인에 필요한
        # cross·expected_normal 내적만 scalar로 계산하고, 저장 법선은 이미
        # 알고 있는 단위 예상 법선을 그대로 씁니다.
        abx = float(b[0]) - float(a[0])
        aby = float(b[1]) - float(a[1])
        abz = float(b[2]) - float(a[2])
        acx = float(c[0]) - float(a[0])
        acy = float(c[1]) - float(a[1])
        acz = float(c[2]) - float(a[2])
        cx = aby * acz - abz * acy
        cy = abz * acx - abx * acz
        cz = abx * acy - aby * acx
        dot = (
            cx * float(expected_normal[0])
            + cy * float(expected_normal[1])
            + cz * float(expected_normal[2])
        )
        self._append_triangle(a, b, c, expected_normal, reverse=(dot < 0.0))

    def write_quad(
        self,
        p0: Sequence[float], p1: Sequence[float], p2: Sequence[float], p3: Sequence[float],
        expected_normal: Sequence[float],
    ) -> None:
        self.write_triangle(p0, p1, p2, expected_normal)
        self.write_triangle(p0, p2, p3, expected_normal)

    def write_numpy_mesh_chunk(
        self,
        vertices_xyz: np.ndarray,
        faces: np.ndarray,
        max_triangles: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
        chunk_size: int = 100_000,
    ) -> int:
        """Marching Cubes 한 슬랩의 메시를 현재 STL에 벡터 방식으로 추가합니다."""
        triangle_count = int(len(faces))
        if triangle_count <= 0:
            return 0
        new_total = self.tri_count + triangle_count
        if max_triangles is not None and new_total > max_triangles:
            raise RuntimeError(
                f"Triangle 제한 초과: {new_total:,} > {max_triangles:,}\n"
                "Max triangles를 늘리거나 원본 충실형의 고속 병합을 사용하세요."
            )
        if new_total > 0xFFFFFFFF:
            raise OverflowError("Binary STL triangle 수가 uint32 한계를 초과했습니다.")

        self._flush_buffer()
        record_dtype = np.dtype([
            ("normal", "<f4", (3,)),
            ("a", "<f4", (3,)),
            ("b", "<f4", (3,)),
            ("c", "<f4", (3,)),
            ("attr", "<u2"),
        ])
        for begin in range(0, triangle_count, max(1, int(chunk_size))):
            check_writer_cancel(cancel_event)
            end = min(triangle_count, begin + max(1, int(chunk_size)))
            face_chunk = np.asarray(faces[begin:end], dtype=np.intp)
            a = np.asarray(vertices_xyz[face_chunk[:, 0]], dtype=np.float32)
            b = np.asarray(vertices_xyz[face_chunk[:, 1]], dtype=np.float32)
            c = np.asarray(vertices_xyz[face_chunk[:, 2]], dtype=np.float32)
            normals = np.cross(b - a, c - a)
            lengths = np.linalg.norm(normals, axis=1)
            valid = lengths > 0
            normals[valid] /= lengths[valid, None]
            normals[~valid] = 0.0

            records = np.empty(end - begin, dtype=record_dtype)
            records["normal"] = normals
            records["a"] = a
            records["b"] = b
            records["c"] = c
            records["attr"] = 0
            records.tofile(self.f)

        self.tri_count = new_total
        return triangle_count

    def close(self, success: bool) -> None:
        if self.f.closed:
            return
        try:
            self._flush_buffer()
            self.f.seek(self.count_pos)
            if self.tri_count > 0xFFFFFFFF:
                raise OverflowError("Binary STL triangle 수가 uint32 한계를 초과했습니다.")
            self.f.write(struct.pack("<I", self.tri_count))
            self.f.flush()
            os.fsync(self.f.fileno())
            self.f.close()
            if success:
                os.replace(self.temp_path, self.final_path)
                self._completed = True
            else:
                self.temp_path.unlink(missing_ok=True)
        except Exception:
            if not self.f.closed:
                self.f.close()
            self.temp_path.unlink(missing_ok=True)
            raise


def verify_binary_stl(path: Path, expected_triangles: int) -> None:
    """Binary STL 헤더/레코드 길이를 빠르게 검증."""
    size = path.stat().st_size
    if size < 84:
        raise RuntimeError("출력 STL이 비정상적으로 작습니다.")
    with open(path, "rb") as f:
        f.seek(80)
        raw = f.read(4)
    if len(raw) != 4:
        raise RuntimeError("출력 STL triangle count를 읽지 못했습니다.")
    stored = struct.unpack("<I", raw)[0]
    expected_size = 84 + stored * 50
    if stored != expected_triangles or size != expected_size:
        raise RuntimeError(
            f"출력 STL 구조 검증 실패: count={stored:,}/{expected_triangles:,}, "
            f"size={size:,}/{expected_size:,} bytes"
        )


def write_numpy_mesh_stl(
    output_path: Path,
    vertices_xyz: np.ndarray,
    faces: np.ndarray,
    max_triangles: Optional[int],
    log: Logger,
    cancel_event: threading.Event,
) -> int:
    """Marching Cubes 결과를 Binary STL로 빠르게 기록."""
    triangle_count = int(len(faces))
    if triangle_count <= 0:
        raise ValueError("생성된 표면 triangle이 없습니다.")
    if max_triangles is not None and triangle_count > max_triangles:
        raise RuntimeError(
            f"Triangle 제한 초과: {triangle_count:,} > {max_triangles:,}\n"
            "Max triangles를 늘리거나 원본 충실형의 고속 병합을 사용하세요."
        )
    if triangle_count > 0xFFFFFFFF:
        raise OverflowError("Binary STL triangle 수가 uint32 한계를 초과했습니다.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".part")
    header = b"2D slice native-grid surface STL"[:80].ljust(80, b" ")
    record_dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("a", "<f4", (3,)),
        ("b", "<f4", (3,)),
        ("c", "<f4", (3,)),
        ("attr", "<u2"),
    ])

    success = False
    try:
        with open(temp_path, "wb") as f:
            f.write(header)
            f.write(struct.pack("<I", triangle_count))
            chunk_size = 100_000
            started = time.time()
            for begin in range(0, triangle_count, chunk_size):
                check_writer_cancel(cancel_event)
                end = min(triangle_count, begin + chunk_size)
                face_chunk = faces[begin:end]
                a = np.asarray(vertices_xyz[face_chunk[:, 0]], dtype=np.float32)
                b = np.asarray(vertices_xyz[face_chunk[:, 1]], dtype=np.float32)
                c = np.asarray(vertices_xyz[face_chunk[:, 2]], dtype=np.float32)
                normals = np.cross(b - a, c - a)
                lengths = np.linalg.norm(normals, axis=1)
                valid = lengths > 0
                normals[valid] /= lengths[valid, None]
                normals[~valid] = 0.0

                records = np.empty(end - begin, dtype=record_dtype)
                records["normal"] = normals
                records["a"] = a
                records["b"] = b
                records["c"] = c
                records["attr"] = 0
                records.tofile(f)

                done = end
                elapsed = time.time() - started
                remain = elapsed / max(1, done) * (triangle_count - done)
                log.progress(92.0 + 6.0 * done / triangle_count,
                             f"STL 기록 {done:,}/{triangle_count:,} | ETA {format_seconds(remain)}")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, output_path)
        success = True
    finally:
        if not success:
            temp_path.unlink(missing_ok=True)

    verify_binary_stl(output_path, triangle_count)
    return triangle_count


_AIO_FAST_EXACT_RECORD_DTYPE = np.dtype([
    ("normal", "<f4", (3,)),
    ("a", "<f4", (3,)),
    ("b", "<f4", (3,)),
    ("c", "<f4", (3,)),
    ("attr", "<u2"),
])


def _aio_fast_writer_check_limit(writer, add_count: int, max_triangles) -> None:
    add_count = int(add_count)
    if add_count <= 0:
        return
    new_total = int(writer.tri_count) + add_count
    if max_triangles is not None and new_total > int(max_triangles):
        raise RuntimeError(
            f"Triangle 제한 초과: {new_total:,} > {int(max_triangles):,}\n"
            "Max triangles를 늘리거나 격자/쉘 설정을 확인하세요."
        )
    if new_total > 0xFFFFFFFF:
        raise OverflowError("Binary STL triangle 수가 uint32 한계를 초과했습니다.")


def binary_stl_stats(path: Path, cancel_event: Optional[threading.Event] = None) -> dict:
    """대형 STL도 전체 메시를 RAM에 올리지 않고 triangle/bounds/퇴화면/SHA를 검사."""
    rec_dtype = np.dtype([
        ("normal", "<f4", (3,)), ("a", "<f4", (3,)), ("b", "<f4", (3,)),
        ("c", "<f4", (3,)), ("attr", "<u2"),
    ])
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        header = f.read(84)
        if len(header) != 84:
            raise ValueError(f"비정상 STL: {path}")
        sha.update(header)
        count = struct.unpack("<I", header[80:84])[0]
        mins = np.asarray([np.inf, np.inf, np.inf], dtype=np.float64)
        maxs = np.asarray([-np.inf, -np.inf, -np.inf], dtype=np.float64)
        degenerate = 0
        read_count = 0
        chunk_tri = 200_000
        while read_count < count:
            if cancel_event is not None:
                check_cancel(cancel_event)
            take = min(chunk_tri, count - read_count)
            raw = f.read(take * 50)
            if len(raw) != take * 50:
                raise ValueError(f"STL 레코드 길이 오류: {path}")
            sha.update(raw)
            rec = np.frombuffer(raw, dtype=rec_dtype, count=take)
            if not np.all(np.isfinite(rec["normal"])):
                raise ValueError("STL에 NaN/Inf normal이 있습니다.")
            for name in ("a", "b", "c"):
                vertices = rec[name]
                if not bool(np.all(np.isfinite(vertices))):
                    raise ValueError(f"STL에 NaN/Inf 정점이 있습니다: {path}")
                mins = np.minimum(mins, vertices.min(axis=0))
                maxs = np.maximum(maxs, vertices.max(axis=0))
            ab = np.subtract(rec["b"], rec["a"], dtype=np.float64)
            ac = np.subtract(rec["c"], rec["a"], dtype=np.float64)
            cross = np.cross(ab, ac)
            degenerate += int(np.count_nonzero(np.einsum("ij,ij->i", cross, cross) <= 1e-24))
            read_count += take
            del vertices, rec, raw, ab, ac, cross
        if f.read(1):
            raise ValueError(f"STL 뒤에 예상 밖 데이터가 있습니다: {path}")
    return {
        "path": str(path),
        "triangles": int(count),
        "bytes": int(path.stat().st_size),
        "bounds_min": [float(v) for v in mins],
        "bounds_max": [float(v) for v in maxs],
        "extents": [float(v) for v in (maxs - mins)],
        "degenerate_triangles": int(degenerate),
        "sha256": sha.hexdigest(),
    }


_BJT_EDGE_DTYPE=np.dtype([(f'p{i}','<u4') for i in range(6)]+[('direction','<i4'),('contact','<i4')])


_BJT_EDGE_FIELDS=[f'p{i}' for i in range(6)]


@njit(cache=True,nogil=True)
def _bjt_edges_and_buckets(bits,rows,buckets,mask):
    xyz=bits.view(np.float32)
    for i in range(len(bits)):
        for e in range(3):
            a=bits[i,e];b=bits[i,(e+1)%3]
            less=False
            for k in range(3):
                if a[k]!=b[k]:less=a[k]<b[k];break
            lo=a if less else b;hi=b if less else a
            j=3*i+e
            rows[j]['p0']=lo[0];rows[j]['p1']=lo[1];rows[j]['p2']=lo[2]
            rows[j]['p3']=hi[0];rows[j]['p4']=hi[1];rows[j]['p5']=hi[2]
            rows[j]['direction']=1 if less else -1
            # Certify an axis-aligned half-plane from actual coordinates, not
            # stored STL normals. The third vertex identifies its radial ray.
            u=xyz[i,e].astype(np.float64)
            v=xyz[i,(e+1)%3].astype(np.float64)
            w=xyz[i,(e+2)%3].astype(np.float64)
            d=v-u; t=w-u
            edge_axis=-1; changes=0
            for k in range(3):
                if d[k]!=0:edge_axis=k;changes+=1
            code=0
            if changes==1:
                ray=-1;radial=0
                for k in range(3):
                    if k!=edge_axis and t[k]!=0:ray=k;radial+=1
                if radial==1:
                    normal=np.cross(d,t)
                    normal_axis=3-edge_axis-ray
                    product=t[ray]*normal[normal_axis]
                    if product!=0:
                        code=(2*ray+(1 if t[ray]>0 else 2))*(1 if product>0 else -1)
            rows[j]['contact']=code
            h=np.uint64(1469598103934665603)
            for k in range(3):h=(h^np.uint64(lo[k]))*np.uint64(1099511628211)
            for k in range(3):h=(h^np.uint64(hi[k]))*np.uint64(1099511628211)
            # Mix high bits down; bucket collision never implies edge equality.
            h^=h>>np.uint64(32);h*=np.uint64(0xd6e8feb86659fd93);h^=h>>np.uint64(32)
            buckets[j]=h&np.uint64(mask)


@njit(cache=True,nogil=True)
def _bjt_edge_counts(rows):
    boundary=0;nonmanifold=0;winding=0;unique=0;contacts=0;i=0
    while i<len(rows):
        j=i+1;balance=int(rows[i]['direction'])
        while j<len(rows):
            a=rows[i];b=rows[j]
            same=(a['p0']==b['p0'] and a['p1']==b['p1'] and a['p2']==b['p2'] and a['p3']==b['p3'] and a['p4']==b['p4'] and a['p5']==b['p5'])
            if not same:break
            balance+=int(b['direction']);j+=1
        count=j-i;unique+=1
        if count==1:boundary+=1
        elif count!=2:
            nonmanifold+=1
            # Four distinct radial rays, with alternating occupied quadrants.
            # Duplicated faces and two crossing planes cannot satisfy this.
            rays=0;valid=count==4 and balance==0;sign=0
            for k in range(i,j):
                code=int(rows[k]['contact'])
                if code==0:valid=False;continue
                current=1 if code>0 else -1
                if sign and sign!=current:valid=False
                sign=current
                bit=1 << (abs(code)-1)
                if rays&bit:valid=False
                rays|=bit
            if valid and (rays==15 or rays==51 or rays==60):contacts+=1
            if balance!=0:winding+=1
        elif balance!=0:winding+=1
        i=j
    return boundary,nonmanifold,winding,unique,contacts


def _aio_fast_write_triangle_soup(
    writer,
    triangles_xyz: np.ndarray,
    max_triangles=None,
    cancel_event=None,
    chunk_size: int = 120_000,
) -> int:
    """indexed vertex를 만들지 않고 triangle soup를 Binary STL로 벡터 기록."""
    # Keep float64/strided inputs in their original storage; cast only this chunk.
    n_total = int(len(triangles_xyz))
    if n_total <= 0:
        return 0
    _aio_fast_writer_check_limit(writer, n_total, max_triangles)
    writer._flush_buffer()
    chunk_size = max(1, int(chunk_size))
    for begin in range(0, n_total, chunk_size):
        check_writer_cancel(cancel_event)
        t = np.ascontiguousarray(triangles_xyz[begin:begin + chunk_size], dtype=np.float32)
        a = t[:, 0]
        b = t[:, 1]
        c = t[:, 2]
        normals = np.cross(b - a, c - a)
        lengths = np.linalg.norm(normals, axis=1)
        valid = lengths > 0
        normals[valid] /= lengths[valid, None]
        normals[~valid] = 0.0
        records = np.empty(len(t), dtype=_AIO_FAST_EXACT_RECORD_DTYPE)
        records["normal"] = normals
        records["a"] = a
        records["b"] = b
        records["c"] = c
        records["attr"] = 0
        records.tofile(writer.f)
        del t, a, b, c, normals, lengths, valid, records
    writer.tri_count += n_total
    return n_total


def _bjt_native_edge_backend(backend=None):
    """Load the optional sibling wrapper without changing Python's search path."""
    import hashlib as _hashlib
    import importlib.util as _importlib_util
    import os as _os
    import sys as _sys
    choice=str(backend if backend is not None else _os.environ.get('BJT_MESH_BACKEND','auto')).strip().lower()
    if choice not in ('auto','python','rust'):
        raise ValueError('BJT_MESH_BACKEND must be auto, python or rust')
    if choice=='python':return None
    folder=Path(__file__).resolve().parent
    folders=(folder.parent, folder) if folder.name in ('sources', 'bjt_model') else (folder,)
    wrapper=next((root/'bjt_mesh_native.py' for root in folders if (root/'bjt_mesh_native.py').is_file()),None)
    if wrapper is None:
        if choice=='rust':raise RuntimeError('optional bjt_mesh_native.py wrapper is absent')
        return None
    alias='_bjt_mesh_native_'+_hashlib.sha256(str(wrapper).encode('utf-8')).hexdigest()[:16]
    module=_sys.modules.get(alias)
    if module is None:
        spec=_importlib_util.spec_from_file_location(alias,wrapper)
        if spec is None or spec.loader is None:
            if choice=='rust':raise RuntimeError('optional native wrapper could not be loaded')
            return None
        module=_importlib_util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Concurrent first use must never observe a partially executed wrapper.
        module=_sys.modules.setdefault(alias,module)
    return module.get_backend(choice)


def _bjt_verify_edges(path,tri_count,cancel_event,budget_bytes=None,backend=None):
    native=_bjt_native_edge_backend(backend)
    budget=int(budget_bytes or min(256*1024**2,max(16*1024**2,_bjt_memory_available()*.08)))
    # The first 24 bytes must remain the six little-endian coordinate words.
    if (_BJT_EDGE_DTYPE.itemsize!=32 or len(_BJT_EDGE_FIELDS)!=6 or
        any(_BJT_EDGE_DTYPE.fields[name][:2]!=(np.dtype('<u4'),4*col)
            for col,name in enumerate(_BJT_EDGE_FIELDS))):
        raise TypeError('edge verification requires six packed uint32 coordinates in 32-byte rows')
    edge_bytes=int(tri_count)*3*_BJT_EDGE_DTYPE.itemsize
    buckets=1
    while buckets<256 and edge_bytes/buckets>budget/4:buckets*=2
    with tempfile.TemporaryDirectory(prefix='bjt_edge_check_') as td:
        folder=Path(td)
        if buckets>1 and shutil.disk_usage(folder).free<edge_bytes+256*1024**2:
            raise OSError(f'전체 edge 검증용 임시 디스크 공간이 부족합니다. 필요량 약 {format_bytes(edge_bytes)}')
        files=[];memory=[]
        try:
            if buckets>1:files=[open(folder/f'{i:03d}.bin','wb') for i in range(buckets)]
            with open(path,'rb') as f:
                f.seek(84)
                remaining=tri_count
                chunk=min(100_000,max(1000,budget//200))
                while remaining:
                    check_cancel(cancel_event)
                    take=min(chunk,remaining)
                    records=np.fromfile(f,dtype=_AIO_FAST_EXACT_RECORD_DTYPE,count=take)
                    if len(records)!=take:raise ValueError('검증 중 STL이 변경되었거나 잘렸습니다.')
                    tri=np.stack((records['a'],records['b'],records['c']),axis=1)
                    tri[tri==0]=0.0  # normalize IEEE -0.0; no coordinate tolerance
                    bits=np.ascontiguousarray(tri,dtype='<f4').view('<u4')
                    rows=np.empty(3*take,_BJT_EDGE_DTYPE);ids=np.empty(3*take,np.uint16)
                    if not (getattr(native,'can_build_edge_rows',False) and native.build_edge_rows(bits,rows,ids,buckets-1)):
                        _bjt_edges_and_buckets(bits,rows,ids,buckets-1)
                    if buckets==1:memory.append(rows)
                    else:
                        order=np.argsort(ids,kind='stable');sorted_ids=ids[order];sorted_rows=rows[order]
                        starts=np.r_[0,np.flatnonzero(sorted_ids[1:]!=sorted_ids[:-1])+1,len(ids)]
                        for a,b in zip(starts[:-1],starts[1:]):sorted_rows[a:b].tofile(files[int(sorted_ids[a])])
                        del order,sorted_ids,sorted_rows,starts
                    del records,tri,bits,rows,ids
                    remaining-=take
            for f in files:f.close()
            totals=np.zeros(5,np.int64)
            for bucket in range(buckets):
                check_cancel(cancel_event)
                if buckets==1:
                    rows=memory[0] if len(memory)==1 else np.concatenate(memory);memory.clear()
                else:
                    p=folder/f'{bucket:03d}.bin'
                    if p.stat().st_size>budget:
                        raise MemoryError('edge 검증 버킷의 메모리 예산을 초과했습니다. 메시 중복면 또는 RAM 상태를 확인하십시오.')
                    rows=np.fromfile(p,dtype=_BJT_EDGE_DTYPE)
                if native is None:
                    # Three zero-copy uint64 keys encode all six exact coordinate bits.
                    # Keep the 32-byte row stride, skipping direction/contact in word 4.
                    words=rows.view('<u8').reshape(-1,4)[:,:3]
                    order=np.lexsort((words[:,2],words[:,1],words[:,0]))
                    rows=rows[order]
                    del words,order
                    totals+=_bjt_edge_counts(rows)
                else:
                    totals+=native.sort_count(rows)
                check_cancel(cancel_event)
                del rows
            return dict(zip(('boundary_edges','nonmanifold_edges','inconsistent_winding_edges','unique_edges','voxel_contact_edges'),map(int,totals)))
        finally:
            for f in files:
                if not f.closed:f.close()


def _aio_v37_final_fast_verify(model_path,params,cancel_event,*,compact_stats=None):
    check_cancel(cancel_event)
    st=binary_stl_stats(model_path,cancel_event)
    n=st['triangles']
    if n<=0:raise ValueError('최종 STL이 비어 있습니다.')
    if params.max_triangles is not None and n>params.max_triangles:
        raise RuntimeError(f'Triangle 제한 초과: {n:,} > {params.max_triangles:,}')
    if st['degenerate_triangles']:raise ValueError(f"퇴화 삼각형 {st['degenerate_triangles']:,}개")
    st.update(_bjt_verify_edges(model_path,n,cancel_event))
    st['verification_scope']='binary layout, finite vertices/normals, degeneracy, every edge incidence and orientation; no self-intersection or vertex-link test'
    allowed_contacts=st['voxel_contact_edges'] if params.surface_mode=='원본 충실형' else 0
    st['invalid_nonmanifold_edges']=st['nonmanifold_edges']-allowed_contacts
    st['edge_manifold']=st['nonmanifold_edges']==0 and st['boundary_edges']==0
    st['verification_status']='faithful_with_voxel_contacts' if allowed_contacts else 'edge_checks_passed'
    if st['boundary_edges'] or st['invalid_nonmanifold_edges'] or st['inconsistent_winding_edges']:
        raise ValueError('STL 경계 검사 실패: 열린/T 접합 edge={boundary_edges:,}, 3개 이상 면 공유 edge={nonmanifold_edges:,}, 방향 불일치={inconsistent_winding_edges:,}. 점/선으로만 접하는 복셀 형상은 정밀도를 유지한 자동 수정이 불가능할 수 있습니다.'.format(**st))
    st['estimated_import_memory_bytes_range']=[n*300,n*1000]
    return st


def _bjt_write_grid_triangle_soup(writer,q,coord,max_triangles=None,cancel_event=None,chunk_size=120_000,backend=None):
    """Pack existing ordered grid triangles with bounded optional native output."""
    count=int(len(q))
    if count<=0:return 0
    _aio_fast_writer_check_limit(writer,count,max_triangles)
    native=_bjt_native_edge_backend(backend)
    if native is None or not native.can_pack_grid:
        if native is not None:
            import os as _os
            choice=str(backend if backend is not None else _os.environ.get('BJT_MESH_BACKEND','auto')).strip().lower()
            if choice=='rust':raise RuntimeError('optional Rust grid triangle packing ABI is unavailable')
        xyz=q.astype(np.float64)
        xyz[:,:,0]=xyz[:,:,0]*(.5*coord.xsp)+coord.xoff
        xyz[:,:,1]=xyz[:,:,1]*(.5*coord.ysp)+coord.yoff
        xyz[:,:,2]*=.5*coord.zsp
        return _aio_fast_write_triangle_soup(writer,xyz,max_triangles=max_triangles,cancel_event=cancel_event,chunk_size=chunk_size)
    chunk_size=max(1,int(chunk_size))
    records=np.empty(min(chunk_size,count),dtype=_AIO_FAST_EXACT_RECORD_DTYPE)
    writer._flush_buffer()
    for begin in range(0,count,chunk_size):
        check_writer_cancel(cancel_event)
        take=min(chunk_size,count-begin)
        native.pack_grid_triangles(q[begin:begin+take],records,xsp=coord.xsp,ysp=coord.ysp,zsp=coord.zsp,xoff=coord.xoff,yoff=coord.yoff)
        records[:take].tofile(writer.f)
    writer.tri_count+=count
    return count
