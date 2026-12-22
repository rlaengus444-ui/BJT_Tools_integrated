"""Stitch exact voxel faces on their shared integer-grid boundaries."""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from numba import njit, types as _aio_nb_types
from numba.typed import Dict as _aio_nb_Dict

from .common import Logger, _BJT_STAGE_LOCAL, _bjt_memory_available, _bjt_workers, check_cancel, format_seconds
from .stl import BinarySTLWriter, _bjt_write_grid_triangle_soup, check_writer_cancel, verify_binary_stl
from .volume import BBox, CoordinateMap, LayerItem, ModelingGrid, PackedMaskStore, Params, ResolvedBinary, load_cached_model_mask, load_model_mask


def true_runs_1d(values: np.ndarray) -> List[Tuple[int, int]]:
    """True 연속 구간을 [start, end)로 반환."""
    if values.size == 0 or not np.any(values):
        return []
    padded = np.empty(values.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[-1] = 0
    padded[1:-1] = values
    changes = np.flatnonzero(np.diff(padded))
    return [(int(a), int(b)) for a, b in zip(changes[0::2], changes[1::2])]


def side_masks(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xm = mask.copy()
    xp = mask.copy()
    ym = mask.copy()
    yp = mask.copy()
    xm[:, 1:] &= ~mask[:, :-1]
    xp[:, :-1] &= ~mask[:, 1:]
    ym[1:, :] &= ~mask[:-1, :]
    yp[:-1, :] &= ~mask[1:, :]
    return xm, xp, ym, yp


def rect_perimeter_xy(x0: int, x1: int, y0: int, y1: int) -> List[Tuple[int, int]]:
    points: List[Tuple[int, int]] = []
    points.extend((x, y0) for x in range(x0, x1))
    points.extend((x1, y) for y in range(y0, y1))
    points.extend((x, y1) for x in range(x1, x0, -1))
    points.extend((x0, y) for y in range(y1, y0, -1))
    return points


def write_z_rect(
    writer: BinarySTLWriter, coord: CoordinateMap, sign: int, z: int,
    y0: int, y1: int, x0: int, x1: int, conforming: bool,
) -> None:
    if hasattr(writer, "add_grid_rect"):
        writer.add_grid_rect(2, sign, z, x0, x1, y0, y1)
        return
    normal = (0.0, 0.0, float(sign))
    if not conforming:
        writer.write_quad(
            coord.xyz(x0, y0, z), coord.xyz(x1, y0, z),
            coord.xyz(x1, y1, z), coord.xyz(x0, y1, z), normal,
        )
        return
    perimeter = rect_perimeter_xy(x0, x1, y0, y1)
    center = coord.xyz((x0 + x1) / 2.0, (y0 + y1) / 2.0, z)
    for i, point in enumerate(perimeter):
        nxt = perimeter[(i + 1) % len(perimeter)]
        writer.write_triangle(center, coord.xyz(point[0], point[1], z), coord.xyz(nxt[0], nxt[1], z), normal)


def rect_perimeter_ab(a0: int, a1: int, b0: int, b1: int) -> List[Tuple[int, int]]:
    points: List[Tuple[int, int]] = []
    points.extend((a, b0) for a in range(a0, a1))
    points.extend((a1, b) for b in range(b0, b1))
    points.extend((a, b1) for a in range(a1, a0, -1))
    points.extend((a0, b) for b in range(b1, b0, -1))
    return points


def write_x_rect(
    writer: BinarySTLWriter, coord: CoordinateMap, sign: int, x_boundary: int,
    y0: int, y1: int, z0: int, z1: int, conforming: bool,
) -> None:
    if hasattr(writer, "add_grid_rect"):
        writer.add_grid_rect(0, sign, x_boundary, y0, y1, z0, z1)
        return
    normal = (float(sign), 0.0, 0.0)
    if not conforming:
        writer.write_quad(
            coord.xyz(x_boundary, y0, z0), coord.xyz(x_boundary, y1, z0),
            coord.xyz(x_boundary, y1, z1), coord.xyz(x_boundary, y0, z1), normal,
        )
        return
    perimeter = rect_perimeter_ab(y0, y1, z0, z1)
    center = coord.xyz(x_boundary, (y0 + y1) / 2.0, (z0 + z1) / 2.0)
    for i, point in enumerate(perimeter):
        nxt = perimeter[(i + 1) % len(perimeter)]
        writer.write_triangle(
            center,
            coord.xyz(x_boundary, point[0], point[1]),
            coord.xyz(x_boundary, nxt[0], nxt[1]),
            normal,
        )


def write_y_rect(
    writer: BinarySTLWriter, coord: CoordinateMap, sign: int, y_boundary: int,
    x0: int, x1: int, z0: int, z1: int, conforming: bool,
) -> None:
    if hasattr(writer, "add_grid_rect"):
        writer.add_grid_rect(1, sign, y_boundary, x0, x1, z0, z1)
        return
    normal = (0.0, float(sign), 0.0)
    if not conforming:
        writer.write_quad(
            coord.xyz(x0, y_boundary, z0), coord.xyz(x1, y_boundary, z0),
            coord.xyz(x1, y_boundary, z1), coord.xyz(x0, y_boundary, z1), normal,
        )
        return
    perimeter = rect_perimeter_ab(x0, x1, z0, z1)
    center = coord.xyz((x0 + x1) / 2.0, y_boundary, (z0 + z1) / 2.0)
    for i, point in enumerate(perimeter):
        nxt = perimeter[(i + 1) % len(perimeter)]
        writer.write_triangle(
            center,
            coord.xyz(point[0], y_boundary, point[1]),
            coord.xyz(nxt[0], y_boundary, nxt[1]),
            normal,
        )


def update_active_x(
    writer: BinarySTLWriter,
    coord: CoordinateMap,
    sign: int,
    current: Iterable[Tuple[int, int, int]],
    active: Dict[Tuple[int, int, int], int],
    layer_idx: int,
    conforming: bool,
) -> None:
    current_set = set(current)
    for key in active.keys() - current_set:
        start = active.pop(key)
        x, y0, y1 = key
        boundary = x if sign < 0 else x + 1
        write_x_rect(writer, coord, sign, boundary, y0, y1, start, layer_idx, conforming)
    for key in current_set - active.keys():
        active[key] = layer_idx


def update_active_y(
    writer: BinarySTLWriter,
    coord: CoordinateMap,
    sign: int,
    current: Iterable[Tuple[int, int, int]],
    active: Dict[Tuple[int, int, int], int],
    layer_idx: int,
    conforming: bool,
) -> None:
    current_set = set(current)
    for key in active.keys() - current_set:
        start = active.pop(key)
        y, x0, x1 = key
        boundary = y if sign < 0 else y + 1
        write_y_rect(writer, coord, sign, boundary, x0, x1, start, layer_idx, conforming)
    for key in current_set - active.keys():
        active[key] = layer_idx


def flush_active_x(
    writer: BinarySTLWriter, coord: CoordinateMap, sign: int,
    active: Dict[Tuple[int, int, int], int], end_layer: int, conforming: bool,
) -> None:
    for (x, y0, y1), start in list(active.items()):
        boundary = x if sign < 0 else x + 1
        write_x_rect(writer, coord, sign, boundary, y0, y1, start, end_layer, conforming)
    active.clear()


def flush_active_y(
    writer: BinarySTLWriter, coord: CoordinateMap, sign: int,
    active: Dict[Tuple[int, int, int], int], end_layer: int, conforming: bool,
) -> None:
    for (y, x0, x1), start in list(active.items()):
        boundary = y if sign < 0 else y + 1
        write_y_rect(writer, coord, sign, boundary, x0, x1, start, end_layer, conforming)
    active.clear()


@njit(cache=True,nogil=True)
def _bjt_runs_rows(mask):
    count=0
    h,w=mask.shape
    for y in range(h):
        for x in range(w):
            if mask[y,x] and (x==0 or not mask[y,x-1]): count+=1
    out=np.empty((count,3),np.int64);idx=0
    for y in range(h):
        x=0
        while x<w:
            if not mask[y,x]: x+=1;continue
            begin=x
            while x<w and mask[y,x]: x+=1
            out[idx,0]=y;out[idx,1]=begin;out[idx,2]=x;idx+=1
    return out


@njit(cache=True,nogil=True)
def _bjt_rectangles(mask):
    runs=_bjt_runs_rows(mask)
    out=np.empty((len(runs),4),np.int64)
    # Row-run interval identity only, identical to original greedy merge.
    active=_aio_nb_Dict.empty(_BJT_RUN_KEY,_aio_nb_types.int64)
    count=0;pos=0
    for y in range(mask.shape[0]):
        current=_aio_nb_Dict.empty(_BJT_RUN_KEY,_aio_nb_types.int64)
        while pos<len(runs) and runs[pos,0]==y:
            key=(runs[pos,1],runs[pos,2]);current[key]=active.get(key,np.int64(y));pos+=1
        for key,start in active.items():
            if key not in current:
                out[count,0]=start;out[count,1]=y;out[count,2]=key[0];out[count,3]=key[1];count+=1
        active=current
    for key,start in active.items():
        out[count,0]=start;out[count,1]=mask.shape[0];out[count,2]=key[0];out[count,3]=key[1];count+=1
    return out[:count]


_BJT_RUN_KEY=_aio_nb_types.UniTuple(_aio_nb_types.int64,2)


def greedy_rectangles(mask):
    return (tuple(int(v) for v in row) for row in _bjt_rectangles(np.ascontiguousarray(mask)))


def x_runs_by_y(mask):
    return (tuple(int(v) for v in row) for row in _bjt_runs_rows(np.ascontiguousarray(mask)))


def y_runs_by_x(mask):
    return (tuple(int(v) for v in row) for row in _bjt_runs_rows(np.ascontiguousarray(mask.T)))


_BJT_ENDPOINT_DTYPE=np.dtype([('line','<u8'),('position','<i8')])


@njit(cache=True,nogil=True)
def _bjt_pack_line(direction, p, shifts, coord_bits):
    key=np.uint64(direction)<<np.uint64(coord_bits)
    for axis in range(3):
        if axis!=direction: key|=np.uint64(p[axis])<<np.uint64(shifts[axis])
    return key


@njit(cache=True,nogil=True)
def _bjt_rect_corners(row):
    axis=int(row[0]);other=np.empty(2,np.int64);j=0
    for k in range(3):
        if k!=axis:other[j]=k;j+=1
    u=other[0];v=other[1]
    pts=np.zeros((4,3),np.int64);pts[:,axis]=row[2]
    pts[0,u]=row[3];pts[0,v]=row[5]
    pts[1,u]=row[4];pts[1,v]=row[5]
    pts[2,u]=row[4];pts[2,v]=row[6]
    pts[3,u]=row[3];pts[3,v]=row[6]
    return pts


@njit(cache=True,nogil=True)
def _bjt_fill_endpoints(rects, result, shifts, coord_bits):
    for i in range(len(rects)):
        pts=_bjt_rect_corners(rects[i])
        for e in range(4):
            a=pts[e];b=pts[(e+1)%4];direction=0
            for k in range(3):
                if a[k]!=b[k]:direction=k
            key=_bjt_pack_line(direction,a,shifts,coord_bits)
            for j in range(2):
                pos=i*8+e*2+j
                result[pos]['line']=key
                result[pos]['position']=a[direction] if j==0 else b[direction]


@njit(cache=True,nogil=True)
def _bjt_find_endpoint(lines,positions,key,value):
    lo=0;hi=len(lines)
    while lo<hi:
        mid=(lo+hi)//2
        if lines[mid]<key or (lines[mid]==key and positions[mid]<value):lo=mid+1
        else:hi=mid
    return lo


@njit(cache=True,nogil=True)
def _bjt_rect_triangle_count(row,lines,positions,shifts,coord_bits):
    pts=_bjt_rect_corners(row);n=0
    for e in range(4):
        a=pts[e];b=pts[(e+1)%4];direction=0
        for k in range(3):
            if a[k]!=b[k]:direction=k
        key=_bjt_pack_line(direction,a,shifts,coord_bits)
        lo=_bjt_find_endpoint(lines,positions,key,min(a[direction],b[direction]))
        hi=_bjt_find_endpoint(lines,positions,key,max(a[direction],b[direction]))
        n+=hi-lo
    return 2 if n==4 else n


@njit(cache=True,nogil=True)
def _bjt_stitch_rectangles(rects,lines,positions,shifts,coord_bits):
    count=0
    for row in rects:count+=_bjt_rect_triangle_count(row,lines,positions,shifts,coord_bits)
    out=np.empty((count,3,3),np.int64);idx=0
    for row in rects:
        pts=_bjt_rect_corners(row)
        ntri=_bjt_rect_triangle_count(row,lines,positions,shifts,coord_bits)
        axis=int(row[0]);expected=int(row[1])
        # Ascending coordinate plane order has -Y normal, +X/+Z normal.
        reverse=(expected!=(-1 if axis==1 else 1))
        if ntri==2:
            for j in range(2):
                out[idx,0]=2*pts[0]
                out[idx,1]=2*pts[j+1 if not reverse else j+2]
                out[idx,2]=2*pts[j+2 if not reverse else j+1];idx+=1
            continue
        center=pts[0]+pts[2]  # doubled coordinates; face center stays in exact plane
        for e in range(4):
            a=pts[e];b=pts[(e+1)%4];direction=0
            for k in range(3):
                if a[k]!=b[k]:direction=k
            key=_bjt_pack_line(direction,a,shifts,coord_bits)
            lo=_bjt_find_endpoint(lines,positions,key,min(a[direction],b[direction]))
            hi=_bjt_find_endpoint(lines,positions,key,max(a[direction],b[direction]))
            increasing=a[direction]<b[direction]
            for j in range(lo,hi):
                aa=2*a.copy();bb=2*a.copy()
                aa[direction]=2*positions[j if increasing else hi-(j-lo)]
                bb[direction]=2*positions[j+1 if increasing else hi-(j-lo)-1]
                out[idx,0]=center
                out[idx,1]=bb if reverse else aa
                out[idx,2]=aa if reverse else bb;idx+=1
    return out


@njit(cache=True,nogil=True)
def _bjt57_boundary(row,lines,positions,shifts,total):
    pts=_bjt_rect_corners(row);n=0
    for e in range(4):
        a=pts[e];b=pts[(e+1)%4];axis=0
        for k in range(3):
            if a[k]!=b[k]:axis=k
        key=_bjt_pack_line(axis,a,shifts,total)
        n+=_bjt_find_endpoint(lines,positions,key,max(a[axis],b[axis]))-_bjt_find_endpoint(lines,positions,key,min(a[axis],b[axis]))
    ring=np.empty((n,3),np.int64);idx=0
    for e in range(4):
        a=pts[e];b=pts[(e+1)%4];axis=0
        for k in range(3):
            if a[k]!=b[k]:axis=k
        key=_bjt_pack_line(axis,a,shifts,total)
        lo=_bjt_find_endpoint(lines,positions,key,min(a[axis],b[axis]));hi=_bjt_find_endpoint(lines,positions,key,max(a[axis],b[axis]))
        for j in range(lo,hi):
            ring[idx]=a;ring[idx,axis]=positions[j if a[axis]<b[axis] else hi-(j-lo)];idx+=1
    return ring


@njit(cache=True,nogil=True)
def _bjt57_cross(a,b,c,u,v):
    return (b[u]-a[u])*(c[v]-a[v])-(b[v]-a[v])*(c[u]-a[u])


@njit(cache=True,nogil=True)
def _bjt57_stitch(rects,lines,positions,shifts,total):
    # Strictly convex ears, retaining every collinear shared edge vertex.
    # Grid span is restricted by caller, so all integer cross products fit int64.
    rings=[];count=0
    for row in rects:
        p=_bjt57_boundary(row,lines,positions,shifts,total);rings.append(p);count+=len(p)-2
    out=np.empty((count,3,3),np.int64);idx=0
    for r in range(len(rects)):
        row=rects[r];p=rings[r];n=len(p);axis=int(row[0]);u=0;v=1
        if axis==0:u=1;v=2
        elif axis==1:u=0;v=2
        reverse=(int(row[1])!=(-1 if axis==1 else 1))
        active=np.arange(n,dtype=np.int64);left=n
        while left>3:
            found=False
            for j in range(left):
                ia=active[(j+left-1)%left];ib=active[j];ic=active[(j+1)%left]
                a=p[ia];b=p[ib];c=p[ic]
                if _bjt57_cross(a,b,c,u,v)<=0:continue
                blocked=False
                for k in range(left):
                    ip=active[k]
                    if ip==ia or ip==ib or ip==ic:continue
                    q=p[ip]
                    if (_bjt57_cross(a,b,q,u,v)>=0 and _bjt57_cross(b,c,q,u,v)>=0 and _bjt57_cross(c,a,q,u,v)>=0):
                        blocked=True;break
                if blocked:continue
                out[idx,0]=2*a;out[idx,1]=2*(c if reverse else b);out[idx,2]=2*(b if reverse else c);idx+=1
                for k in range(j,left-1):active[k]=active[k+1]
                left-=1;found=True;break
            if not found:raise ValueError('exact rectangle triangulation failed')
        a=p[active[0]];b=p[active[1]];c=p[active[2]]
        if _bjt57_cross(a,b,c,u,v)<=0:raise ValueError('degenerate final rectangle triangle')
        out[idx,0]=2*a;out[idx,1]=2*(c if reverse else b);out[idx,2]=2*(b if reverse else c);idx+=1
    return out


@njit(cache=True,nogil=True)
def _bjt57_merge_block(a,b,out,last_line,last_pos,have_last):
    i=0;j=0;n=0
    while i<len(a) and j<len(b) and n<len(out):
        use_a=a[i]['line']<b[j]['line'] or (a[i]['line']==b[j]['line'] and a[i]['position']<=b[j]['position'])
        if use_a:line=a[i]['line'];pos=a[i]['position'];i+=1
        else:line=b[j]['line'];pos=b[j]['position'];j+=1
        if not have_last or line!=last_line or pos!=last_pos:
            out[n]['line']=line;out[n]['position']=pos;n+=1;last_line=line;last_pos=pos;have_last=True
    return i,j,n,last_line,last_pos,have_last


def _bjt57_merge_files(pa,pb,target,block,cancel):
    output=np.empty(2*block,_BJT_ENDPOINT_DTYPE)
    with open(pa,'rb') as fa,open(pb,'rb') as fb,open(target,'wb') as dest:
        a=np.fromfile(fa,_BJT_ENDPOINT_DTYPE,count=block);b=np.fromfile(fb,_BJT_ENDPOINT_DTYPE,count=block)
        last_line=np.uint64(0);last_pos=np.int64(0);have=False
        while len(a) and len(b):
            check_cancel(cancel)
            i,j,n,last_line,last_pos,have=_bjt57_merge_block(a,b,output,last_line,last_pos,have)
            output[:n].tofile(dest);a=a[i:];b=b[j:]
            if not len(a):a=np.fromfile(fa,_BJT_ENDPOINT_DTYPE,count=block)
            if not len(b):b=np.fromfile(fb,_BJT_ENDPOINT_DTYPE,count=block)
        remaining,source=(a,fa) if len(a) else (b,fb)
        while len(remaining):
            check_cancel(cancel)
            if have and remaining[0]['line']==last_line and remaining[0]['position']==last_pos:remaining=remaining[1:]
            if len(remaining):remaining.tofile(dest);last_line=remaining[-1]['line'];last_pos=remaining[-1]['position'];have=True
            remaining=np.fromfile(source,_BJT_ENDPOINT_DTYPE,count=block)


def _bjt57_endpoints(rects,shifts,total,budget,folder,cancel):
    # Temporary paths belong to this writer only. Sorted runs use bounded arrays.
    chunk=max(1,int(budget)//1024);runs=[];serial=0
    for start in range(0,len(rects),chunk):
        check_cancel(cancel)
        endpoints=np.empty(8*min(chunk,len(rects)-start),_BJT_ENDPOINT_DTYPE)
        _bjt_fill_endpoints(rects[start:start+chunk],endpoints,shifts,total)
        endpoints=np.unique(endpoints)
        path=folder/f'sort_{serial:06d}.bin';serial+=1;endpoints.tofile(path);runs.append(path)
    block=max(64,min(65536,int(budget)//256))
    while len(runs)>1:
        merged=[]
        for i in range(0,len(runs),2):
            if i+1==len(runs):merged.append(runs[i]);continue
            target=folder/f'sort_{serial:06d}.bin';serial+=1
            _bjt57_merge_files(runs[i],runs[i+1],target,block,cancel)
            runs[i].unlink();runs[i+1].unlink();merged.append(target)
        runs=merged
    return np.memmap(runs[0],dtype=_BJT_ENDPOINT_DTYPE,mode='r')


def _bjt57_budget():
    available=_bjt_memory_available()
    if available<64*1024**2:raise MemoryError('정밀 메시 생성에 필요한 최소 작업 RAM이 부족합니다.')
    return int(min(512*1024**2,available*.12))


@njit(cache=True,nogil=True)
def _bjt57_batch_end(rects,start,lines,positions,shifts,total,max_q):
    end=start;count=0
    while end<len(rects) and end-start<4096:
        upper=_bjt_rect_triangle_count(rects[end],lines,positions,shifts,total)
        if upper>max_q:raise MemoryError('single rectangle exceeds triangle workspace budget')
        if count+upper>max_q:break
        count+=upper;end+=1
    return end


@njit(cache=True,nogil=True)
def _bjt57_side_step(active,runs,z,axis,sign,shift):
    following=np.empty((len(runs),4),np.int64)
    done=np.empty((len(active),7),np.int64);i=0;j=0;n=0
    while i<len(active) or j<len(runs):
        comparison=0
        if i==len(active):comparison=1
        elif j==len(runs):comparison=-1
        else:
            for k in range(3):
                value=runs[j,k]+(shift if k==0 else 0)
                if active[i,k]<value:comparison=-1;break
                if active[i,k]>value:comparison=1;break
        if comparison<=0:
            if comparison==0:
                following[j]=active[i];j+=1
            else:
                done[n,0]=axis;done[n,1]=sign;done[n,2]=active[i,0]
                done[n,3]=active[i,1];done[n,4]=active[i,2];done[n,5]=active[i,3];done[n,6]=z;n+=1
            i+=1
        else:
            following[j,0]=runs[j,0]+shift;following[j,1]=runs[j,1];following[j,2]=runs[j,2];following[j,3]=z;j+=1
    return following,done[:n]


@njit(cache=True,nogil=True)
def _bjt57_z_rects(rectangles,z,sign):
    out=np.empty((len(rectangles),7),np.int64)
    for i in range(len(rectangles)):
        out[i,0]=2;out[i,1]=sign;out[i,2]=z
        out[i,3]=rectangles[i,2];out[i,4]=rectangles[i,3];out[i,5]=rectangles[i,0];out[i,6]=rectangles[i,1]
    return out


class _GridRectWriter:
    """Collect merged rectangles, then stitch actual shared endpoints once.

    Every emitted triangle lies exactly in the source rectangle. No voxel is
    resampled, no physical dimension is relaxed, and no smoothing is used.
    """
    def __init__(self,path,coord,max_triangles,cancel_event):
        self.final_path=Path(path);self.coord=coord;self.limit=max_triangles;self.cancel=cancel_event
        self.tri_count=0;self.rect_count=0;self._closed=False
        self._temp=tempfile.TemporaryDirectory(prefix='bjt_rect_')
        self._path=Path(self._temp.name)/'rectangles.bin'
        self._f=open(self._path,'wb',buffering=1024*1024)
        self._buffer=[];self._bounds=np.zeros(3,np.int64)
    def add_grid_rect(self,axis,sign,plane,u0,u1,v0,v1):
        check_cancel(self.cancel)
        self._buffer.append((axis,sign,plane,u0,u1,v0,v1))
        self.rect_count+=1;self.tri_count=2*self.rect_count
        if self.limit is not None and self.tri_count>self.limit:
            raise RuntimeError(f'Triangle 제한 초과: 최소 {self.tri_count:,} > {self.limit:,}')
        if len(self._buffer)>=8192:self._flush()

    def _flush(self):
        if not self._buffer:
            return
        if shutil.disk_usage(self._temp.name).free < len(self._buffer) * 56 + 16 * 1024**2:
            raise OSError('정밀 메시 임시 디스크 공간이 부족합니다.')
        data = np.asarray(self._buffer, np.int64)
        for axis in range(3):
            rows = data[data[:, 0] == axis]
            if not len(rows):
                continue
            other = [a for a in range(3) if a != axis]
            self._bounds[axis] = max(self._bounds[axis], int(rows[:, 2].max()))
            self._bounds[other[0]] = max(self._bounds[other[0]], int(rows[:, 4].max()))
            self._bounds[other[1]] = max(self._bounds[other[1]], int(rows[:, 6].max()))
        data.tofile(self._f)
        self._buffer.clear()

    def close(self,success):
        if self._closed:return
        writer=None;rects=None;endpoints=None
        try:
            if not success:return
            self._flush();self._f.close()
            if not self.rect_count:raise ValueError('재료 표면이 없습니다.')
            bits=[max(1,int(v).bit_length()) for v in self._bounds];total=sum(bits)
            if total>61:raise OverflowError('정밀 경계 key 좌표 범위를 초과했습니다.')
            shifts=np.array([bits[1]+bits[2],bits[2],0],np.int64)
            rects=np.memmap(self._path,dtype=np.int64,mode='r',shape=(self.rect_count,7))
            budget=_bjt57_budget();disk_mode=self.rect_count*600>budget
            if disk_mode:
                required=self.rect_count*8*_BJT_ENDPOINT_DTYPE.itemsize*3+64*1024**2
                if shutil.disk_usage(self._temp.name).free<required:raise OSError('경계 외부 정렬용 디스크 공간이 부족합니다.')
                endpoints=_bjt57_endpoints(rects,shifts,total,budget,Path(self._temp.name),self.cancel)
                lines=endpoints['line'];positions=endpoints['position']
            else:
                e=np.empty(8*self.rect_count,_BJT_ENDPOINT_DTYPE);_bjt_fill_endpoints(rects,e,shifts,total)
                position_bits=max(bits)
                if total+2+position_bits<=64:
                    packed=(e['line']<<np.uint64(position_bits))|e['position'].astype(np.uint64);del e
                    packed=np.unique(packed)
                    lines=np.ascontiguousarray(packed>>np.uint64(position_bits));positions=np.ascontiguousarray((packed&np.uint64((1<<position_bits)-1)).astype(np.int64));del packed
                else:
                    e=np.unique(e);lines=np.ascontiguousarray(e['line']);positions=np.ascontiguousarray(e['position']);del e
            check_cancel(self.cancel)
            writer=BinarySTLWriter(self.final_path,header='BJT 5.7 lossless greedy voxel; exact shared edges; bounded sorting')
            # Bound emitted triangle arrays too. One exceptional rectangle must fit.
            max_q=max(64,budget//512);start=0;emitted=0
            while start<self.rect_count:
                check_cancel(self.cancel)
                end=_bjt57_batch_end(rects,start,lines,positions,shifts,total,max_q)
                if max(bits)<=26:
                    q=_bjt57_stitch(rects[start:end],lines,positions,shifts,total)
                else:
                    q=_bjt_stitch_rectangles(rects[start:end],lines,positions,shifts,total)
                if shutil.disk_usage(self.final_path.parent).free<len(q)*50+16*1024**2:raise OSError('STL 출력 공간이 부족합니다.')
                _bjt_write_grid_triangle_soup(writer,q,self.coord,max_triangles=self.limit,cancel_event=self.cancel)
                emitted+=len(q);start=end
            self.tri_count=writer.tri_count;writer.close(success=True)
            _BJT_STAGE_LOCAL.exact_streaming={'mode':'external sort' if disk_mode else 'RAM sort','rectangle_count':self.rect_count,'endpoint_count':len(lines),'working_array_budget_bytes':budget,'triangles':self.tri_count,'geometry':'exact original voxel surface; no gaps, smoothing or decimation','resident_memory_limit_enforced':False}
        except BaseException:
            if writer is not None:writer.close(success=False)
            raise
        finally:
            if not self._f.closed:self._f.close()
            if endpoints is not None:endpoints._mmap.close()
            if rects is not None:rects._mmap.close()
            self._temp.cleanup();self._closed=True

    def add_rectangles(self,rects):
        check_cancel(self.cancel)
        if not len(rects):return
        self._flush()
        self.rect_count+=len(rects);self.tri_count=2*self.rect_count
        if self.limit is not None and self.tri_count>self.limit:raise RuntimeError('Triangle 제한 초과: 원본 정보 보존에 필요한 면 수가 제한보다 큽니다.')
        if shutil.disk_usage(self._temp.name).free<rects.nbytes+16*1024**2:raise OSError('메시 임시 디스크 공간이 부족합니다.')
        for axis in range(3):
            rows=rects[rects[:,0]==axis]
            if not len(rows):continue
            other=[a for a in range(3) if a!=axis]
            self._bounds[axis]=max(self._bounds[axis],int(rows[:,2].max()))
            self._bounds[other[0]]=max(self._bounds[other[0]],int(rows[:,4].max()))
            self._bounds[other[1]]=max(self._bounds[other[1]],int(rows[:,6].max()))
        rects.tofile(self._f)


def _reconstruct_compatible_surface(
    params: Params,
    items: Sequence[LayerItem],
    bbox: BBox,
    grid: ModelingGrid,
    resolved: ResolvedBinary,
    log: Logger,
    cancel_event: threading.Event,
    mask_store: Optional[PackedMaskStore] = None,
) -> Tuple[int, int]:
    """픽셀/레이어 복셀 경계를 변경하지 않는 기존 Streaming 복원."""
    zsp = params.layer_thickness_mm
    coord = CoordinateMap(grid, zsp)
    conforming = False  # stitched shared endpoints are handled once at export
    if conforming:
        log.write("WARNING: 호환성 우선은 픽셀/레이어 경계마다 triangle을 분할하므로 복잡한 격자에서 매우 느릴 수 있습니다.")
        log.write("         원본 정보 보존과 일반 슬라이서 사용 목적이면 '고속 병합'을 권장합니다.")

    prev = np.zeros((grid.height, grid.width), dtype=bool)
    total = bbox.layers
    writer = _GridRectWriter(params.output_stl, coord, params.max_triangles, cancel_event)
    material_voxels = 0
    identical_consecutive_layers = 0

    active_xm: Dict[Tuple[int, int, int], int] = {}
    active_xp: Dict[Tuple[int, int, int], int] = {}
    active_ym: Dict[Tuple[int, int, int], int] = {}
    active_yp: Dict[Tuple[int, int, int], int] = {}

    workers = max(1, params.workers)
    max_pending = max(workers, 2)
    pending: Dict[int, Future] = {}
    next_submit = 0
    start_mesh = time.time()
    last_progress_push = 0.0

    def push_layer_progress(local_z: int, stage_fraction: float, stage_text: str) -> None:
        """긴 단일 레이어에서도 멈춘 것처럼 보이지 않도록 단계 진행을 표시."""
        nonlocal last_progress_push
        now = time.time()
        if now - last_progress_push < 0.20 and stage_fraction < 0.99:
            return
        base_layers = float(local_z)
        percent = 20.0 + 78.0 * (base_layers + max(0.0, min(0.99, stage_fraction))) / max(1, total)
        elapsed = now - start_mesh
        completed = max(1e-6, base_layers + max(0.0, stage_fraction))
        remain = elapsed / completed * max(0.0, total - completed)
        log.progress(
            percent,
            f"레이어 {local_z+1:,}/{total:,} · {stage_text} | triangles={writer.tri_count:,} | ETA {format_seconds(remain)}",
        )
        last_progress_push = now

    def submit_more(executor: ThreadPoolExecutor) -> None:
        nonlocal next_submit
        while next_submit < total and len(pending) < max_pending:
            absolute = bbox.zmin + next_submit
            if mask_store is not None:
                pending[next_submit] = executor.submit(
                    load_cached_model_mask, mask_store, absolute, bbox, grid,
                )
            else:
                pending[next_submit] = executor.submit(
                    load_model_mask, items[absolute], bbox, resolved, grid,
                )
            next_submit += 1

    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            submit_more(executor)
            for local_z in range(total):
                check_writer_cancel(cancel_event)
                future = pending.pop(local_z)
                curr = future.result()
                submit_more(executor)
                material_voxels += int(np.count_nonzero(curr))
                push_layer_progress(local_z, 0.08, "이미지 로드 완료")

                # 연속 레이어가 완전히 같으면 새 상·하면도 없고 기존 측면이
                # 그대로 Z 방향으로 연장됩니다. 비싼 경계/Run 계산을 모두 생략합니다.
                if np.array_equal(curr, prev):
                    identical_consecutive_layers += 1
                    processed = local_z + 1
                    if processed == 1 or processed % 10 == 0 or processed == total:
                        elapsed = time.time() - start_mesh
                        remain = elapsed / max(1, processed) * (total - processed)
                        percent = 20.0 + 78.0 * processed / total
                        log.progress(
                            percent,
                            f"원본 표면 생성 {processed:,}/{total:,} | 동일층 생략 {identical_consecutive_layers:,} | ETA {format_seconds(remain)}",
                        )
                    continue

                bottom = curr & ~prev
                top = prev & ~curr
                push_layer_progress(local_z, 0.18, "상·하면 변화 계산")
                if np.any(bottom):
                    for y0, y1, x0, x1 in greedy_rectangles(bottom):
                        write_z_rect(writer, coord, -1, local_z, y0, y1, x0, x1, conforming)
                if np.any(top):
                    for y0, y1, x0, x1 in greedy_rectangles(top):
                        write_z_rect(writer, coord, +1, local_z, y0, y1, x0, x1, conforming)
                push_layer_progress(local_z, 0.46, "상·하면 STL 기록")

                xm, xp, ym, yp = side_masks(curr)
                push_layer_progress(local_z, 0.60, "측면 경계 계산")
                update_active_x(writer, coord, -1, y_runs_by_x(xm), active_xm, local_z, conforming)
                update_active_x(writer, coord, +1, y_runs_by_x(xp), active_xp, local_z, conforming)
                update_active_y(writer, coord, -1, x_runs_by_y(ym), active_ym, local_z, conforming)
                update_active_y(writer, coord, +1, x_runs_by_y(yp), active_yp, local_z, conforming)
                push_layer_progress(local_z, 0.92, "측면 병합·기록")
                prev = curr

                if params.max_triangles is not None and writer.tri_count > params.max_triangles:
                    raise RuntimeError(
                        f"Triangle 제한 초과: {writer.tri_count:,} > {params.max_triangles:,}\n"
                        "제한을 늘리거나 원본 충실형의 '고속 병합'을 사용하세요."
                    )

                processed = local_z + 1
                if processed == 1 or processed % 10 == 0 or processed == total:
                    elapsed = time.time() - start_mesh
                    remain = elapsed / max(1, processed) * (total - processed)
                    percent = 20.0 + 78.0 * processed / total
                    log.progress(percent, f"원본 표면 생성 {processed:,}/{total:,} | ETA {format_seconds(remain)}")
                    if processed % 50 == 0 or processed == total:
                        log.write(
                            f"레이어 {processed:,}/{total:,} | triangles={writer.tri_count:,} | "
                            f"활성 측면={len(active_xm)+len(active_xp)+len(active_ym)+len(active_yp):,}"
                        )

        if np.any(prev):
            for y0, y1, x0, x1 in greedy_rectangles(prev):
                write_z_rect(writer, coord, +1, total, y0, y1, x0, x1, conforming)

        flush_active_x(writer, coord, -1, active_xm, total, conforming)
        flush_active_x(writer, coord, +1, active_xp, total, conforming)
        flush_active_y(writer, coord, -1, active_ym, total, conforming)
        flush_active_y(writer, coord, +1, active_yp, total, conforming)

        check_writer_cancel(cancel_event)
        if identical_consecutive_layers:
            log.write(
                f"연속 동일 레이어 최적화: {identical_consecutive_layers:,}/{total:,}개 레이어의 경계 재계산 생략"
            )
        writer.close(success=True)
        triangle_count = writer.tri_count
        verify_binary_stl(params.output_stl, triangle_count)
        return triangle_count, material_voxels
    except Exception:
        writer.close(success=False)
        raise


def _bjt57_original_surface(params,items,bbox,grid,resolved,log,cancel_event,mask_store=None):
    if params.mesh_mode!='고속 병합':
        bounded = replace(params, workers=_bjt_workers(params.workers, grid.height * grid.width, 160))
        return _reconstruct_compatible_surface(bounded, items, bbox, grid, resolved, log, cancel_event, mask_store)
    # Conservative layer workspace includes active run arrays and generated rectangles.
    _bjt_workers(1,grid.height*grid.width,160)
    writer=_GridRectWriter(params.output_stl,CoordinateMap(grid,params.layer_thickness_mm),params.max_triangles,cancel_event)
    active=[np.empty((0,4),np.int64) for _ in range(4)]
    previous=np.zeros((grid.height,grid.width),bool);material=0;identical=0
    log.write('정밀 그리디 메싱: Numba 배열 단위 측면 병합 → RAM 예산에 맞춘 경계 정렬 → STL 순차 기록')
    try:
        for z in range(bbox.layers+1):
            check_cancel(cancel_event)
            if z==bbox.layers:current=np.zeros_like(previous)
            elif mask_store is not None:current=load_cached_model_mask(mask_store,bbox.zmin+z,bbox,grid)
            else:current=load_model_mask(items[bbox.zmin+z],bbox,resolved,grid)
            material+=int(np.count_nonzero(current))
            if np.array_equal(current,previous):identical+=1;continue
            writer.add_rectangles(_bjt57_z_rects(_bjt_rectangles(current&~previous),z,-1))
            writer.add_rectangles(_bjt57_z_rects(_bjt_rectangles(previous&~current),z,1))
            masks=side_masks(current)
            for k,(axis,sign,shift) in enumerate([(0,-1,0),(0,1,1),(1,-1,0),(1,1,1)]):
                mask=np.ascontiguousarray(masks[k].T if axis==0 else masks[k])
                runs=_bjt_runs_rows(mask)
                active[k],done=_bjt57_side_step(active[k],runs,z,axis,sign,shift)
                writer.add_rectangles(done)
            previous=current
            if z%10==0 or z==bbox.layers:log.progress(20+77*z/max(1,bbox.layers),f'그리디 면 생성 {min(z+1,bbox.layers)}/{bbox.layers}')
        log.progress(98,'경계 정렬 및 정밀 삼각형 기록')
        writer.close(True)
        verify_binary_stl(params.output_stl,writer.tri_count)
        if getattr(_BJT_STAGE_LOCAL,'exact_streaming',None) is not None:
            _BJT_STAGE_LOCAL.exact_streaming['run_engine']='Numba sorted arrays; no per-face Python dictionary updates'
            _BJT_STAGE_LOCAL.exact_streaming['identical_layer_steps']=identical
        return writer.tri_count,material
    except BaseException:
        writer.close(False);raise
