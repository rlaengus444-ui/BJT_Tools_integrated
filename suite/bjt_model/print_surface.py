"""Rebuild certified layer-center print proxies on the supported print grid."""

from __future__ import annotations

import hashlib
import math
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import shapely as _bjt_shape
from numba import njit
from skimage.measure import find_contours as _bjt_find_contours

from .common import _BJT_STAGE_LOCAL, _bjt_workers, check_cancel
from .stl import BinarySTLWriter, _aio_fast_write_triangle_soup
from .volume import load_cached_model_mask
from .voxel_surface import _bjt_runs_rows


_BJT_PRINT_MODE = '레이어 출력 전용'


@njit(cache=True,nogil=True)
def _bjt_crossings(segments,x0,y0,dx,dy,height):
    count=0
    for seg in segments:
        ya=seg[0,1];yb=seg[1,1]
        if ya==yb:continue
        lo=max(0,int(math.ceil((min(ya,yb)-y0)/dy-.5)))
        hi=min(height,int(math.ceil((max(ya,yb)-y0)/dy-.5)))
        count+=max(0,hi-lo)
    rows=np.empty(count,np.int64);xs=np.empty(count,np.float64);n=0
    for seg in segments:
        xa=seg[0,0];ya=seg[0,1];xb=seg[1,0];yb=seg[1,1]
        if ya==yb:continue
        lo=max(0,int(math.ceil((min(ya,yb)-y0)/dy-.5)))
        hi=min(height,int(math.ceil((max(ya,yb)-y0)/dy-.5)))
        for row in range(lo,hi):
            y=y0+(row+.5)*dy
            if (ya<=y<yb) or (yb<=y<ya):
                rows[n]=row;xs[n]=xa+(y-ya)*(xb-xa)/(yb-ya);n+=1
    return rows[:n],xs[:n]


@njit(cache=True,nogil=True)
def _bjt_pixel_runs_sorted(rows,xs,x0,dx,width):
    result=np.empty((len(rows)//2+1,3),np.int64);n=0;i=0
    while i<len(rows):
        row=rows[i];stop=i+1
        while stop<len(rows) and rows[stop]==row:stop+=1
        unique=np.empty(stop-i,np.float64);nu=0;j=i
        while j<stop:
            k=j+1
            while k<stop and abs(xs[k]-xs[j])<=1e-10:k+=1
            if (k-j)%2:unique[nu]=xs[j];nu+=1
            j=k
        if nu%2:raise ValueError('Odd number of scanline intersections; candidate cannot be certified')
        for j in range(0,nu,2):
            left=max(0,int(math.floor((unique[j]-x0)/dx-.5))+1)
            right=min(width,int(math.ceil((unique[j+1]-x0)/dx-.5)))
            if left>=right:continue
            if n and result[n-1,0]==row and left<=result[n-1,2]:
                result[n-1,2]=max(result[n-1,2],right)
            else:result[n,0]=row;result[n,1]=left;result[n,2]=right;n+=1
        i=stop
    return result[:n]


@njit(cache=True,nogil=True)
def _bjt_gap_has_pixel(p,start,end):
 y0=min(p[start,1],p[end,1]);y1=max(p[start,1],p[end,1])
 for i in range(start,end+1):y0=min(y0,p[i,1]);y1=max(y1,p[i,1])
 hits=np.empty(end-start+1)
 for row in range(int(np.ceil(y0-.5)),int(np.floor(y1-.5))+1):
  y=row+.5;n=0
  for k in range(start,end+1):
   a=p[k];b=p[k+1] if k<end else p[start]
   if min(a[1],b[1])<=y<max(a[1],b[1]):
    x=a[0]+(y-a[1])*(b[0]-a[0])/(b[1]-a[1]);hits[n]=x;n+=1
    if k==end and abs(x-.5-round(x-.5))*abs(b[1]-a[1])/np.sqrt((b[0]-a[0])**2+(b[1]-a[1])**2)<.02:return True
   elif k==end and a[1]==b[1] and y==a[1]:
    if np.ceil(min(a[0],b[0])-.5)<=np.floor(max(a[0],b[0])-.5):return True
  vv=np.sort(hits[:n])
  if n%2:return True
  for k in range(0,n,2):
   if np.ceil(vv[k]-.5+1e-8)<=np.floor(vv[k+1]-.5-1e-8):return True
 return False


@njit(cache=True,nogil=True)
def _bjt_simplify_pixels(p,tol=.85):
 n=len(p);keep=np.zeros(n,np.bool_);keep[0]=True;keep[n-1]=True
 stack=np.empty((n*2,2),np.int64);stack[0,0]=0;stack[0,1]=n-1;top=1
 while top:
  top-=1;a,b=stack[top];dx=p[b,0]-p[a,0];dy=p[b,1]-p[a,1];den=dx*dx+dy*dy
  if b<=a+1:continue
  best=-1.;idx=a+1
  for i in range(a+1,b):
   t=((p[i,0]-p[a,0])*dx+(p[i,1]-p[a,1])*dy)/den if den else 0.
   t=max(0.,min(1.,t));ex=p[i,0]-(p[a,0]+t*dx);ey=p[i,1]-(p[a,1]+t*dy);d=ex*ex+ey*ey
   if d>best:best=d;idx=i
  if best>tol*tol or _bjt_gap_has_pixel(p,a,b):
   keep[idx]=True;stack[top,0]=a;stack[top,1]=idx;top+=1;stack[top,0]=idx;stack[top,1]=b;top+=1
 return p[keep]


@njit(cache=True,nogil=True)
def _bjt_orthogonal_ring(a):
 out=np.empty((len(a)*2,2));n=0
 for i in range(len(a)-1):
  out[n]=a[i];n+=1
  if a[i,0]!=a[i+1,0] and a[i,1]!=a[i+1,1]:
   for j in range(2):out[n,j]=a[i,j] if a[i,j]==round(a[i,j]) else a[i+1,j]
   n+=1
 kept=np.empty((n+1,2));k=0
 for i in range(n):
  prev=out[(i-1)%n];curr=out[i];nex=out[(i+1)%n]
  if (curr[0]-prev[0])*(nex[1]-curr[1])!=(curr[1]-prev[1])*(nex[0]-curr[0]):kept[k]=curr;k+=1
 if k:kept[k]=kept[0];k+=1
 return kept[:k]


def _bjt_polygon_compact(mask):
 rings=_bjt_find_contours(np.pad(mask,1),.5,fully_connected='high')
 if not rings:return _bjt_shape.Polygon()
 ls=[]
 for raw in rings:
  a=np.ascontiguousarray(raw[:,::-1]-.5);simple=_bjt_simplify_pixels(a);ortho=_bjt_orthogonal_ring(a)
  ls.append(ortho if 4<=len(ortho)<=len(simple) else simple)
 return _bjt_shape.orient_polygons(_bjt_shape.build_area(_bjt_shape.node(_bjt_shape.MultiLineString(ls))))


def _bjt_poly_segments(poly):
 rings=_bjt_shape.get_parts(_bjt_shape.get_rings(_bjt_shape.get_parts(poly)))
 if not len(rings):return np.empty((0,2,2))
 xy,ids=_bjt_shape.get_coordinates(rings,return_index=True)
 keep=ids[1:]==ids[:-1]
 return np.stack((xy[:-1][keep],xy[1:][keep]),axis=1)


def _bjt_prism_template(mask, fallback=False):
 if fallback:
  rings=_bjt_find_contours(np.pad(mask,1),.5,fully_connected='low')
  p=_bjt_shape.build_area(_bjt_shape.node(_bjt_shape.MultiLineString([a[:,::-1]-.5 for a in rings]))) if rings else _bjt_shape.Polygon()
  p=_bjt_shape.orient_polygons(p)
 else:p=_bjt_polygon_compact(mask)
 if p.is_empty:return np.empty((0,3,3))
 p=_bjt_shape.orient_polygons(_bjt_shape.set_precision(p.buffer(-1/512,join_style='mitre'),1/4096))
 tri=_bjt_shape.get_parts(_bjt_shape.constrained_delaunay_triangles(p));uv=_bjt_shape.get_coordinates(tri).reshape(-1,4,2)[:,:3]
 cr=(uv[:,1,0]-uv[:,0,0])*(uv[:,2,1]-uv[:,0,1])-(uv[:,1,1]-uv[:,0,1])*(uv[:,2,0]-uv[:,0,0]);uv[cr<0]=uv[cr<0][:,[0,2,1]]
 seg=_bjt_poly_segments(p);out=np.empty((2*len(uv)+2*len(seg),3,3))
 n=len(uv);out[:n,:,:2]=uv[:,[0,2,1]];out[:n,:,2]=0;out[n:2*n,:,:2]=uv;out[n:2*n,:,2]=1
 out[2*n::2,:,:2]=seg[:,[0,1,1]];out[2*n::2,:,2]=[0,0,1]
 out[2*n+1::2,:,:2]=seg[:,[0,1,0]];out[2*n+1::2,:,2]=[0,1,1]
 return out


def reconstruct_print_surface(params,items,bbox,grid,resolved,log,cancel,mask_store=None):
    """Stream closed prismatic print proxies; certify their actual float32 boundary.

    Each output part is exactly P(x,y) times one Z interval. P is checked against
    every source pixel, and every source layer is assigned to one checked part.
    This product certificate covers all layers without repeated slicing of the
    same prism. Independent tests also reslice every layer with Trimesh.
    """
    if not (params.dpi_x==400 and params.dpi_y==400 and params.layer_thickness_mm==.1):
        raise ValueError('레이어 출력 전용은 400 × 400 DPI / 0.1 mm 전용입니다.')
    if mask_store is None:raise ValueError('입력 mask cache가 필요합니다.')
    if max(abs(grid.x_offset_mm),abs(grid.y_offset_mm),grid.physical_width_mm,grid.physical_height_mm)>500:
        raise ValueError('출력 전용 경로의 검증된 float32 좌표 범위는 원점 기준 ±500 mm입니다. 원점/크기를 확인하십시오.')
    workers=_bjt_workers(min(4,params.workers),grid.width*grid.height,256)
    log.write('레이어 출력 전용: 일반 CAD와 다른 메시입니다. 동일 구간을 닫힌 솔리드로 묶고 구간 사이 0.001 mm 간격을 둡니다.')
    log.write('조건: 400 DPI, 0.1 mm 층 중앙, XY/Z 위치·배율 고정, AA/블러/자동 수리/지지대 OFF.')
    representatives=[];keys={};runs=[];previous=None
    for k in range(bbox.layers):
        check_cancel(cancel)
        absolute=bbox.zmin+k
        packed=mask_store.array[absolute,bbox.ymin:bbox.ymax,bbox.xmin//8:(bbox.xmax+7)//8]
        digest=hashlib.sha256(packed.tobytes()).digest()
        pid=None
        # Hash equality is only a lookup: compare the complete packed data.
        for candidate in keys.get(digest,[]):
            other=mask_store.array[representatives[candidate],bbox.ymin:bbox.ymax,bbox.xmin//8:(bbox.xmax+7)//8]
            if np.array_equal(packed,other):pid=candidate;break
        if pid is None:
            pid=len(representatives);representatives.append(absolute);keys.setdefault(digest,[]).append(pid)
        if pid==previous:runs[-1][2]=k+1
        else:runs.append([pid,k,k+1]);previous=pid
    # Small smooth profiles lose time to extra threads; complex contours benefit.
    if grid.width*grid.height<65536:
        peak_runs=0
        for si in sorted({0,len(representatives)//2,len(representatives)-1}):
            check_cancel(cancel)
            probe=load_cached_model_mask(mask_store,representatives[si],bbox,grid)
            peak_runs=max(peak_runs,len(_bjt_runs_rows(probe)))
        workers=min(workers,1 if peak_runs<256 else 2)
    certificate={'mode':'layer_print_proxy','geometry_equal_to_original':False,'profile':{'dpi_x':400,'dpi_y':400,'layer_mm':.1,'sample':'pixel and layer centers','antialias':False},
                 'proof':'exact RLE of actual float32 prism boundary versus every source pixel; product geometry and Z intervals cover every source layer',
                 'template_workers':workers,'unique_masks':len(representatives),'runs':len(runs),'layers_checked':0,'xor_pixels':0,'gap_between_adjacent_runs_mm':.001,
                 'cad_rotation_rescaling_supported':False,'physical_printer_or_chitubox_tested':False}
    writer=None
    with tempfile.TemporaryDirectory(prefix='bjt_print_templates_') as td:
        folder=Path(td)
        def job(pid):
            check_cancel(cancel)
            mask=load_cached_model_mask(mask_store,representatives[pid],bbox,grid)
            count=int(mask.sum());expected=_bjt_runs_rows(mask)
            for fallback in (False,True):
                check_cancel(cancel)
                q=_bjt_prism_template(mask,fallback=fallback)
                try:
                    if len(q):
                        q[:,:,0]=q[:,:,0]*grid.x_pitch_mm+grid.x_offset_mm
                        q[:,:,1]=q[:,:,1]*grid.y_pitch_mm+grid.y_offset_mm
                        q=q.astype(np.float32)
                        if np.any(np.all(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])==0,axis=1)):
                            raise ValueError('float32 퇴화면')
                        z=q[:,:,2];wall=(z[:,0]==0)&(z[:,1]==0)&(z[:,2]==1)
                        boundary=q[wall,:2,:2].astype(np.float64)
                        rows,xs=_bjt_crossings(boundary,grid.x_offset_mm,grid.y_offset_mm,grid.x_pitch_mm,grid.y_pitch_mm,grid.height)
                        if len(xs):
                            cells=(xs-grid.x_offset_mm)/grid.x_pitch_mm-.5
                            if np.any(np.abs(cells-np.rint(cells))<1e-6):
                                raise ValueError('픽셀 경계의 수치 여유 부족')
                        order=np.lexsort((xs,rows));got=_bjt_pixel_runs_sorted(rows[order],xs[order],grid.x_offset_mm,grid.x_pitch_mm,grid.width)
                    else:got=np.empty((0,3),np.int64);boundary=np.empty((0,2,2))
                    if not np.array_equal(got,expected):raise ValueError('전 픽셀 비교 불일치')
                    break
                except ValueError:
                    if fallback:raise ValueError(f'출력 템플릿 {pid+1} 픽셀/수치 검증 실패: 파일을 승격하지 않습니다.')
            # Only unique Y endpoint pairs matter for diagonal intersection stability.
            ypairs=np.unique(boundary[:,:,1],axis=0)
            ypairs=ypairs[ypairs[:,0]!=ypairs[:,1]]
            np.save(folder/f'{pid:08d}_y.npy',ypairs,allow_pickle=False)
            check_cancel(cancel)
            path=folder/f'{pid:08d}.npy'
            if params.max_triangles is not None and len(q)>params.max_triangles:raise RuntimeError('Triangle 제한 초과: 단일 출력 템플릿')
            if shutil.disk_usage(folder).free<workers*q.nbytes+256*1024**2:raise OSError('출력 템플릿 캐시 디스크 공간 부족')
            np.save(path,q,allow_pickle=False)
            return len(q),count,bool(fallback)
        stats={};pending={};nextpid=0
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for pid in range(len(representatives)):
                    check_cancel(cancel)
                    while nextpid<len(representatives) and len(pending)<workers:
                        pending[nextpid]=pool.submit(job,nextpid);nextpid+=1
                    stats[pid]=pending.pop(pid).result()
                    if pid%20==0:log.progress(35+35*(pid+1)/len(representatives),f'픽셀 전수 인증 템플릿 {pid+1:,}/{len(representatives):,}')
            total_tri=sum(stats[pid][0] for pid,lo,hi in runs)
            if not total_tri:raise ValueError('출력 재료가 없습니다.')
            if params.max_triangles is not None and total_tri>params.max_triangles:raise RuntimeError(f'Triangle 제한 초과: {total_tri:,} > {params.max_triangles:,}')
            if total_tri>0xFFFFFFFF:raise OverflowError('STL uint32 triangle limit')
            if shutil.disk_usage(params.output_stl.parent).free<84+50*total_tri+128*1024**2:raise OSError('STL 기록용 디스크 공간이 부족합니다.')
            certificate['fallback_templates']=sum(int(st[2]) for st in stats.values())
            bounds=None
            for fraction in (2**.5-1,3**.5-1,(5**.5-1)/2,math.pi-3):
                alpha=.01*fraction;trial=[];safe=True
                for pid,lo,hi in runs:
                    check_cancel(cancel)
                    lower=np.float32((lo+alpha)*.1);upper=np.float32((hi-(.01-alpha))*.1)
                    if not (lower<(lo+.5)*.1 and upper>(hi-.5)*.1 and lower>=(lo-.5)*.1 and upper<=(hi+.5)*.1):safe=False;break
                    if trial and lower<=trial[-1][1]:safe=False;break
                    ypairs=np.load(folder/f'{pid:08d}_y.npy',allow_pickle=False)
                    if len(ypairs):
                        batch=max(1,min(64,1000000//len(ypairs)))
                        for zfirst in range(lo,hi,batch):
                            check_cancel(cancel)
                            levels=(np.arange(zfirst,min(hi,zfirst+batch),dtype=np.float64)+.5)*.1
                            t=(levels-float(lower))/(float(upper)-float(lower))
                            yy=ypairs[:,0,None]+(ypairs[:,1]-ypairs[:,0])[:,None]*t[None,:]
                            cells=(yy-grid.y_offset_mm)/grid.y_pitch_mm-.5
                            if np.any(np.abs(cells-np.rint(cells))<1e-6):safe=False;break
                    if not safe:break
                    trial.append((lower,upper))
                if safe:bounds=trial;certificate['z_partition_fraction']=float(fraction);break
            if bounds is None:raise ValueError('안정한 Z 분할을 찾지 못했습니다. 출력하지 않습니다.')
            certificate['diagonal_intersection_phase_guard']=True
            writer=BinarySTLWriter(params.output_stl,header='BJT 5.6 PRINT PROXY 400dpi 0.1mm centers ONLY; AA OFF; NOT CAD')
            material=0
            for ri,(pid,lo,hi) in enumerate(runs):
                check_cancel(cancel);material+=stats[pid][1]*(hi-lo)
                if not stats[pid][0]:
                    certificate['layers_checked']+=hi-lo;continue
                q=np.load(folder/f'{pid:08d}.npy',allow_pickle=False)
                lower,upper=bounds[ri]
                if not (lower<(lo+.5)*.1 and upper>(hi-.5)*.1 and lower>=(lo-.5)*.1 and upper<=(hi+.5)*.1):
                    raise ValueError('float32 Z interval does not preserve the source layer assignment')
                q[:,:,2]=np.where(q[:,:,2]==0,lower,upper)
                _aio_fast_write_triangle_soup(writer,q,max_triangles=params.max_triangles,cancel_event=cancel)
                certificate['layers_checked']+=hi-lo
                log.progress(70+27*(ri+1)/len(runs),f'출력 전용 STL {ri+1:,}/{len(runs):,} 구간')
            writer.close(success=True)
            certificate['pixel_positions_covered']=bbox.layers*grid.width*grid.height
            certificate['triangles']=int(writer.tri_count)
            _BJT_STAGE_LOCAL.layer_print_certificate=certificate
            log.write(f"출력 픽셀 인증: {certificate['layers_checked']:,}층, {certificate['pixel_positions_covered']:,}위치, 차이 0")
            return int(writer.tri_count),material
        except BaseException:
            for future in pending.values():future.cancel()
            if writer is not None:writer.close(success=False)
            raise
