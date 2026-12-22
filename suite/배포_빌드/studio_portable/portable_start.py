"""BJT Studio Windows folder build. No environment discovery or installation."""
from pathlib import Path
import os
import sys
import json
import traceback
import multiprocessing

def main():
    base = Path(__file__).resolve().parent
    rt = base.parent/'runtime'
    if not sys.flags.isolated or Path(sys.executable).resolve().parent != rt:
        raise RuntimeError("BJT Studio 실행 파일로 시작하세요.")
    sys.argv[1:] = [os.environ.pop('BJT_STUDIO_ARG'+str(i))
                    for i in range(int(os.environ.pop('BJT_STUDIO_ARGC','0')))]
    sys.path.insert(0, str(base))
    sem = base/'.sem-env/Scripts/python.exe'
    if not sem.is_file() or not (rt/'opengl32.dll').is_file():
        raise RuntimeError("필수 파일이 없습니다. 전체 ZIP을 새 폴더에 압축 해제하세요.")
    os.environ['BJT_SEM_PYTHON'] = str(sem)
    version = json.loads((base/'source_manifest.json').read_text('utf8'))['suite_version']
    os.environ['NUMBA_CACHE_DIR'] = str(Path(os.environ['LOCALAPPDATA'])/'BJT'/('studio'+version.replace('.', '')))
    import suite_runtime, run_suite
    def check():
        from importlib.util import find_spec
        absent = [m for m in ('numpy','scipy','tkinterdnd2','vtk','cv2','PIL','openpyxl',
                  'OCP','numba','matplotlib','imagecodecs','plotly','trimesh','skimage','rtree',
                  'llvmlite','zstandard','manifold3d','fcl') if find_spec(m) is None]
        if absent:
            raise RuntimeError("필수 패키지가 없습니다. " + ', '.join(absent))
    suite_runtime.ensure_runtime = check
    if len(sys.argv)==4 and sys.argv[1]=='--check-studio' and sys.argv[2] in ('save','restore'):
        check()
        import ctypes
        from tkinter import messagebox
        from suite_loader import verify_sources
        from bjt_mesh_native import get_backend
        import studio_sem
        assert all(x['valid'] for x in verify_sources())
        assert get_backend('rust') is not None
        assert studio_sem.interpreter().resolve() == sem.resolve()
        mesa=ctypes.WinDLL(str(rt/'opengl32.dll'))
        def fail(*a,**kw):
            raise RuntimeError(str(a))
        messagebox.showerror=fail
        from frozen_suite_features import run
        report=run(sys.argv[2],Path(sys.argv[3]))
        report.update(native=True, mesa=mesa._name,sem=str(sem))
        print(json.dumps(report,ensure_ascii=False,indent=2))
        return 0 if report['passed'] else 2
    return run_suite.main()

if __name__=='__main__':
    multiprocessing.freeze_support()
    try:
        raise SystemExit(main())
    except Exception:
        if sys.stderr:
            traceback.print_exc()
        else:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None,traceback.format_exc()[-1900:],"BJT Studio",16)
        raise SystemExit(1)
