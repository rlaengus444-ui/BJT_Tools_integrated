"""Check the actual Studio DnD callback and the pinned child UI with real workbooks."""
import subprocess
import time

import numpy as np
from PIL import Image


def wait(root, test, tool, limit=45):
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        root.update()
        if test():
            return
        time.sleep(.012)
    raise TimeoutError((tool.status_var if hasattr(tool, 'status_var') else tool.status).get())


def verify(root, app, directory):
    from studio_sem import BASE, interpreter, clean_env

    directory = directory.resolve()
    directory.mkdir(exist_ok=True, parents=True)
    app.select_tool('sem')
    root.update()
    wait(root, lambda: 'sem' in app.controllers, app)
    tool = app.controllers['sem']
    target = tool.info
    tool.restore_input_state({'names': ['탄소', 'SiC', 'Si'], 'attach_analysis_images': True})
    source = directory / '=1+1 {한글}.tif'
    pixels = np.tile(np.repeat([1000, 30000, 60000], 16).astype(np.uint16), (32, 1))
    Image.fromarray(pixels).save(source)
    callback = root.tk.splitlist(target.dnd_bind('<<Drop>>'))[0]
    root.tk.call('set', 'semDropValues', (str(source),))
    values = {'%D': root.tk.eval('set semDropValues'), '%W': str(target),
              '%A': 'copy', '%a': 'copy', '%ST': 'DND_Files', '%TT': 'DND_Files', '%T': 'DND_Files'}
    try:
        assert root.tk.call(callback, *(values.get(t, '0') for t in target._subst_format_dnd)) == 'copy'
        assert tool.pending_load and not tool.load_images([source])
        wait(root, lambda: not tool.session or (not tool.is_busy and tool.last_state.get('done')), tool)
        assert tool.ready and tool.last_state['name'] == source.name, tool.status_var.get()
        assert tool.last_state['result_id'] and tool.input_state()['names'][0] == '탄소'
        assert tool.input_state()['attach_analysis_images'] is True
        assert tool.load_images([source, source])
        wait(root, lambda: not tool.session or tool.last_state.get('total') == 2, tool)
        assert tool.ready and not tool.last_state['done'] and not tool.is_busy, tool.last_state
    finally:
        tool.close_window()
        wait(root, lambda: tool.session is None, tool)
    assert tool._closed and not tool._problem, tool.status_var.get()

    script = BASE / 'frozen_validation' / 'studio_sem_verify.py'
    if not script.is_file():
        script = BASE / 'tests' / 'studio_sem_verify.py'
    run = subprocess.run([str(interpreter()), '-I', '-B', '-X', 'utf8', str(script), str(directory)],
                         cwd=BASE, env=clean_env(), timeout=120, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    assert run.returncode == 0 and b'SEM_SESSION_VERIFIED' in run.stdout, run.stdout.decode('utf8', 'replace')
    return dict(passed=True, native_drop=True, roi_16bit=True, xlsx_images=True, batch_statistics=True,
                explicit_batch_start=True, delayed_attachment=True, cancel_close=True)
