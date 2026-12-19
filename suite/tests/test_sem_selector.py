"""Synthetic regressions. The real customer images stay outside this repository."""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sources'))
# Preserve the historical regression suite separately from Studio's live SEM tests.
sys.path.insert(0, str(Path(__file__).resolve().parent / 'legacy_1145'))
import sem_1145 as sem
def legacy(suite):
    suite.specs['sem']['controller'] = 'ColorAreaAnalyzerApp'
    return sem


def fixture():
    g = np.full((320,360),110,dtype=np.float32)
    g[30:270,170:290] = 185
    g[30:270,315:320] = 185
    for y in [40,95,150,205,260]:
        cv2.circle(g,(80,y),6,24,-1)
        cv2.circle(g,(140,y),5,185,-1)
    return np.rint(g+np.random.default_rng(1).normal(0,3,g.shape)).astype(np.uint8)


def test_missing_evidence_does_not_rank():
    for a in (np.zeros((12,12),np.uint8),np.full((128,128),120,np.uint8),
              np.tile(np.repeat([90,180],64).astype(np.uint8),(128,1))):
        z,refs,shift,win,reports=sem.select_preprocessing(a)
        assert all(r["reason"] and r["score"] is None for r in reports.values())
        assert win==sem.FALLBACK and not shift
        np.testing.assert_array_equal(z,cv2.fastNlMeansDenoising(a,None,8,7,15))


def test_score_and_veto():
    raw=fixture()
    saved=raw.copy()
    output,refs,shift,win,reports=sem.select_preprocessing(raw)
    np.testing.assert_array_equal(raw,saved)
    assert win in sem.SHORT and not reports[win]["reason"]
    assert reports[win]["score"]==max(r["score"] for r in reports.values() if not r["reason"])
    assert reports[win]["bounds"]==sem.calculate_histogram_valley_thresholds(
        np.bincount(output.ravel(), minlength=256),255)
    meta = reports[win]
    assert meta["boundary"]
    assert meta["score"] == round(float(np.dot(meta["parts"]+meta["boundary"],[25,15,10,20,10,15,5])),2)
    np.testing.assert_array_equal(output,sem._replay_candidate(raw,win,meta,meta["noise_sigma"],lambda:None))
    context=sem._spatial_reference(raw)
    missing_carbon=raw.copy()
    missing_carbon[missing_carbon<55]=110
    assert sem._score_candidate(missing_carbon,0,context)["reason"]
    missing_silicon=raw.copy()
    missing_silicon[:,115:165]=110
    assert sem._score_candidate(missing_silicon,0,context)["reason"]


def test_all_rejected(monkeypatch):
    monkeypatch.setattr(sem, "_score_candidate", lambda *a: dict(reason="invalid",score=99.))
    g=fixture()
    z,refs,shift,win,scores=sem.select_preprocessing(g)
    assert win==sem.FALLBACK and not shift and len(scores)==4
    np.testing.assert_array_equal(z,cv2.fastNlMeansDenoising(g,None,8,7,15))

def test_preview_does_not_change_measurement(tmp_path,monkeypatch):
    from PIL import Image
    from suite_ui import SuiteApp, create_root
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "배포_빌드"))
    from sem_legacy_checks import settle
    root=create_root()
    root.withdraw()
    app=SuiteApp(root,test_mode=True,settings_path=tmp_path/"settings.json")
    try:
        m=legacy(app)
        app.mount_tool("sem",m)
        t=app.controllers["sem"]
        p=tmp_path/"test.png"
        raw=fixture()
        Image.fromarray(raw).save(p)
        t.load_image_from_path(p)
        settle(root,t)
        assert t._winner in m.SHORT and t._processing_used
        def switch(name):
            t._filter_var.set(name)
            t._on_filter()
            settle(root,t)
        switch("끔")
        assert not t._processing_used and t.image_data is t._source_frame
        np.testing.assert_array_equal(raw,t.image_data.array)
        t._for_measure.set(False)
        t._on_filter()
        t.dark_threshold_var.set("25")
        t.bright_threshold_var.set("211")
        settle(root,t)
        import threading
        entered, release = threading.Event(), threading.Event()
        choose=m.select_preprocessing
        def delayed(image, *args):
            entered.set()
            assert release.wait(5)
            return choose(image, *args)
        with monkeypatch.context() as patch:
            patch.setattr(m, "select_preprocessing", delayed)
            t._filter_var.set(m.BEST)
            t._on_filter()
            try:
                assert entered.wait(3)
                t._filter_var.set(m.NLM)
                t._on_filter()
            finally:
                release.set()
            settle(root,t)
            assert t.results and t.image_data is t._source_frame
            assert t._get_threshold_values()[:2]==(25,211)
            assert not t._reports
        for simulate_failure in (False,True):
            switch(m.NLM)
            if simulate_failure:
                def fail(raw,*args):
                    raise ValueError("size")
                monkeypatch.setattr(m,"select_preprocessing",fail)
            switch(m.BEST)
            assert t._selection_failed==simulate_failure
            assert t.results and t.image_data is t._source_frame
            assert t._get_threshold_values()[:2]==(25,211)
    finally:
        app.request_close(confirm=False)



def test_grid_completeness_and_native_parity(monkeypatch):
    g = fixture()
    counts = []
    z, refs, shift, key, reports = sem.select_preprocessing(g, progress=counts.append)
    assert counts == list(range(1, 163))
    for method, meta in reports.items():
        if method == sem.GUIDED:
            assert len(meta['trials']) == 72
            assert {(r['strength'],r['iterations'],r['sharpen']) for r in meta['trials']} == {
                (k,n,a) for k in sem.GUIDE_LEVELS for n in sem.GUIDE_PASSES for a in sem.SHARP_LEVELS}
        else:
            expected = sem.BILATERAL_LEVELS if method == sem.BILATERAL else sem.NLM_LEVELS
            assert {(r['strength'], r['sharpen']) for r in meta['trials']} == {
                (v, a) for v in expected for a in sem.SHARP_LEVELS}
            assert len(meta['trials']) == 30
        valid = [r for r in meta['trials'] if not r["reason"]]
        if valid:
            assert meta['score'] == max(r['score'] for r in valid)
        else:
            assert meta['score'] is None
    if sem._GRID_KERNEL is not None:
        assert reports[key]['rust_calls'] > 0
    assert sem._rank(dict(score=83, change=1, sharpen=.8, strength=10)) < sem._rank(
        dict(score=83, change=2, sharpen=.2, strength=4))
    monkeypatch.setattr(sem, '_GRID_KERNEL', None)
    search = sem._GridSearch()
    assert search.search(np.zeros(256), np.zeros(256)) is None and search.fallback == 1
    monkeypatch.setattr(sem, "SEM_GRID_SHA256", "invalid")
    assert sem._load_grid_kernel() is None


def test_grid_histogram_and_kernel():
    rng = np.random.default_rng(12)
    z = rng.integers(0,256,size=(333,888),dtype=np.uint8)
    histograms = []
    for a in (z, z[2:-2,3:-3], z[::2,::3], np.full((330,555),7,np.uint8)):
        h = sem._grid_histogram(a)
        np.testing.assert_array_equal(h,np.bincount(a.ravel(),minlength=256))
        histograms.append(h)
    for indices, values in [([20,60,100,140],[1]*4),([0,20,240,255],[1,50000,49998,1]),
                            ([1,2,253,254],[1,49999,49999,1]),([5,250],[100,100])]:
        h = np.zeros(256)
        h[indices] = values
        histograms.append(h)
    search = sem._GridSearch()
    for h in histograms:
        assert sem._multi_otsu_3class_bins(h,accelerator=search)==sem._multi_otsu_3class_bins(h)
    if sys.platform == 'win32' and sys.maxsize > 2**32:
        assert search.native > 0
    search.kernel = lambda *args: 900000
    assert search.search(np.zeros(256),np.zeros(256)) is None


def test_nested_histograms_count_each_crop_exactly():
    rng = np.random.default_rng(117)
    for h,w in ((32,128), (63,129), (64,128), (130,169), (333,888)):
        z = rng.integers(0,256,(h,w*2),dtype=np.uint8)[:,::2]
        p = min(h,w)//32
        for counts,pad in zip(sem._nested_histograms(z),(0,max(1,p//2),p)):
            crop = z[pad:h-pad,pad:w-pad]
            np.testing.assert_array_equal(counts, np.bincount(crop.ravel(), minlength=256))


def test_grid_buffers_match_replay_and_do_not_alias():
    raw = fixture()
    search = sem._GridSearch(raw.shape)
    reference = sem._spatial_reference(raw)
    clean = cv2.bilateralFilter(raw,5,20,2)
    for planes in (sem._boost_planes(clean),sem._phase_planes(raw,clean,reference[0])):
        for amount in sem.SHARP_LEVELS:
            expected = sem._render_planes(planes,amount)
            z = search.render(planes,amount)
            np.testing.assert_array_equal(z,expected)
            assert cv2.norm(raw,z,cv2.NORM_L1)/z.size == float(cv2.absdiff(raw,z).mean())
            shift = int(z.min())
            z -= shift
            assert sem._score_candidate(z,shift,reference,search) == sem._score_candidate(z,shift,reference)
            np.testing.assert_array_equal(z,expected-shift)
    # Check ties-to-even, including scalar tails of the OpenCV conversion.
    work = np.arange(255,dtype=np.float32)[None,:] + .5
    planes = (work,np.zeros_like(work),np.zeros_like(work),np.full_like(work,255))
    np.testing.assert_array_equal(sem._GridSearch(work.shape).render(planes,0.),np.rint(work))


def test_parallel_grid_preserves_order_and_cancellation(monkeypatch):
    import threading
    import pytest
    raw = np.tile(fixture(),(2,3))
    # Exercise all six amounts in two methods without repeating a full benchmark.
    monkeypatch.setattr(sem, "NLM_LEVELS", (8,))
    monkeypatch.setattr(sem, "BILATERAL_LEVELS", ())
    monkeypatch.setattr(sem, "GUIDE_LEVELS", ())
    monkeypatch.setattr(cv2, "getNumThreads", lambda: 1)
    serial = sem._select_grid(raw)
    monkeypatch.setattr(cv2, "getNumThreads", lambda: 3)
    caller = threading.get_ident()
    calls = []
    parallel = sem._select_grid(raw,progress=lambda n: calls.append((n,threading.get_ident())))
    assert calls == [(n,caller) for n in range(1,13)]
    np.testing.assert_array_equal(serial[0],parallel[0])
    assert serial[1:] == parallel[1:]
    event = threading.Event()
    def stop(n):
        assert n == 1
        event.set()
    with pytest.raises(sem.CancelledError):
        sem._select_grid(raw,event,stop)


def test_cancel_active_grid():
    import threading
    import pytest
    event = threading.Event()
    def progress(n):
        assert n==1
        event.set()
    with pytest.raises(sem.CancelledError):
        sem.select_preprocessing(fixture(),event,progress)

def low_contrast():
    y,x = np.indices((320,384))
    raw = np.where((x//36+y//58)%3==0,151.,130.)
    raw[(x%84-22)**2+(y%75-31)**2<100] = 78.
    return np.uint8(np.clip(np.rint(raw+np.random.default_rng(42).normal(0,20,raw.shape)),0,255))


def test_guided_recovery_reproducible():
    raw = low_contrast()
    assert sem._spatial_reference(raw) is None
    saved = raw.copy()
    output, refs, shift, key, reports = sem.select_preprocessing(raw)
    assert key == sem.GUIDED and shift == 0 and refs
    record = reports[key]
    assert record['reference_source'].startswith('저대비')
    assert record['epsilon'] == max(1., (record['strength']*record['noise_sigma'])**2)
    manual = sem.guided_filter(raw, record['strength'], record['iterations'], record['sharpen'])
    np.testing.assert_array_equal(output, manual)
    np.testing.assert_array_equal(raw, saved)
    dim = np.uint8(np.rint(.8*(raw.astype(np.float32)-128)+128))
    ref, source = sem._comparison_reference(dim, sem._noise_sigma(dim), lambda: None)
    assert ref and '명암 확대' in source
    assert abs(ref[0][1]-130)<4 and abs(ref[0][2]-146)<4


def test_reject_noisy_single_two_phase_and_gradient():
    rng = np.random.default_rng(1234)
    x = np.linspace(0,1,384)[None,:]
    for base in (130,90+75*x,np.where(x<.5,130,151),np.where(x<.5,0,132)):
        for level in (12,20,26):
            raw = np.uint8(np.clip(np.rint(base+rng.normal(0,level,(320,384))),0,255))
            ref, _ = sem._comparison_reference(raw,sem._noise_sigma(raw),lambda: None)
            assert ref is None
    # Even if a ramp has three histogram peaks, it has no local dark transitions.
    ramp = np.tile(np.linspace(90,165,384,dtype=np.uint8), (320,1))
    assert not sem._raw_support(ramp,(90,115,137),12)


def test_guided_passes_and_cancel():
    import pytest
    import threading
    raw = low_contrast()
    sigma = sem._noise_sigma(raw)
    outputs = list(sem._guided_steps(raw, sigma, .25, 3))
    for n, z in enumerate(outputs, 1):
        np.testing.assert_array_equal(sem.guided_filter(raw,.25,n,0.), z)
        if n>1:
            assert not np.array_equal(outputs[n-2], z)
    constant = np.full((50,70),107,np.uint8)
    np.testing.assert_array_equal(sem.guided_filter(constant,.15,3,1.),constant)
    with pytest.raises(ValueError):
        sem.guided_filter(raw,.25,0)
    event = threading.Event()
    progress = []
    def track(n):
        progress.append(n)
        if n == 96:
            event.set()
    with pytest.raises(sem.CancelledError):
        sem.select_preprocessing(raw,event,track)
    assert progress[-1] == 96


def light_field(kind="gain", two=False, composition=False):
    y,x = np.indices((512,640), dtype=np.float32)
    u,v = (x+.5)/640-.5,(y+.5)/512-.5
    bright = x%34 < (5 + .024*y if composition else 11)
    scene = np.where(bright,156.,94.)
    if not two:
        scene[(x%80-24)**2 + (y%63-27)**2 <= 8**2] = 33.
    base = scene+np.random.default_rng(145).normal(0,3,scene.shape)
    if kind == "gain":
        field = base*(1+.14*u-.27*v)
    elif kind == "offset":
        field = base + 22*u+16*v
    elif kind == "single":
        field = base + 25*v*bright
    elif kind == "clipped":
        field = base*(1+.14*u-.27*v)
        field[365:445,30:80] = 255
    else:
        field = base
    def u8(a):
        return np.uint8(np.clip(np.rint(a),0,255))
    return u8(field), u8(base)


def test_position_fit_and_no_mutation():
    for model,expected in [("gain",(.14,-.27)), ("offset",(22.,16.))]:
        a,base = light_field(model)
        before = a.copy()
        z,fit = sem._balance_roi(a,lambda: None)
        assert fit["model"]==model and not fit["reason"]
        assert fit["after"]<fit["before"]*.2
        assert np.allclose([fit["x"],fit["y"]],expected,atol=.006 if model=="gain" else .4)
        assert np.mean(cv2.absdiff(z,base))<.6
        np.testing.assert_array_equal(a,before)
        zt,tf = sem._balance_roi(a.T,lambda: None)
        assert tf["model"]==model and not tf["reason"]
        assert np.mean(cv2.absdiff(zt.T,z))<.3


def test_position_rejects_unshared_or_clipped_trends():
    for kind in ("none","single","clipped"):
        a,_ = light_field(kind,composition=kind=="none")
        z,fit = sem._balance_roi(a,lambda: None)
        assert fit["reason"] and z is a
    assert sem._balance_roi(a[:180],lambda: None)[0].shape==(180,640)
    assert not sem._balance_roi(a[:180],lambda: None)[1].get("model")
    two,_ = light_field(two=True)
    z,_,_,_,reports = sem.select_preprocessing(two)
    assert not reports[sem.GUIDED]["balance"]["applied"]
    np.testing.assert_array_equal(z,sem.select_preprocessing(two,balance=False)[0])


def test_location_correction_rolls_back_and_can_be_disabled(monkeypatch):
    a,_ = light_field()
    seen = []
    def fake(z, cancel, progress, require_support=False):
        seen.append((z is a, require_support))
        return z,None,0,sem.FALLBACK,{sem.NLM:{}}
    monkeypatch.setattr(sem, "_select_grid",fake)
    out,_,_,_,report = sem.select_preprocessing(a)
    assert seen == [(False,True),(True,False)] and out is a
    assert not report[sem.NLM]["balance"]["applied"]
    seen.clear()
    sem.select_preprocessing(a,balance=False)
    assert seen==[(True,False)]


def test_position_grid_and_cancel():
    import pytest
    a,_ = light_field()
    calls=[]
    z,refs,off,win,reports = sem.select_preprocessing(a,progress=calls.append)
    assert win in sem.SHORT and calls==list(range(1,163))
    assert reports[win]["balance"]["applied"]
    assert reports[win]["bounds"]==sem.calculate_histogram_valley_thresholds(
        np.bincount(z.ravel(),minlength=256),255)
    class Stop:
        def __init__(self):
            self.n=0
        def is_set(self):
            self.n+=1
            return self.n>=4
    with pytest.raises(sem.CancelledError):
        sem.select_preprocessing(a,cancel=Stop())


def test_balanced_preview_cannot_certify_raw_thresholds():
    app = object.__new__(sem.ColorAreaAnalyzerApp)
    app._phase_active = lambda: True
    app._selection_failed = app._processing_used = False
    app._winner = sem.BILATERAL
    app._reports = {sem.BILATERAL: {"balance": {"applied": True}}}
    app._refs = (42.,83,108)
    app._get_threshold_values = lambda: (55,99,0)
    assert "미리보기" in app._phase_advice()
    assert app._ref_info().startswith("미리보기")
    assert app._quality_label()=="자동 전처리 꺼짐"
    app._offset = 0
    app._processing_used = True
    assert app._phase_advice().startswith("검토 필요")
    assert not app._ref_info().startswith("미리보기")


def test_abrupt_brightness_steps_stay_uncorrected():
    _, base = light_field()
    for axis in [0,1]:
        for position in (.25,.4,.5,.65,.75):
            a = base.copy()
            u = a if axis==0 else a.T
            u[round(len(u)*position):] += 35
            z,info = sem._balance_roi(a,lambda:None)
            assert z is a and info["reason"], info
    base[256:] += 35
    result = sem.select_preprocessing(base)
    assert not result[4][sem.BILATERAL]["balance"]["applied"]
    np.testing.assert_array_equal(result[0],sem.select_preprocessing(base,balance=False)[0])


def test_change_in_just_one_half_is_not_global():
    _, base = light_field()
    change = np.maximum(0,np.arange(512,dtype=float)-256)*.15
    raw = np.uint8(np.rint(base + change[:,None]))
    z,info = sem._balance_roi(raw,lambda:None)
    assert z is raw and info["reason"],info


def _blur_fixture(sd=1.35):
    raw = np.full((320,384), 110, np.float32)
    raw[35:285,140:270] = 180
    raw[30:240,307:311] = 180
    for y in range(42,280,55):
        cv2.circle(raw, (55,y), 6, 25, -1)
    frame = cv2.GaussianBlur(raw, (0,0), sd)
    return np.uint8(np.clip(np.rint(frame+np.random.default_rng(5).normal(0,4,raw.shape)),0,255))


def test_precision_only_keeps_full_grid_and_pre_restore_pair():
    assert sem.BEST == "정밀 최적 분석" and sem.GRID_SIZE == 162
    for sd, expected in ((.55, False), (1.35, True)):
        raw = _blur_fixture(sd)
        original = raw.copy()
        calls = []
        z, refs, off, w, reports = sem.select_preprocessing(raw, progress=calls.append)
        assert calls == list(range(1,163))
        assert sum(len(m['trials']) for m in reports.values()) == 162
        rec = reports[w]['recovery']
        assert rec['applied'] == expected
        assert rec['samples'] >= sem.MIN_EDGE_SAMPLES
        assert rec['bounds'] == rec['base'] == reports[w]['bounds']
        assert (rec['width'] >= sem.BLUR_WIDTH_PX) == expected
        np.testing.assert_array_equal(raw, original)
        if expected:
            assert rec['changed'] > 0
            lo, hi = rec['bounds']
            np.testing.assert_allclose(rec['after'], 100*np.array([
                (z<lo).mean(), ((z>=lo)&(z<hi)).mean(), (z>=hi).mean()]))
            assert abs(sum(rec['before'])-100) < 1e-8


def test_precision_recovery_is_local_and_cancellable():
    import pytest
    raw = np.tile(_blur_fixture(), (3,3))
    # A phase-specific shift must not wrap unsigned intensities or alter edge evidence.
    selected = np.maximum(raw, 15)
    pair = (64, 139)
    refs = (25.,110.,180.)
    stop = lambda: None
    output = sem._restore_blurred(raw, selected, refs, 4., 0, pair, stop)
    tile = sem._recover_tile(raw, selected, refs, 4., 0, pair, int(selected.min()), stop)
    np.testing.assert_array_equal(output, tile)
    np.testing.assert_array_equal(output, sem._restore_blurred(
        raw, selected-15, refs, 4., 15, (49,124), stop)+15)
    assert sem._edge_width(raw, selected, pair, refs, stop)[0] > 2.7
    assert sem._edge_width(raw[:12],selected[:12],pair,refs,stop)==(None,0)
    def cancel():
        raise sem.CancelledError()
    with pytest.raises(sem.CancelledError):
        sem._restore_blurred(raw, selected, refs, 4., 0, pair, cancel)


def test_precision_rejects_single_speck_and_bright_step():
    flat = np.full((120,140), 110, np.uint8)
    raw = flat.copy()
    raw[30,30] = 0
    raw[65,40] = 255
    raw[:,80:] = 180
    base = flat.copy()
    base[:,80:] = 180
    restored = sem._restore_blurred(raw, base, (25.,110.,180.), 5., 0, (60,145), lambda: None)
    np.testing.assert_array_equal(restored, base)


def _check_xlsx_images(path, expected):
    from io import BytesIO
    from zipfile import ZipFile
    from xml.etree import ElementTree
    from PIL import Image
    with ZipFile(path) as book:
        media = [name for name in book.namelist() if name.startswith("xl/media/")]
        assert len(media) == len(expected)
        drawing = ElementTree.fromstring(book.read("xl/drawings/drawing1.xml"))
        assert len(drawing) == len(expected)
        for number, (anchor, reference) in enumerate(zip(drawing, expected), 1):
            with Image.open(BytesIO(book.read(f"xl/media/image{number}.png"))) as img:
                assert img.format == "PNG"
                w, h = img.size
                if isinstance(reference, tuple):
                    assert (w, h) == reference
                else:
                    np.testing.assert_array_equal(np.asarray(img), reference)
            ext = anchor.find("{*}ext")
            scale = min(1, 180/w, 120/h)
            assert int(ext.get("cx")) == round(w*scale)*9525
            assert int(ext.get("cy")) == round(h*scale)*9525


def test_precision_ui_freezes_boundary_exports_and_preserves_manual(tmp_path, monkeypatch):
    import json
    from PIL import Image
    from openpyxl import load_workbook
    from suite_ui import SuiteApp, create_root
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "배포_빌드"))
    from sem_legacy_checks import settle
    root = create_root()
    root.withdraw()
    app = SuiteApp(root, test_mode=True, settings_path=tmp_path/"settings.json")
    errors = []
    root.report_callback_exception = lambda typ, exc, tb: errors.append(exc)
    try:
        m = legacy(app)
        app.mount_tool("sem", m)
        t = app.controllers["sem"]
        p = tmp_path / 'blur.png'
        raw = _blur_fixture()
        Image.fromarray(raw).save(p)
        t.load_image_from_path(p)
        settle(root,t)
        rec = t._recovery_record()
        assert rec['applied'] and t._quality_label() == "검토 필요"
        assert t._get_threshold_values()[:2] == t._histogram_valley_values == rec['bounds']
        np.testing.assert_allclose([r.percent for r in t.results],rec['after'])
        np.testing.assert_array_equal(t._histogram_counts, m._grid_histogram(t.image_data.array))
        assert "복원 후 분포" in t.valley_value_var.get()
        assert t._histogram_base_valley_values == rec["base"]
        t._set_threshold_value("dark", rec['bounds'][0]-1)
        t.schedule_threshold_realtime_analysis()
        settle(root,t)
        assert "수동 경계" in t._phase_advice()
        assert t.apply_valley_thresholds()
        settle(root,t)
        assert t._get_threshold_values()[:2] == rec['bounds']
        dest = tmp_path / 'fine.png'
        monkeypatch.setattr(m.filedialog, 'asksaveasfilename', lambda **k: str(dest))
        t._save_prepared()
        with Image.open(dest) as img:
            assert json.loads(img.info['BlurRecovery'])['bounds'] == list(rec['bounds'])
            np.testing.assert_array_equal(np.array(img), t.image_data.array)
        row = t._current_result_row()
        book_path = tmp_path/'fine.xlsx'
        t._write_area_percent_xlsx(book_path,[row],attach_images=True)
        _check_xlsx_images(book_path,[t.segmented_rgb8])
        accumulated = tmp_path/'누적.xlsx'
        portrait = np.ascontiguousarray(t.segmented_rgb8.transpose(1,0,2))
        portrait[0,0] = (245,37,64)
        t._write_area_percent_xlsx(accumulated,[row,dict(row,__segmented_rgb8=portrait)],attach_images=True)
        _check_xlsx_images(accumulated,[t.segmented_rgb8,portrait])
        wb = load_workbook(book_path)
        try:
            detail = wb['분석 조건']
            assert detail['W2'].value == '복원 적용'
            assert (detail['AB2'].value,detail['AC2'].value) == rec['bounds']
            assert detail['AD2'].value == rec['changed']
            assert wb['강도별 평가'].max_row == 163
            grid = wb['강도별 평가']
            assert grid.max_column == 25 and detail.max_column == 39
            assert grid['Y1'].value == '기존 총점'
            audit=wb['재평가 판정']
            assert audit['N2'].value.startswith('기본 자동 경계')
            assert audit.max_row==2 and audit['C2'].value
            assert audit['D2'].value>0 and audit['E2'].value>=0
            selected = next(row for row in grid.iter_rows(values_only=True) if row[4]=='선택')
            assert abs(selected[8]-sum(v or 0 for v in selected[9:14]+selected[22:24]))<.01
            np.testing.assert_allclose([detail.cell(2,j).value for j in (34,35,36)],rec['after'])
        finally:
            wb.close()
        t._for_measure.set(False)
        t._on_filter()
        settle(root,t)
        assert t._recovery_state() == '미리보기만'
        assert t.image_data is t._source_frame
        assert t._histogram_valley_values == m.calculate_histogram_valley_thresholds(
            np.bincount(raw.ravel(),minlength=256),255)
        t._for_measure.set(True)
        t._on_filter()
        settle(root,t)
        t.dark_rise_boundary_correction_var.set(True)
        t._on_boundary_correction_changed()
        t.isolated_boundary_correction_var.set(True)
        t._on_boundary_correction_changed()
        settle(root,t)
        corrected = t._recovery_record()
        assert corrected is not rec and "다크" in corrected['notes'] and "밝은" in corrected['notes']
        assert t._get_threshold_values()[:2] == corrected['bounds']
        assert not errors
    finally:
        app.request_close(confirm=False)


def test_precision_boundary_cancel_mid_search():
    import pytest
    image = _blur_fixture()
    frame = sem.ImageData(image, 8, 1, 255, cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), "")
    for opts in (sem.BoundaryOptions(isolated=True), sem.BoundaryOptions(second=True, white=True, gray=True)):
        calls = []
        def cancel():
            calls.append(1)
            if len(calls) == 3:
                raise sem.CancelledError()
        with pytest.raises(sem.CancelledError):
            sem._correct_boundaries(frame, None, sem._grid_histogram(image), (54,135), opts, cancel)
        assert len(calls) == 3


def test_transition_support_and_sparse_fallback():
    raw = np.tile(np.repeat(np.uint8([25,110,185,110]),24),(144,1))
    for g in (raw,raw.T,raw[:,::-1]):
        probes = sem._edge_probes(g,(25,110,185),3)
        assert probes is not None
        assert sem._boundary_scores(g,(60,150),probes) == [1.,1.]
        assert max(sem._boundary_scores(np.full_like(g,110),(60,150),probes)) < .7
    a = raw.copy()
    a[a==25] = 110
    a[::9,10] = 25
    assert sem._edge_probes(a,(25,110,185),3) is None
    item = dict(parts=[1.]*5,score=100.,reason="")
    sem._guard_scores({"trial":[item]})
    assert item["score"] == 100 and sem._score_contributions(item)[5:]==[None,None]


def test_score_margin_and_rejection():
    items=[dict(score=v,parts=[.8]*5,boundary=[.9,.95],reason="") for v in (85.,84.65,84.64)]
    items.append(dict(score=98.,reason="veto"))
    sem._guard_scores({"trial":items})
    assert [bool(i["reason"]) for i in items]==[False,False,True,True]
    assert items[3]["reason"]=="veto" and items[3]["score"]==98.
    assert items[1]["original_score"]==84.65


def test_reduce_brightness_from_original_and_rollback(monkeypatch):
    raw = fixture()
    orig = raw.copy()
    noop = lambda: None
    info = dict(model="offset",x=8.,y=14.,before=8.,after=1.,applied=False,
                partial_errors={"0.75":2.5},reason="보정 시 명암 범위 초과")
    monkeypatch.setattr(sem,"_balance_roi",lambda g,c:(g,info.copy()))
    monkeypatch.setattr(sem,"_finish_precision",lambda source,result,*args:result)
    seen = []
    def fake(z,cancel,progress,require_support=False):
        seen.append((z,require_support))
        w = sem.NLM if len(seen)==2 else sem.FALLBACK
        return z,None,0,w,{sem.NLM:{}}
    monkeypatch.setattr(sem,"_select_grid",fake)
    z,_,_,w,reports=sem.select_preprocessing(raw)
    fit=reports[sem.NLM]["balance"]
    assert fit["applied"] and fit["strength"]==.75 and fit["after"]==2.5
    np.testing.assert_array_equal(z,sem._rebalance(orig,info,.75,noop)[0])
    assert all(v for _,v in seen)
    sem.select_preprocessing(raw)
    assert seen[-1][0] is raw and not seen[-1][1]
    np.testing.assert_array_equal(raw,orig)
    g=np.tile(np.uint8([0,255]),(64,32))
    assert sem._rebalance(g,dict(info,x=60.),1.,noop) is None
    f,scale,offset=sem._rebalance(g,dict(info,x=.1,y=0.,model="gain"),1.,noop)
    assert .9 <= scale <= 1. and f.min()==0 and f.max()==255


def test_weak_gap_guard_and_phase_shift():
    for gap,weak in [(29.99,True),(30.,True),(30.01,False)]:
        assert sem._weak_bright_gap((10.,100.,100.+gap),10.) == weak
    a = np.uint8([10]*5+[50]*65+[100]*30)
    b = a.copy()+10
    assert sem._phase_shift(a,(25,75),b,(35,85))==[0.,0.,0.]
    b[6]=85
    assert sem._phase_shift(a,(25,75),b,(35,85))==[0.,-1.,1.]


def test_rollback_restores_method_image_and_scores(monkeypatch):
    raw=fixture()
    with monkeypatch.context() as patch:
        patch.setattr(sem,"_edge_probes",lambda *args:None)
        initial=sem._select_grid(raw)
    saved = {}
    def force_second(history):
        saved.update({k:[{a:b for a,b in r.items() if a!="boundary"} for r in trials]
                      for k,trials in history.items()})
        valid=[r for rows in history.values() for r in rows if not r["reason"]]
        for r in valid:
            r["original_score"]=r["score"]
            r["score"]=1.
        next(r for r in history[next(k for k in history if k!=initial[3] and
             any(not v["reason"] for v in history[k]))] if not r["reason"])["score"]=100.
    monkeypatch.setattr(sem,"_guard_scores",force_second)
    monkeypatch.setattr(sem,"_phase_shift",lambda *args:[0.,1.01,-1.01])
    result=sem._select_grid(raw)
    np.testing.assert_array_equal(result[0],initial[0])
    assert result[2:4]==initial[2:4]
    for k,r in result[4].items():
        assert r["decision"]["reason"].startswith("상 분율 변화")
        assert r["score"]==initial[4][k]["score"]
        assert r["trials"]==saved[k]
    monkeypatch.setattr(sem,"_phase_shift",lambda *args:[0.,-1.,1.])
    accepted=sem._select_grid(raw)
    assert accepted[3]!=initial[3]
    assert not accepted[4][accepted[3]]["decision"]["reason"]

def test_caption_requires_dark_bottom_with_text_on_both_sides():
    z = np.full((320,480),92,np.uint8)
    z[298:] = 0
    assert sem.sem_footer_top(z) is None
    z[302:313,10:65] = 240
    assert sem.sem_footer_top(z) is None
    z[302:308,345:407] = 255
    assert sem.sem_footer_top(z)==298
    assert sem.sem_footer_top(z.astype(np.uint16)*257)==298
    assert sem.sem_footer_top(z[:298]) is None


def test_group_explicit_run_and_export(tmp_path,monkeypatch):
    import time
    from types import SimpleNamespace
    from PIL import Image
    from openpyxl import load_workbook
    from suite_ui import SuiteApp,create_root
    root=create_root()
    root.withdraw()
    errors=[]
    root.report_callback_exception=lambda *exc:errors.append(exc)
    gui=SuiteApp(root,test_mode=True,settings_path=tmp_path/'settings.json')
    try:
        m=legacy(gui)
        gui.mount_tool('sem',m)
        app=gui.controllers['sem']
        def wait():
            deadline=time.monotonic()+25
            while app.is_busy and time.monotonic()<deadline and not errors:
                root.update()
                time.sleep(.01)
            assert not errors and not app.is_busy, errors
        img=fixture()
        a,b,c,d=[tmp_path/n for n in ['=1+2.png','가 나.png','small.png','bad.png']]
        Image.fromarray(img).save(a)
        Image.fromarray(img.astype(np.uint16)*257).save(b)
        Image.fromarray(img[:60]).save(c)
        d.write_bytes(b'not a png')
        files=[a,b,c,d]
        old=[p.read_bytes() for p in files]
        called=[]
        select=m.select_preprocessing
        def spy(z,*args):
            called.append(z.shape)
            return select(z,*args)
        monkeypatch.setattr(m,'select_preprocessing',spy)
        monkeypatch.setattr(m.filedialog,'askopenfilenames',lambda **kwargs:list(map(str,files)))
        app.open_image()
        g=app._group_dialog
        root.update()
        assert g.run_button.instate(['disabled'])
        g.choice.current(1)
        g.preview()
        g.all_pixels()
        g.auto.invoke()
        assert not app.exclude_footer_var.get()
        g.auto.invoke()
        assert app.exclude_footer_var.get() and g.rect==(0,0,360,320)
        app._balance_var.set(False)
        g.select((10,12,340,300))
        root.update()
        assert not called and not app.is_busy and not app.results
        g.run_button.invoke()
        assert app.is_busy
        wait()
        assert called==[(288,330)]
        assert g.rows[0][5]=="꺼짐" and g.rows[1][5]=="해당 없음"
        app._balance_var.set(True)
        assert len(g.rows)==4 and len(g.tree.get_children())==4
        for i in (0,1):
            assert abs(sum(g.rows[i][1])-100)<1e-6
        assert g.rows[1][2][1]>255
        assert all(g.rows[i][1] is None for i in (2,3))
        assert g.rows[2][0].startswith("건너뜀")
        monkeypatch.setattr(m.messagebox,'askyesnocancel',lambda *a,**k:None)
        gui.request_close(confirm=False)
        assert not gui.closing and g.window.winfo_exists() and len(g.rows)==4
        monkeypatch.setattr(m.filedialog,'asksaveasfilename',lambda **kwargs:str(tmp_path/'out.xlsx'))
        assert g.save()
        book=load_workbook(tmp_path/'out.xlsx')
        assert not book.active._images
        book.close()
        g.attach.invoke()
        assert g.save()
        _check_xlsx_images(tmp_path/'out.xlsx',[(360,320),(360,320)])
        book=load_workbook(tmp_path/'out.xlsx')
        assert [(img.anchor._from.col,img.anchor._from.row) for img in book.active._images]==[(12,1),(12,2)]
        assert book["분석 설정"]["B7"].value is False
        sheet=book.active
        assert sheet['B2'].data_type=='s' and sheet['B2'].value=='=1+2.png'
        assert sheet['J2'].value=='(10, 12, 340, 300)' and sheet['C4'].value is None
        book.close()
        g.close()
        del g
        root.update_idletasks()
        assert app._group_dialog is None
        assert app._on_file_dropped(SimpleNamespace(data=tuple(map(str,files))))=='copy'
        g=app._group_dialog
        g.all_pixels()
        root.update()
        assert not app.is_busy and len(called)==1
        g.run_button.invoke()
        app.stop_analysis()
        wait()
        assert len(g.rows)<=1 and not g.running
        monkeypatch.setattr(m.messagebox,'askyesnocancel',lambda *a,**k:False)
        g.close()
        del g
        root.update_idletasks()
        assert not app.batch_results and [p.read_bytes() for p in files]==old
        band=np.zeros((28,img.shape[1]),np.uint8)
        band[6:18,20:50]=255
        band[5:15,260:300]=255
        strip=tmp_path/'band.png'
        Image.fromarray(np.vstack([img,band])).save(strip)
        app._filter_var.set("끔")
        app._on_filter()
        app.load_image_from_path(strip)
        wait()
        assert app.roi_rect==(0,0,360,320)
        app.on_roi_selected((4,7,350,340))
        wait()
        assert app.roi_rect==(4,7,350,320)
        app.load_images([strip,b])
        g=app._group_dialog
        g.auto.invoke()
        assert g.rect==(0,0,360,348)
        g.close()
        del g
        root.update_idletasks()
        wait()
        assert app.roi_rect==(4,7,350,340)
        app._filter_var.set(m.BILATERAL)
        app._on_filter()
        app.on_roi_selected((4,325,350,340))
        wait()
        assert app._processed_frame is not None
        app.exclude_footer_var.set(True)
        app.exclude_footer()
        wait()
        assert not app.results and app._roi_blocked
        assert app._processed_frame is None and app._save_pre_btn.instate(["disabled"])
        app.clear_roi()
        wait()
        assert app.roi_rect==(0,0,360,320) and app.results
        app._filter_var.set(m.BEST)
        app._filter_controls()
        light=tmp_path/'light.png'
        Image.fromarray(light_field()[0]).save(light)
        app.load_images([light,b])
        g=app._group_dialog
        g.all_pixels()
        g.run_button.invoke()
        wait()
        assert g.rows[0][5]=="적용" and g.rows[0][0].startswith("검토 필요")
        assert "위치별 밝기 보정" in g.rows[0][0]
        assert g.save()
        book=load_workbook(tmp_path/'out.xlsx')
        assert book.active['L2'].value=="적용" and book.active['F2'].value==g.rows[0][0]
        book.close()
        g.close()
    finally:
        gui.request_close(confirm=False)


def test_group_footer_overlap_and_mask_options(tmp_path):
    from threading import Event
    from PIL import Image
    img=fixture()
    band=np.zeros((28,img.shape[1]),np.uint8)
    band[6:18,20:50]=255
    band[5:15,260:300]=255
    path=tmp_path/'strip.png'
    Image.fromarray(np.vstack([img,band])).save(path)
    import pytest
    settings=dict(footer=True,options=sem.BoundaryOptions(),balance=True,white=True,gray=True,
                  radius=3,names=['C','SiC','Si'],colors=[(0,0,0),(128,128,128),(255,255,255)])
    with pytest.raises(ValueError,match='정보 띠'):
        sem._measure_group_file(path,(0,320,360,330),settings,Event(),lambda n:None)
    clipped=sem._measure_group_file(path,(0,0,360,321),settings,Event(),lambda n:None)
    assert clipped[4]==(0,0,360,320)
    assert sem._measure_group_file(path,None,dict(settings,whole=True,footer=False),Event(),lambda n:None)[4]==(0,0,360,348)
    rect=(5,10,350,320)
    row=sem._measure_group_file(path,rect,settings,Event(),lambda n:None)
    prepared,_,_,w,reports=sem.select_preprocessing(img[10:320,5:350])
    bounds=reports[w]["recovery"]["bounds"]
    assert row[2]==bounds
    data=sem.load_image_preserve_depth(path)
    data.array[10:320,5:350]=prepared
    results=sem.analyze_threshold(data,*bounds,0,rect,True,True,3)[2]
    assert row[1]==tuple(r.percent for r in results)


def test_group_fallback_and_modes(tmp_path,monkeypatch):
    from threading import Event
    from PIL import Image
    path=tmp_path/'raw.png'
    img=fixture()
    Image.fromarray(img).save(path)
    settings=dict(footer=False,options=sem.BoundaryOptions(),balance=True,white=True,gray=True,
                  radius=3,names=['C','SiC','Si'],colors=[(0,0,0),(128,128,128),(255,255,255)])
    rect=(10,8,350,308)
    def run(**kw):
        return sem._measure_group_file(path,rect,dict(settings,**kw),Event(),lambda n:None)
    def compare(row,prepared):
        data=sem.load_image_preserve_depth(path)
        data.array[8:308,10:350]=prepared
        counts=np.bincount(prepared.ravel(),minlength=256)
        base=sem.calculate_histogram_valley_thresholds(counts,255)
        bounds,_=sem._correct_boundaries(data,rect,counts,base,settings["options"])
        assert row[2]==bounds
        expected=sem.analyze_threshold(data,*bounds,0,rect,True,True,3)[2]
        assert row[1]==tuple(r.percent for r in expected)
    roi=img[8:308,10:350].copy()
    nlm=cv2.fastNlMeansDenoising(roi,None,8,7,15)
    def reject(z,cancel,progress,balance,opts):
        assert balance and opts==settings['options']
        return nlm,None,0,sem.FALLBACK,{}
    monkeypatch.setattr(sem,'select_preprocessing',reject)
    row=run()
    assert "노이즈만 감소" in row[0] and "검토 필요" in row[0]
    compare(row,nlm)
    for kind,strength in [(sem.GUIDED,.35),(sem.BILATERAL,20),(sem.NLM,8),(sem.PHASE_NAME,8)]:
        row=run(kind=kind,strength=strength,passes=2,amount=.4)
        assert row[3]==sem.SHORT[kind]
        compare(row,sem._manual_filter(roi,kind,strength,2,.4)[0])
    for opts in (dict(measure=False),dict(kind="끔")):
        row=run(**opts)
        assert row[3]=="원본"
        compare(row,roi)
    Image.fromarray(np.full_like(img,120)).save(path)
    uniform=run(kind=sem.PHASE_NAME,strength=8,passes=None,amount=.4)
    assert "노이즈만 감소" in uniform[3] and uniform[0].startswith("검토 필요")
    Image.fromarray(img).save(path)
    monkeypatch.setattr(sem,'calculate_histogram_valley_thresholds',lambda *args:None)
    row=run()
    assert row[2]==(110,180) and "기본 경계" in row[0] and abs(sum(row[1])-100)<1e-6
