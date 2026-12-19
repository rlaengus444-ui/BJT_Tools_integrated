"""Complete tool interfaces hosted in one Tk interpreter/window."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import traceback
import tkinter as tk
from tkinter import messagebox, ttk

from suite_loader import BASE_DIR, ToolLoader, read_manifest
from suite_theme import ThemeManager, COLORS
from suite_layout import adapt_tool_layout
from suite_state import SettingsStore, capture_inputs, restore_inputs, settings_path as default_settings_path
from tk_lifecycle import collect_closed_dialogs


class ScopedBindings:
    def __init__(self, suite):
        self.suite = suite
        self.handlers = {}
        self.installed = set()
        self.serial = 0
        # Scope dispatcher bindings to this interpreter's main toplevel.
        # No process-wide tk.Misc monkeypatch, even for simultaneous SuiteApp instances.
        self.bind_ids = {}

    @staticmethod
    def owner(widget):
        while widget is not None:
            if isinstance(widget, ToolRoot):
                return widget
            widget = getattr(widget, 'master', None)
        return None

    def bind(self, owner, sequence, func, add=None):
        if sequence is None or func is None:
            return ''
        key = (owner.tool_key, sequence)
        if sequence not in self.installed:
            def dispatch(event, seq=sequence):
                return self.dispatch(seq, event)
            self.bind_ids[sequence] = self.suite.root.bind(sequence, dispatch, '+')
            self.installed.add(sequence)
        if not add:
            self.handlers[key] = []
        self.serial += 1
        token = 'suite_binding_' + str(self.serial)
        self.handlers.setdefault(key, []).append((token, func))
        return token

    def dispatch(self, sequence, event):
        if self.suite.closing:
            return None
        if sequence.startswith('<Control-') or sequence in ('<Delete>','<Up>','<Down>','<Left>','<Right>'):
            if getattr(event.widget, 'winfo_class', lambda: '')() in (
                'Entry','TEntry','Text','Spinbox','TSpinbox','TCombobox','Combobox'):
                return None
        active = self.suite.active_tool()
        event_owner = self.owner(event.widget)
        editor_shortcut = active in ('arrange', 'overlay') and sequence in (
            '<Control-z>', '<Control-y>', '<Control-Shift-Z>')
        if event_owner is None and not editor_shortcut:
            return None
        if event_owner is not None and event_owner.tool_key != active:
            return None
        for _, callback in list(self.handlers.get((active, sequence), [])):
            if callback(event) == 'break':
                return 'break'
        return None

    def restore(self):
        for seq, token in self.bind_ids.items():
            self.suite.root.unbind(seq, token)
        self.handlers.clear()
        self.installed.clear()
        self.bind_ids.clear()


class ToolRoot(tk.Frame):
    """The original root-window APIs, confined to a tool's notebook page."""
    def __init__(self, master, suite, key):
        self.suite = suite
        self.tool_key = key
        self.close_callback = None
        self._tool_title = ''
        self._tool_geometry = ''
        self._after_ids = set()
        self._disposed = False
        super().__init__(master, borderwidth=0, highlightthickness=0)

    def title(self, value=None):
        if value is not None:
            self._tool_title = value
        return self._tool_title

    wm_title = title

    def geometry(self, value=None):
        if value is not None:
            self._tool_geometry = value
        return self._tool_geometry

    wm_geometry = geometry

    def minsize(self, width=None, height=None):
        if width is not None:
            self._tool_minimum = (width, height)
        return getattr(self, '_tool_minimum', (0, 0))

    wm_minsize = minsize

    def resizable(self, width=None, height=None):
        return (True, True)

    wm_resizable = resizable

    def protocol(self, name=None, func=None):
        if name == 'WM_DELETE_WINDOW' and func is not None:
            self.close_callback = func
        return self.close_callback if name == 'WM_DELETE_WINDOW' else ''

    wm_protocol = protocol

    def bind_all(self, sequence=None, func=None, add=None):
        return self.suite.bindings.bind(self, sequence, func, add)

    def unbind_all(self, sequence):
        self.suite.bindings.handlers.pop((self.tool_key, sequence), None)

    def after(self, ms, func=None, *args):
        if threading.get_ident() != self.suite.ui_thread:
            if func is None:
                raise RuntimeError('Tk 타이머 대기는 UI 스레드에서만 사용할 수 있습니다.')
            # Workers enqueue callbacks without entering the Tcl interpreter.
            cancelled = threading.Event()
            def deliver():
                if not self._disposed and not cancelled.is_set():
                    if ms == 0:
                        func(*args)
                    else:
                        self.after(ms, lambda: None if cancelled.is_set() else func(*args))
            self.suite.events.put(('ui', self.tool_key, deliver))
            return cancelled
        if func is None:
            return super().after(ms)
        holder = {'done': False}
        def invoke():
            holder['done'] = True
            if 'id' in holder:
                self._after_ids.discard(holder['id'])
            if not self._disposed:
                return func(*args)
        identifier = super().after(ms, invoke)
        holder['id'] = identifier
        if not holder['done']:
            self._after_ids.add(identifier)
        return identifier

    def after_cancel(self, identifier):
        if isinstance(identifier, threading.Event):
            identifier.set()
            return
        self._after_ids.discard(identifier)
        return super().after_cancel(identifier)

    def destroy(self):
        if self._disposed:
            return
        self._disposed = True
        for identifier in list(self._after_ids):
            try:
                super().after_cancel(identifier)
            except tk.TclError:
                pass
        self._after_ids.clear()
        super().destroy()


class SuiteApp:
    def __init__(self, root, *, test_mode=False, settings_path=None):
        self.root = root
        self.ui_thread = threading.get_ident()
        self.test_mode = test_mode
        path = settings_path if settings_path is not None else (None if test_mode else default_settings_path())
        if path is not None and settings_path is None and not test_mode:
            preview = path.with_name('settings-1.15.json')
            self.settings_store = SettingsStore(preview if preview.exists() else path)
            self.settings_store.path = preview
        else:
            self.settings_store = SettingsStore(path)
        self._settings_closed_saved = False
        self._save_after_work = set()
        self.settings_warnings = []
        manifest = read_manifest()
        self.version = manifest['suite_version']
        self.channel = manifest.get('channel', '')
        self.specs = {item['id']: item for item in manifest['tools']}
        # Import only settings for tools shipped in this preview. The original
        # settings file is read-only and remains available to earlier versions.
        inputs = self.settings_store.data['tools']
        self.settings_store.data['tools'] = {k: v for k, v in inputs.items() if k in self.specs}
        self.theme = ThemeManager(root)
        self.theme.apply()
        self.pages = {}
        self.tool_contents = {}
        self.manual_buttons = {}
        self.manual_windows = {}
        self.hosts = {}
        self.controllers = {}
        self.loading = set()
        self.failures = {}
        self.events = queue.Queue()
        self.closing = False
        self._close_cover = None
        self._pending_tool_closes = set()
        self.close_errors = []
        self._poll_id = None
        self.loader = ToolLoader(self._base_factory)
        root.title(f'BJT Studio    {self.version}   {self.channel}'.strip())
        width = min(1740, max(1100, root.winfo_screenwidth() - 80))
        height = min(1020, max(680, root.winfo_screenheight() - 100))
        root.geometry(f'{width}x{height}')
        root.minsize(min(1050, width), min(680, height))
        root.protocol('WM_DELETE_WINDOW', self.request_close)
        root.report_callback_exception = self._callback_error
        self.bindings = ScopedBindings(self)
        collect_closed_dialogs(root)
        self._build()
        if self.settings_store.load_error:
            self.status.set('저장된 설정을 읽지 못해 기본값으로 시작했습니다.')
            self._write_error('Input settings load: ' + self.settings_store.load_error)
        root.bind('<F1>', self._manual_key, add='+')
        self._poll_id = root.after(75, self._poll)

    def _build(self):
        from studio_shell import Studio
        self.studio = Studio(self)
        self.studio.build()

    def active_tool(self):
        current = self.notebook.select()
        return next((key for key, page in self.pages.items() if str(page) == current), None)

    def select_tool(self, key):
        self.studio.reveal(key)

    def _select_from_menu(self, _event=None):
        index = self.tool_selector.current()
        if index == 0:
            self.notebook.select(self.home)
        elif 0 < index <= len(self.specs):
            self.select_tool(list(self.specs)[index - 1])

    def _tab_changed(self, _event=None):
        key = self.active_tool()
        if key != 'recoater' and 'recoater' in self.controllers:
            self.controllers['recoater'].pause()
        self.tool_selector.current(0 if key is None else list(self.specs).index(key) + 1)
        self.studio.selected(key)
        if key is None:
            self.stop_button.configure(state='disabled')
            return
        if key not in self.controllers and key not in self.loading and not self.closing:
            self.load_tool(key)
        else:
            self.status.set(self.specs[key]['label'] + (' · 준비 중' if key in self.loading else ''))
            if key == 'compare' and key in self.controllers:
                # Another original tool may have selected its own Tk theme.
                # Refresh only this tab's namespaced styles on return.
                self.controllers[key]._style()
        self.theme.apply()
        if key in self.controllers:
            self.theme.style_tool(self.hosts[key], key, self.controllers[key])
        self.studio.update_buttons()

    def _base_factory(self, key):
        page, suite = self.tool_contents[key], self
        class EmbeddedRoot(ToolRoot):
            def __init__(self):
                super().__init__(page, suite, key)
        return EmbeddedRoot

    def load_tool(self, key):
        if self.closing or key in self.loading or key in self.controllers:
            return
        self.loading.add(key)
        self.status.set(self.specs[key]['label'] + ' · 준비 중입니다. 처음 열 때는 잠시 걸릴 수 있습니다.')
        def load():
            try:
                self.events.put(('loaded', key, self.loader.load(key)))
            except BaseException as exc:
                self.events.put(('error', key, (str(exc), traceback.format_exc())))
        try:
            threading.Thread(target=load, name='bjt-suite-load-' + key, daemon=True).start()
        except (OSError, RuntimeError) as exc:
            self._load_error(key, str(exc), traceback.format_exc())

    def mount_tool(self, key, module):
        page = self.tool_contents[key]
        for child in page.winfo_children():
            child.destroy()
        self._prepare_module(key, module)
        self._configure_tool_persistence(key, module)
        constructor = getattr(module, self.specs[key]['controller'])
        if self.specs[key]['embedded_base']:
            controller = constructor()
            host = controller
        else:
            host = ToolRoot(page, self, key)
            controller = constructor(host, test_mode=self.test_mode) if key == 'ir_feedback' else constructor(host)
        host.pack(fill='both', expand=True)
        self.hosts[key] = host
        self.controllers[key] = controller
        controller._suite_settings_owner = self
        self.settings_warnings.extend(restore_inputs(key, controller, self.settings_store.tool_state(key)))
        adapt_tool_layout(host, key, controller)
        self.theme.apply()
        self.theme.style_tool(host, key, controller)
        if key == 'compare':
            # Its original banner is decorative; the shared toolbar names
            # every tool in the same place and keeps more room for results.
            children = host.winfo_children()
            if children and isinstance(children[0], tk.Frame):
                labels = children[0].winfo_children()
                if len(labels) == 3 and all(isinstance(item, tk.Label) for item in labels):
                    children[0].pack_forget()
        self.studio.mount(key, controller)
        self.loading.discard(key)
        self.failures.pop(key, None)
        self.status.set(self.specs[key]['label'] + ' · 준비되었습니다.')
        return controller

    def _prepare_module(self, key, module):
        if key == 'compare':
            module.BG = COLORS['background']
            module.INK = COLORS['ink']
            module.BLUE = COLORS['primary']
            module.MUTED = COLORS['muted']
        if not getattr(self.root, '_suite_dnd_available', True):
            # Preserve the original optional-DnD fallback for all other input
            # methods when a platform's tkdnd native library cannot load.
            if hasattr(module, 'DND_FILES'):
                module.DND_FILES = None
            if hasattr(module, 'TkinterDnD'):
                module.TkinterDnD = None
            if hasattr(module, 'DND_AVAILABLE'):
                module.DND_AVAILABLE = False

    def _configure_tool_persistence(self, key, module):
        """Standalone modules keep their original behavior; integrated modules
        share the suite's per-user store, including their Save/Load buttons.
        Central state is applied after construction; legacy values are read
        once for tools that have no central state yet.
        """
        if key not in ('bjt', 'arrange', 'thermal'):
            return
        constructor = getattr(module, self.specs[key]['controller'])
        load_name = '_load_saved_settings' if key == 'thermal' else '_load_settings'
        if not hasattr(constructor, '_suite_legacy_input_load'):
            constructor._suite_legacy_input_load = getattr(constructor, load_name)
        legacy_load = constructor._suite_legacy_input_load
        suite = self

        def load(controller, silent=True):
            owner = getattr(controller, '_suite_settings_owner', None)
            if owner is None:
                # Carry forward existing 1.6.x inputs on the first integrated
                # launch. Never read a real user profile in test_mode, and never
                # let an older per-tool file replace established suite values.
                store = suite.settings_store
                if (not suite.test_mode and store.path is not None
                        and store.load_error is None and key not in store.data['tools']):
                    return legacy_load(controller, silent=silent) if key == 'thermal' else legacy_load(controller)
                return {} if key == 'arrange' else False
            state = owner.settings_store.tool_state(key)
            owner.settings_warnings.extend(restore_inputs(key, controller, state))
            if not silent and not owner.test_mode:
                messagebox.showinfo('입력 불러오기', '저장된 입력을 불러왔습니다.' if state
                                    else '저장된 입력이 없습니다.', parent=owner.root)
            return bool(state)

        def save(controller, silent=True):
            owner = getattr(controller, '_suite_settings_owner', None)
            if owner is None or owner.closing:
                return True
            return owner._save_controller_settings(key, controller, silent=silent)

        if key == 'thermal':
            constructor._load_saved_settings = load
        else:
            constructor._load_settings = load
        constructor._save_settings = save
        if key == 'arrange':
            # The suite writes on orderly exit; no extra per-tool home file or
            # background debounce write is needed on every numeric keystroke.
            constructor._schedule_settings_save = lambda controller, *args: None

    def _isolate_test_settings(self, key, module):
        # Retained for existing external validation scripts. test_mode uses an
        # in-memory store unless a dedicated settings_path was supplied.
        self._configure_tool_persistence(key, module)

    def _save_controller_settings(self, key, controller, *, silent=True):
        try:
            self.settings_store.set_tool(key, capture_inputs(key, controller))
            self.settings_store.save()
            if not silent and not self.test_mode:
                messagebox.showinfo('입력 저장', '현재 입력을 저장했습니다.', parent=self.root)
            return True
        except (OSError, ValueError, TypeError, tk.TclError) as exc:
            self._write_error(traceback.format_exc())
            if not silent and not self.test_mode:
                messagebox.showwarning('입력 저장 실패', '입력값을 저장하지 못했습니다.\n' + str(exc),
                                       parent=self.root)
            return False

    def _persist_before_close(self):
        if self._settings_closed_saved:
            return
        self._settings_closed_saved = True
        errors = []
        # Capture before any close callback can destroy widgets. Keep saved
        # states for lazy tabs that were never opened in this session.
        for key, controller in self.controllers.items():
            if self.hosts[key]._disposed:
                continue
            if self.busy(key, controller) and key != 'ir_feedback':
                self._save_after_work.add(key)
            try:
                self.settings_store.set_tool(key, capture_inputs(key, controller))
            except (OSError, ValueError, TypeError, tk.TclError) as exc:
                errors.append(self.specs[key]['label'] + ': ' + str(exc))
                self._write_error(traceback.format_exc())
        try:
            self.settings_store.save()
        except (OSError, ValueError, TypeError) as exc:
            errors.append(str(exc))
            self._write_error(traceback.format_exc())
        if errors:
            self.close_errors.extend(errors)
            if not self.test_mode:
                messagebox.showwarning('입력 저장 실패', '일부 입력값을 저장하지 못했습니다.\n'
                                       + '\n'.join(errors), parent=self.root)

    def _poll(self):
        self._poll_id = None
        try:
            for _ in range(120):
                kind, key, payload = self.events.get_nowait()
                if kind == 'ui':
                    try:
                        payload()
                    except Exception:
                        self.root.report_callback_exception(*sys.exc_info())
                elif self.closing:
                    self.loading.discard(key)
                elif kind == 'loaded':
                    try:
                        self.mount_tool(key, payload)
                    except BaseException as exc:
                        self._load_error(key, str(exc), traceback.format_exc())
                else:
                    self._load_error(key, *payload)
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self._poll_id = self.root.after(10 if not self.events.empty() else 75, self._poll)
            self.studio.tick()

    def _load_error(self, key, message, trace):
        self.loading.discard(key)
        self.studio.pending.pop(key, None)
        self.controllers.pop(key, None)
        self.hosts.pop(key, None)
        self.failures[key] = message
        self._write_error(trace)
        page = self.tool_contents[key]
        for child in page.winfo_children():
            child.destroy()
        ttk.Label(page, text='도구를 열지 못했습니다.\n' + message, padding=24, wraplength=1000).pack(anchor='w')
        ttk.Button(page, text='다시 열기', command=lambda: self.load_tool(key)).pack(anchor='w', padx=24)
        self.status.set(self.specs[key]['label'] + ' · 오류 기록을 확인하세요.')

    @staticmethod
    def busy(key, controller):
        if controller is None:
            return False
        busy = getattr(controller, 'is_busy', False)
        if (busy() if callable(busy) else busy):
            return True
        for attr in ('running', 'busy', '_overlay_busy', 'is_running', 'is_playing', 'saving'):
            if getattr(controller, attr, False) is True:
                return True
        for name in ('worker', 'worker_thread', '_suite_export_worker'):
            worker = getattr(controller, name, None)
            if isinstance(worker, threading.Thread) and worker.is_alive():
                return True
        if key == 'compare':
            preview = getattr(controller, 'preview_future', None)
            return preview is not None and preview.running()
        if key == 'exchanger':
            return bool(getattr(controller, 'is_running', False))
        if key == 'arrange':
            if getattr(controller, 'stl_import_active', False):
                return True
            button = getattr(controller, 'export_button', None)
            try:
                return button is not None and str(button.cget('state')) == 'disabled'
            except tk.TclError:
                return False
        return False

    @staticmethod
    def signal_stop(controller):
        if getattr(controller, 'task_kind', None) == 'export':
            return False
        stopped = False
        for name in ('cancel_event', 'export_cancel', 'stop_event'):
            event = getattr(controller, name, None)
            if isinstance(event, threading.Event):
                event.set()
                stopped = True
        return stopped

    def can_stop(self, key):
        ctl = self.controllers.get(key)
        if self.closing or key == 'exchanger' or not self.busy(key, ctl):
            return False
        if key == 'arrange' and ctl.stl_import_active:
            return False
        if key == 'nesting' and ctl.task_kind == 'export':
            return False
        if key == 'sem':
            return not getattr(ctl, 'saving', False)
        if key == 'compare' and not ctl.running:
            return False
        return key in ('ir_feedback','recoater') or any(
            isinstance(getattr(ctl, event, None), threading.Event)
            for event in ('cancel_event', 'stop_event', 'export_cancel'))

    def stop_current(self):
        return self.stop_key(self.active_tool())

    def stop_key(self, key):
        if not self.can_stop(key):
            return
        controller = self.controllers[key]
        if key == 'ir_feedback':
            controller.disconnect()
            self.status.set('IR 피드백 연결 해제 요청 · CSV·플롯을 저장합니다.')
            return
        if key == 'sem':
            controller.stop_analysis()
        elif key == 'recoater':
            controller.pause()
        elif key == 'inspection':
            controller.stop()
        else:
            self.signal_stop(controller)
        self.status.set(self.specs[key]['label'] + ' · 중단 요청 후 정리 중입니다.')

    def _set_closing(self, closing):
        self.closing = closing
        if not closing:
            if self._close_cover is not None:
                self._close_cover.destroy()
                self._close_cover = None
            self._settings_closed_saved = False
            self.studio.update_buttons()
            key = self.active_tool()
            if key and key not in self.controllers and key not in self.loading:
                self.load_tool(key)
            return
        # Block new jobs in the main window while outstanding transactions
        # finish. Never take a grab from an IR recovery or save dialog.
        self._close_cover = tk.Frame(self.root, bg=COLORS['background'])
        ttk.Label(self._close_cover, text='작업 정리 중', font=('맑은 고딕', 15, 'bold')).pack(pady=(65, 15))
        ttk.Label(self._close_cover, textvariable=self.status, wraplength=700).pack()
        self._close_cover.place(x=0, y=0, relwidth=1, relheight=1)
        self._close_cover.lift()
        self._close_cover.focus_set()

    def request_close(self, *, confirm=True):
        if self.closing:
            return
        active = [self.specs[key]['label'] for key, controller in self.controllers.items() if self.busy(key, controller)]
        if active and confirm and not messagebox.askyesno('작업 중',
                '진행 중인 작업에 중단을 요청하고 정리 후 종료할까요?\n\n' + '\n'.join(active) +
                '\n\n이미지 교체·복구, STL 입력 변환, 자동 배치 결과 저장은 끝날 때까지 기다립니다.', parent=self.root):
            return
        # A cancelled save must leave all mounted tools and their inputs intact.
        finish_group = getattr(self.controllers.get('sem'), 'finish_group_before_close', None)
        if finish_group and not finish_group(lambda: self.request_close(confirm=False)):
            return
        self._set_closing(True)
        self.studio.pending.clear()
        if 'recoater' in self.controllers:
            self.controllers['recoater'].pause()
        self.stop_button.configure(state='disabled')
        self._persist_before_close()
        self._pending_tool_closes = set()
        if not self._start_ir_close():
            return
        if 'sem' in self.controllers:
            self.controllers['sem'].stop_analysis()
        for controller in self.controllers.values():
            self.signal_stop(controller)
        self._finish_close()

    def _start_ir_close(self):
        key = 'ir_feedback'
        if key not in self.controllers or key in self._pending_tool_closes or self.hosts[key]._disposed:
            return True
        # A lazy load can finish after the initial window-close request.
        self._settings_closed_saved = False
        self._persist_before_close()
        self._pending_tool_closes.add(key)
        try:
            self.controllers[key].request_suite_close()
        except Exception:
            self._set_closing(False)
            self._pending_tool_closes.discard(key)
            self.close_errors.append(traceback.format_exc())
            self._write_error(self.close_errors[-1])
            self.status.set('IR 종료 정리 실패 · 기록과 창을 유지합니다. 오류 기록을 확인하세요.')
            return False
        return True

    def _finish_close(self):
        if not self._start_ir_close():
            return
        for key in self._pending_tool_closes:
            if not self.hosts[key]._disposed and self.controllers[key].suite_close_cancelled:
                self._set_closing(False)
                self.status.set('종료 취소 · IR 기록 저장 미완료. 기록을 보존하고 있습니다.')
                return
        if any(not self.hosts[key]._disposed for key in self._pending_tool_closes):
            self.status.set('IR 연결·Excel 정리 및 CSV·플롯 저장을 기다리고 있습니다.')
            self.root.after(100, self._finish_close)
            return
        if self.loading or any(self.busy(key, item) for key, item in self.controllers.items()) or not self.events.empty():
            self.status.set('작업 중단·파일 정리를 기다리고 있습니다. 완료되면 자동으로 종료합니다.')
            self.root.after(100, self._finish_close)
            return
        if self._save_after_work:
            self._settings_closed_saved = False
            self._save_after_work.clear()
        self._persist_before_close()
        for key, host in list(self.hosts.items()):
            if host._disposed:
                continue
            try:
                if host.close_callback is not None:
                    host.close_callback()
                else:
                    host.destroy()
            except BaseException:
                self.close_errors.append(traceback.format_exc())
                self._write_error(self.close_errors[-1])
        self.bindings.restore()
        if self._poll_id is not None:
            try:
                self.root.after_cancel(self._poll_id)
            except tk.TclError:
                pass
            self._poll_id = None
        try:
            self.root.destroy()
        finally:
            self.loader.release()

    @staticmethod
    def _write_error(trace):
        try:
            directory = BASE_DIR / 'logs'
            directory.mkdir(exist_ok=True)
            with (directory / 'errors.log').open('a', encoding='utf-8') as stream:
                stream.write(trace + '\n')
        except OSError:
            pass

    def _callback_error(self, exc_type, exc, tb):
        trace = ''.join(traceback.format_exception(exc_type, exc, tb))
        self._write_error(trace)
        self.status.set('작업 중 오류가 발생했습니다. logs/errors.log에서 자세한 내용을 확인할 수 있습니다.')
        if not self.test_mode:
            messagebox.showerror('BJT 통합 작업 도구', str(exc), parent=self.root)

    def show_help(self):
        window = tk.Toplevel(self.root)
        window.title('BJT 통합 작업 도구 · 사용 안내')
        window.geometry('900x650')
        manuals = ttk.LabelFrame(window, text='도구별 사용설명서', padding=12)
        manuals.pack(fill='x', padx=14, pady=12)
        for index, (key, spec) in enumerate(self.specs.items()):
            ttk.Button(manuals, text=spec['label'], command=lambda name=key: self.open_manual(name)).grid(
                row=index // 3, column=index % 3, sticky='ew', padx=5, pady=5)
        for column in range(3):
            manuals.columnconfigure(column, weight=1)
        text = tk.Text(window, wrap='word', padx=18, pady=18, font=('맑은 고딕', 10))
        text.pack(fill='both', expand=True)
        text.insert('1.0', 'Ctrl+K로 도구 찾기  ·  Ctrl+J로 작업 관리자  ·  Ctrl+W로 탭 숨기기  ·  F1로 현재 설명서\n편집기의 Ctrl+Z / Ctrl+Y는 배치 또는 폴더 목록에만 적용됩니다. 디스크 작업은 그대로 유지됩니다.\n장비 프리셋은 미리 확인한 값만 현재 도구에 적용합니다. 장비로 설정을 보내지 않습니다.\n\n' +
                    '\n\n'.join(spec['label'] + '\n' + spec['description'] for spec in self.specs.values()) +
                    '\n\n입력값은 종료할 때 저장되며 다음 실행에서 복원됩니다.\n'
                    '저장 위치: ' + str(self.settings_store.path or '시험용 메모리 저장소') + '\n' +
                    '여러 탭에서 동시에 작업할 때에는 출력 폴더가 겹치지 않도록 선택하세요.\n'
                    '종료 시 진행 중인 작업에 중단을 요청하고 파일 정리가 끝날 때까지 기다립니다.')
        text.configure(state='disabled')
        self.theme.style_window(window)

    def open_manual(self, key):
        from suite_manuals import ManualWindow
        cached = self.manual_windows.get(key)
        if cached is not None:
            try:
                if cached.winfo_exists():
                    cached.deiconify()
                    cached.lift()
                    return cached
            except tk.TclError:
                pass
        window = ManualWindow(self.root, key)
        self.theme.style_window(window)
        self.manual_windows[key] = window
        return window

    def _manual_key(self, _event=None):
        key = self.active_tool()
        if key is None:
            self.show_help()
        else:
            self.open_manual(key)
        return 'break'


def create_root():
    # Embedded callers and regression tests may open another window in the
    # same process. Reap the previous destroyed interpreter before lazy loads.
    gc.collect()
    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    try:
        from tkinterdnd2 import TkinterDnD
        root = TkinterDnD.Tk()
        root._suite_dnd_available = True
    except Exception as exc:
        partial = getattr(tk, '_default_root', None)
        if partial is not None:
            try:
                partial.destroy()
            except tk.TclError:
                pass
        root = tk.Tk()
        root._suite_dnd_available = False
        root._suite_dnd_error = str(exc)
    return root


def main():
    root = create_root()
    SuiteApp(root)
    root.mainloop()
    # Resolve cyclic Tcl variable/widget references on their creating thread.
    del root
    gc.collect()
