"""Dedicated studio pages for Vocal Separation (UVR5) and Voice Conversion (RVC).

Both pages reuse the warm-paper ModuleCard / WellBox / CleanCombo design language
of ``app_shell.py`` and execute heavy GPU workloads in isolated subprocesses using
``GPT-SoVITS\\runtime\\python.exe`` so VRAM is 100% freed when each job finishes.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, QSignalBlocker, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from mambotts.domain.models import AppConfig
from mambotts.domain.naming import _known_desktop
from mambotts.domain.rvc_repo import RvcModelPreset, RvcModelRepository
from mambotts.infra.uvr_worker import SEPARATION_MODELS

from .icons import stateful_icon
from .theme import INPUT_H, PRIMARY_H, SP_LG, SP_MD, SP_SM, SP_XS, THEME
from .widgets import ModuleCard, WarmSpeedSlider

_AUDIO_FILTER = "音频文件 (*.wav *.mp3 *.flac *.m4a *.ogg *.aac);;所有文件 (*.*)"
_AUDIO_DROP_EXTS = frozenset({".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".wma", ".opus"})
_RVC_DROP_EXTS = frozenset({".pth", ".index"})


def _extract_dropped_paths(mime_data) -> list[str]:
    if mime_data is None or not mime_data.hasUrls():
        return []
    paths: list[str] = []
    for url in mime_data.urls():
        if url.isLocalFile():
            local = url.toLocalFile()
            if local:
                paths.append(os.path.normpath(local))
    return paths


def _is_audio_file(path: str) -> bool:
    return os.path.isfile(path) and os.path.splitext(path)[1].lower() in _AUDIO_DROP_EXTS


class _DropLineEdit(QLineEdit):
    """QLineEdit supporting local audio-file or directory drag-and-drop."""

    def __init__(self, *, mode: str = "audio", parent: QWidget | None = None):
        super().__init__(parent)
        self._mode = mode  # "audio" or "dir"
        self.setAcceptDrops(True)

    def _pick_valid(self, mime_data) -> str:
        for path in _extract_dropped_paths(mime_data):
            if self._mode == "dir":
                if os.path.isdir(path):
                    return path
                if os.path.isfile(path):
                    return os.path.dirname(path)
            elif _is_audio_file(path):
                return path
        return ""

    def dragEnterEvent(self, event) -> None:
        if self._pick_valid(event.mimeData()):
            event.acceptProposedAction()
            return
        event.ignore()

    def dragMoveEvent(self, event) -> None:
        if self._pick_valid(event.mimeData()):
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event) -> None:
        picked = self._pick_valid(event.mimeData())
        if picked:
            self.setText(picked)
            event.acceptProposedAction()
            return
        event.ignore()


def _setup_clean_combo(combo: QComboBox, owner: QWidget) -> None:
    combo.setObjectName("CleanCombo")
    combo.setFixedHeight(INPUT_H)
    view = QListView(combo)
    view.setMouseTracking(True)
    view.viewport().setMouseTracking(True)
    view.setSpacing(2)
    view.setFrameShape(QFrame.NoFrame)
    combo.setView(view)
    combo.setItemDelegate(QStyledItemDelegate(view))
    popup_win = view.window()
    if popup_win is not None and popup_win is not owner:
        popup_win.setWindowFlags(
            Qt.Popup | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint
        )
        popup_win.setAttribute(Qt.WA_TranslucentBackground, True)
    app_inst = QApplication.instance()
    if app_inst is not None:
        app_inst.setEffectEnabled(Qt.UI_AnimateCombo, False)


def _gsv_python_exe(project_dir: str) -> str:
    return os.path.join(
        os.path.abspath(project_dir), "GPT-SoVITS", "runtime", "python.exe"
    )


class _SubprocessSignals(QObject):
    progress = Signal(int, str)
    done = Signal(dict)


class _JsonWorkerThread(threading.Thread):
    """Run a module under ``GPT-SoVITS\\runtime\\python.exe`` streaming JSON events."""

    def __init__(self, cmd: list[str], cwd: str):
        super().__init__(daemon=True)
        self.cmd = cmd
        self.cwd = cwd
        self.signals = _SubprocessSignals()
        self._proc: subprocess.Popen | None = None
        self._canceled = threading.Event()

    def cancel(self) -> None:
        self._canceled.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def run(self) -> None:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONPATH"] = self.cwd + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        last_done: dict | None = None
        tail_lines: list[str] = []
        try:
            self._proc = subprocess.Popen(
                self.cmd,
                cwd=self.cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=flags,
            )
            assert self._proc.stdout is not None
            for raw in self._proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("{") and line.endswith("}"):
                    try:
                        evt = json.loads(line)
                    except ValueError:
                        evt = None
                    if isinstance(evt, dict):
                        kind = evt.get("event")
                        if kind == "progress":
                            self.signals.progress.emit(
                                int(evt.get("pct", 0)), str(evt.get("stage", ""))
                            )
                            continue
                        if kind == "done":
                            last_done = evt
                            continue
                tail_lines.append(line)
                if len(tail_lines) > 12:
                    tail_lines.pop(0)
            rc = self._proc.wait()
            if self._canceled.is_set():
                self.signals.done.emit({"ok": False, "canceled": True, "message": "已取消任务。"})
                return
            if last_done is not None:
                self.signals.done.emit(last_done)
            elif rc == 0:
                self.signals.done.emit({"ok": True, "message": "处理完成"})
            else:
                detail = "\n".join(tail_lines[-4:]) or f"进程退出码 {rc}"
                self.signals.done.emit({"ok": False, "message": detail})
        except Exception as exc:  # noqa: BLE001
            self.signals.done.emit({"ok": False, "message": str(exc)})


# ---------------------------------------------------------------------------
# Page 1: Vocal Separation (UVR5 / BS-RoFormer)
# ---------------------------------------------------------------------------


class VocalSeparationView(QWidget):
    """Separate any song into clean vocals and instrumental tracks via bundled UVR5."""

    send_to_rvc = Signal(str, str)  # (vocals_path, instrumental_path)
    preview_audio = Signal(str)

    def __init__(
        self,
        *,
        project_dir: str,
        prepare_gpu_cb: Callable[[], None],
        log_cb: Callable[[str, str], None],
        config: AppConfig | None = None,
        on_config_changed: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._project_dir = os.path.abspath(project_dir)
        self._prepare_gpu_cb = prepare_gpu_cb
        self._log_cb = log_cb
        self._config = config
        self._on_config_changed = on_config_changed
        self._worker: _JsonWorkerThread | None = None
        self._last_vocals = ""
        self._last_inst = ""
        self.setAcceptDrops(True)
        self._build_ui()
        self._restore_from_config()

    def _notify_config_changed(self) -> None:
        if self._on_config_changed is not None:
            self._on_config_changed()

    def _restore_from_config(self) -> None:
        cfg = self._config
        if cfg is None:
            return
        if cfg.separation_output_dir:
            with QSignalBlocker(self.out_edit):
                self.out_edit.setText(os.path.normpath(cfg.separation_output_dir))
        if cfg.separation_model:
            for idx in range(self.model_combo.count()):
                if self.model_combo.itemData(idx) == cfg.separation_model:
                    with QSignalBlocker(self.model_combo):
                        self.model_combo.setCurrentIndex(idx)
                    break

    def apply_to_config(self, cfg: AppConfig) -> None:
        cfg.separation_output_dir = self.out_edit.text().strip().strip('"')
        cfg.separation_model = str(self.model_combo.currentData() or "").strip()

    def dragEnterEvent(self, event) -> None:
        if any(_is_audio_file(p) for p in _extract_dropped_paths(event.mimeData())):
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event) -> None:
        for p in _extract_dropped_paths(event.mimeData()):
            if _is_audio_file(p):
                self.input_edit.setText(p)
                self.status_label.setText(f"已载入歌曲：{os.path.basename(p)}")
                event.acceptProposedAction()
                return
        event.ignore()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(SP_MD)

        card = ModuleCard(
            "歌曲人声与伴奏分离",
            body_margins=(SP_LG, SP_MD, SP_LG, SP_MD),
            body_spacing=SP_MD,
        )

        # ---- Input & model well ----
        in_well = QFrame()
        in_well.setObjectName("WellBox")
        in_col = QVBoxLayout(in_well)
        in_col.setContentsMargins(SP_MD, SP_MD, SP_MD, SP_MD)
        in_col.setSpacing(SP_SM)

        r_file = QHBoxLayout()
        r_file.setSpacing(SP_SM)
        lbl_in = QLabel("输入歌曲")
        lbl_in.setObjectName("MutedBody")
        lbl_in.setFixedWidth(64)
        self.input_edit = _DropLineEdit(mode="audio")
        self.input_edit.setObjectName("CleanInput")
        self.input_edit.setFixedHeight(INPUT_H)
        self.input_edit.setPlaceholderText("拖拽或选择歌曲文件（MP3 / WAV / FLAC / M4A）")
        self.btn_pick_song = QPushButton("选择音频")
        self.btn_pick_song.setObjectName("OutlineBtn")
        self.btn_pick_song.setFixedHeight(INPUT_H)
        self.btn_pick_song.setCursor(Qt.PointingHandCursor)
        self.btn_pick_song.clicked.connect(self._pick_song)
        r_file.addWidget(lbl_in)
        r_file.addWidget(self.input_edit, 1)
        r_file.addWidget(self.btn_pick_song)
        in_col.addLayout(r_file)

        r_model = QHBoxLayout()
        r_model.setSpacing(SP_SM)
        lbl_model = QLabel("分离模型")
        lbl_model.setObjectName("MutedBody")
        lbl_model.setFixedWidth(64)
        self.model_combo = QComboBox()
        _setup_clean_combo(self.model_combo, self)
        self.model_combo.currentIndexChanged.connect(lambda _i: self._notify_config_changed())
        for key, label, _kind in SEPARATION_MODELS:
            self.model_combo.addItem(label, key)
        self.model_combo.currentIndexChanged.connect(lambda _i: self._notify_config_changed())
        r_model.addWidget(lbl_model)
        r_model.addWidget(self.model_combo, 1)
        in_col.addLayout(r_model)

        r_out = QHBoxLayout()
        r_out.setSpacing(SP_SM)
        lbl_out = QLabel("输出目录")
        lbl_out.setObjectName("MutedBody")
        lbl_out.setFixedWidth(64)
        self.out_edit = _DropLineEdit(mode="dir")
        self.out_edit.setObjectName("CleanInput")
        self.out_edit.setFixedHeight(INPUT_H)
        self.out_edit.setPlaceholderText("留空默认输出到原歌曲同目录的「<歌名>_分离」文件夹")
        self.out_edit.textChanged.connect(lambda _t: self._notify_config_changed())
        self.btn_pick_out = QPushButton("浏览")
        self.btn_pick_out.setObjectName("OutlineBtn")
        self.btn_pick_out.setFixedHeight(INPUT_H)
        self.btn_pick_out.setCursor(Qt.PointingHandCursor)
        self.btn_pick_out.clicked.connect(self._pick_out_dir)
        r_out.addWidget(lbl_out)
        r_out.addWidget(self.out_edit, 1)
        r_out.addWidget(self.btn_pick_out)
        in_col.addLayout(r_out)

        card.body_layout.addWidget(in_well)

        # ---- Progress & actions ----
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        card.body_layout.addWidget(self.progress_bar)

        act_row = QHBoxLayout()
        act_row.setSpacing(SP_SM)
        self.status_label = QLabel("内置 BS-RoFormer / UVR5 本地 GPU 分离，完全离线")
        self.status_label.setObjectName("MutedBody")
        act_row.addWidget(self.status_label, 1)

        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setObjectName("OutlineBtn")
        self.btn_cancel.setFixedHeight(PRIMARY_H)
        self.btn_cancel.setCursor(Qt.PointingHandCursor)
        self.btn_cancel.clicked.connect(self._cancel)
        self.btn_cancel.hide()
        act_row.addWidget(self.btn_cancel)

        self.btn_run = QPushButton("开始分离")
        self.btn_run.setObjectName("PrimaryBtn")
        self.btn_run.setFixedHeight(PRIMARY_H)
        self.btn_run.setMinimumWidth(120)
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.clicked.connect(self._start)
        act_row.addWidget(self.btn_run)
        card.body_layout.addLayout(act_row)

        root.addWidget(card)

        # ---- Output results card ----
        self.result_card = ModuleCard(
            "分离结果",
            body_margins=(SP_LG, SP_MD, SP_LG, SP_MD),
            body_spacing=SP_SM,
        )
        res_well = QFrame()
        res_well.setObjectName("WellBox")
        res_col = QVBoxLayout(res_well)
        res_col.setContentsMargins(SP_MD, SP_MD, SP_MD, SP_MD)
        res_col.setSpacing(SP_SM)

        r_voc = QHBoxLayout()
        r_voc.setSpacing(SP_SM)
        lbl_v = QLabel("纯人声")
        lbl_v.setObjectName("MutedBody")
        lbl_v.setFixedWidth(56)
        self.vocals_label = QLabel("尚未生成")
        self.vocals_label.setObjectName("MutedBody")
        self.btn_play_vocals = QPushButton("试听")
        self.btn_play_vocals.setObjectName("OutlineBtn")
        self.btn_play_vocals.setFixedHeight(28)
        self.btn_play_vocals.setEnabled(False)
        self.btn_play_vocals.setCursor(Qt.PointingHandCursor)
        self.btn_play_vocals.clicked.connect(lambda: self._preview(self._last_vocals))
        r_voc.addWidget(lbl_v)
        r_voc.addWidget(self.vocals_label, 1)
        r_voc.addWidget(self.btn_play_vocals)
        res_col.addLayout(r_voc)

        r_ins = QHBoxLayout()
        r_ins.setSpacing(SP_SM)
        lbl_i = QLabel("纯伴奏")
        lbl_i.setObjectName("MutedBody")
        lbl_i.setFixedWidth(56)
        self.inst_label = QLabel("尚未生成")
        self.inst_label.setObjectName("MutedBody")
        self.btn_play_inst = QPushButton("试听")
        self.btn_play_inst.setObjectName("OutlineBtn")
        self.btn_play_inst.setFixedHeight(28)
        self.btn_play_inst.setEnabled(False)
        self.btn_play_inst.setCursor(Qt.PointingHandCursor)
        self.btn_play_inst.clicked.connect(lambda: self._preview(self._last_inst))
        r_ins.addWidget(lbl_i)
        r_ins.addWidget(self.inst_label, 1)
        r_ins.addWidget(self.btn_play_inst)
        res_col.addLayout(r_ins)

        self.result_card.body_layout.addWidget(res_well)

        foot = QHBoxLayout()
        foot.setSpacing(SP_SM)
        foot.addStretch(1)
        self.btn_open_res = QPushButton("打开输出目录")
        self.btn_open_res.setObjectName("OutlineBtn")
        self.btn_open_res.setFixedHeight(32)
        self.btn_open_res.setEnabled(False)
        self.btn_open_res.setCursor(Qt.PointingHandCursor)
        self.btn_open_res.clicked.connect(self._open_result_dir)
        foot.addWidget(self.btn_open_res)

        self.btn_send_rvc = QPushButton("一键送到声音替换 →")
        self.btn_send_rvc.setObjectName("PrimaryBtn")
        self.btn_send_rvc.setFixedHeight(32)
        self.btn_send_rvc.setEnabled(False)
        self.btn_send_rvc.setCursor(Qt.PointingHandCursor)
        self.btn_send_rvc.clicked.connect(self._emit_send_to_rvc)
        foot.addWidget(self.btn_send_rvc)
        self.result_card.body_layout.addLayout(foot)

        root.addWidget(self.result_card)
        root.addStretch(1)

    def _pick_song(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择歌曲音频", "", _AUDIO_FILTER)
        if path:
            self.input_edit.setText(os.path.normpath(path))

    def _pick_out_dir(self) -> None:
        cur = self.out_edit.text().strip().strip('"')
        start_dir = cur if (cur and os.path.isdir(cur)) else _known_desktop()
        folder = QFileDialog.getExistingDirectory(self, "选择分离输出目录", start_dir)
        if folder:
            self.out_edit.setText(os.path.normpath(folder))
            self._notify_config_changed()

    def _preview(self, path: str) -> None:
        if path and os.path.isfile(path):
            self.preview_audio.emit(path)

    def _open_result_dir(self) -> None:
        target = self._last_vocals or self._last_inst
        if target:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(target)))

    def _emit_send_to_rvc(self) -> None:
        if self._last_vocals:
            self.send_to_rvc.emit(self._last_vocals, self._last_inst)

    def _set_busy(self, busy: bool) -> None:
        for w in (self.input_edit, self.btn_pick_song, self.model_combo, self.out_edit, self.btn_pick_out, self.btn_run):
            w.setEnabled(not busy)
        self.btn_cancel.setVisible(busy)
        self.progress_bar.setVisible(busy)
        self.btn_run.setText("分离中…" if busy else "开始分离")

    def _start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        src = self.input_edit.text().strip().strip('"')
        if not src or not os.path.isfile(src):
            self.status_label.setText("请先选择有效的音频文件。")
            return
        py_exe = _gsv_python_exe(self._project_dir)
        if not os.path.isfile(py_exe):
            self.status_label.setText("未找到内置 GPU 运行环境（GPT-SoVITS\\runtime\\python.exe）。")
            return
        out_dir = self.out_edit.text().strip().strip('"')
        if not out_dir:
            out_dir = os.path.join(os.path.dirname(os.path.abspath(src)), f"{Path(src).stem}_分离")
        model_key = str(self.model_combo.currentData() or SEPARATION_MODELS[0][0])

        self._prepare_gpu_cb()
        self._set_busy(True)
        self.progress_bar.setValue(5)
        self.status_label.setText("正在启动本地人声分离进程…")
        self._log_cb("info", f"开始歌曲分离：{os.path.basename(src)}（模型：{model_key}）")

        cmd = [
            py_exe,
            os.path.join(self._project_dir, "mambotts", "infra", "uvr_worker.py"),
            "--input",
            os.path.abspath(src),
            "--output-dir",
            os.path.abspath(out_dir),
            "--model",
            model_key,
            "--project-dir",
            self._project_dir,
        ]
        worker = _JsonWorkerThread(cmd, self._project_dir)
        worker.signals.progress.connect(self._on_progress)
        worker.signals.done.connect(self._on_done)
        self._worker = worker
        worker.start()

    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.status_label.setText("正在取消分离任务…")

    def _on_progress(self, pct: int, stage: str) -> None:
        self.progress_bar.setValue(max(0, min(100, pct)))
        if stage:
            self.status_label.setText(stage)

    def _on_done(self, payload: dict) -> None:
        self._worker = None
        self._set_busy(False)
        if payload.get("canceled"):
            self.status_label.setText("已取消歌曲分离。")
            self._log_cb("info", "已取消歌曲分离。")
            return
        if payload.get("ok"):
            self._last_vocals = str(payload.get("vocals") or "")
            self._last_inst = str(payload.get("instrumental") or "")
            self.vocals_label.setText(os.path.basename(self._last_vocals) or "无")
            self.vocals_label.setToolTip(self._last_vocals)
            self.inst_label.setText(os.path.basename(self._last_inst) or "无")
            self.inst_label.setToolTip(self._last_inst)
            self.btn_play_vocals.setEnabled(bool(self._last_vocals))
            self.btn_play_inst.setEnabled(bool(self._last_inst))
            self.btn_open_res.setEnabled(bool(self._last_vocals or self._last_inst))
            self.btn_send_rvc.setEnabled(bool(self._last_vocals))
            self.status_label.setText("歌曲分离完成！可试听或一键送到声音替换。")
            self._log_cb("ok", f"歌曲分离完成 → {self._last_vocals}")
        else:
            msg = str(payload.get("message") or "分离失败")
            first_line = msg.splitlines()[0][:80]
            self.status_label.setText(f"分离失败：{first_line}")
            self._log_cb("error", f"歌曲分离失败：{msg}")


# ---------------------------------------------------------------------------
# Page 2: Voice Conversion & Song Mixing (RVC)
# ---------------------------------------------------------------------------


class VoiceConvertView(QWidget):
    """Replace singing/speaking vocals using local RVC .pth/.index models."""

    preview_audio = Signal(str)

    def __init__(
        self,
        *,
        project_dir: str,
        prepare_gpu_cb: Callable[[], None],
        log_cb: Callable[[str, str], None],
        config: AppConfig | None = None,
        on_config_changed: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._project_dir = os.path.abspath(project_dir)
        self._prepare_gpu_cb = prepare_gpu_cb
        self._log_cb = log_cb
        self._config = config
        self._on_config_changed = on_config_changed
        self.rvc_repo = RvcModelRepository(self._project_dir)
        self._models: list[RvcModelPreset] = []
        self._worker: _JsonWorkerThread | None = None
        self._last_vocals = ""
        self._last_mixed = ""
        self.setAcceptDrops(True)
        self._build_ui()
        self._restore_from_config()
        self.refresh_models()

    def _notify_config_changed(self) -> None:
        if self._on_config_changed is not None:
            self._on_config_changed()

    def _restore_from_config(self) -> None:
        cfg = self._config
        if cfg is None:
            return
        if cfg.rvc_output_dir:
            with QSignalBlocker(self.out_edit):
                self.out_edit.setText(os.path.normpath(cfg.rvc_output_dir))
        with QSignalBlocker(self.pitch_spin):
            self.pitch_spin.setValue(max(-12, min(12, int(cfg.rvc_pitch))))
        idx_int = max(0, min(100, int(round(float(cfg.rvc_index_rate) * 100))))
        with QSignalBlocker(self.index_slider):
            self.index_slider.setValue(idx_int)
        self.index_val.setText(f"{idx_int / 100.0:.2f}")

    def apply_to_config(self, cfg: AppConfig) -> None:
        cfg.rvc_output_dir = self.out_edit.text().strip().strip('"')
        model_id = str(self.model_combo.currentData() or "").strip()
        if model_id:
            cfg.rvc_model_id = model_id
        cfg.rvc_pitch = int(self.pitch_spin.value())
        cfg.rvc_index_rate = round(self.index_slider.value() / 100.0, 2)

    @staticmethod
    def _looks_like_instrumental(path: str) -> bool:
        name = os.path.basename(path).lower()
        return any(k in name for k in ("伴奏", "inst", "accompaniment", "no_vocal", "bgm", "karaoke"))

    def dragEnterEvent(self, event) -> None:
        paths = _extract_dropped_paths(event.mimeData())
        ok = any(
            _is_audio_file(p)
            or (os.path.isfile(p) and os.path.splitext(p)[1].lower() in _RVC_DROP_EXTS)
            for p in paths
        )
        if ok:
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event) -> None:
        paths = _extract_dropped_paths(event.mimeData())
        audio_paths = [p for p in paths if _is_audio_file(p)]
        rvc_paths = [
            p
            for p in paths
            if os.path.isfile(p) and os.path.splitext(p)[1].lower() in _RVC_DROP_EXTS
        ]

        if audio_paths:
            for p in audio_paths:
                if self._looks_like_instrumental(p):
                    self.inst_edit.setText(p)
                else:
                    self.vocals_edit.setText(p)
            names = "、".join(os.path.basename(p) for p in audio_paths[:2])
            self.status_label.setText(f"已拖入音频：{names}")

        if rvc_paths:
            os.makedirs(self.rvc_repo.models_dir, exist_ok=True)
            copied: list[str] = []
            for src in rvc_paths:
                dst = os.path.join(self.rvc_repo.models_dir, os.path.basename(src))
                if os.path.abspath(src) != os.path.abspath(dst):
                    shutil.copyfile(src, dst)
                copied.append(os.path.basename(src))
            self.refresh_models()
            self.status_label.setText(f"已导入 RVC 模型文件：{'、'.join(copied)}")

        if audio_paths or rvc_paths:
            event.acceptProposedAction()
            return
        event.ignore()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(SP_MD)

        card = ModuleCard(
            "RVC 声音替换与伴奏混音",
            body_margins=(SP_LG, SP_MD, SP_LG, SP_MD),
            body_spacing=SP_MD,
        )

        # ---- Audio inputs well ----
        in_well = QFrame()
        in_well.setObjectName("WellBox")
        in_col = QVBoxLayout(in_well)
        in_col.setContentsMargins(SP_MD, SP_MD, SP_MD, SP_MD)
        in_col.setSpacing(SP_SM)

        r_voc = QHBoxLayout()
        r_voc.setSpacing(SP_SM)
        lbl_v = QLabel("待换人声")
        lbl_v.setObjectName("MutedBody")
        lbl_v.setFixedWidth(64)
        self.vocals_edit = _DropLineEdit(mode="audio")
        self.vocals_edit.setObjectName("CleanInput")
        self.vocals_edit.setFixedHeight(INPUT_H)
        self.vocals_edit.setPlaceholderText("拖拽或选择纯人声/干声（可从「歌曲分离」一键送入）")
        self.btn_pick_voc = QPushButton("选择人声")
        self.btn_pick_voc.setObjectName("OutlineBtn")
        self.btn_pick_voc.setFixedHeight(INPUT_H)
        self.btn_pick_voc.setCursor(Qt.PointingHandCursor)
        self.btn_pick_voc.clicked.connect(self._pick_vocals)
        r_voc.addWidget(lbl_v)
        r_voc.addWidget(self.vocals_edit, 1)
        r_voc.addWidget(self.btn_pick_voc)
        in_col.addLayout(r_voc)

        r_ins = QHBoxLayout()
        r_ins.setSpacing(SP_SM)
        lbl_i = QLabel("可选伴奏")
        lbl_i.setObjectName("MutedBody")
        lbl_i.setFixedWidth(64)
        self.inst_edit = _DropLineEdit(mode="audio")
        self.inst_edit.setObjectName("CleanInput")
        self.inst_edit.setFixedHeight(INPUT_H)
        self.inst_edit.setPlaceholderText("拖拽或选择伴奏（留空只导出纯人声，填入将自动混音）")
        self.btn_pick_ins = QPushButton("选择伴奏")
        self.btn_pick_ins.setObjectName("OutlineBtn")
        self.btn_pick_ins.setFixedHeight(INPUT_H)
        self.btn_pick_ins.setCursor(Qt.PointingHandCursor)
        self.btn_pick_ins.clicked.connect(self._pick_inst)
        r_ins.addWidget(lbl_i)
        r_ins.addWidget(self.inst_edit, 1)
        r_ins.addWidget(self.btn_pick_ins)
        in_col.addLayout(r_ins)

        r_out = QHBoxLayout()
        r_out.setSpacing(SP_SM)
        lbl_o = QLabel("输出目录")
        lbl_o.setObjectName("MutedBody")
        lbl_o.setFixedWidth(64)
        self.out_edit = _DropLineEdit(mode="dir")
        self.out_edit.setObjectName("CleanInput")
        self.out_edit.setFixedHeight(INPUT_H)
        self.out_edit.setPlaceholderText("拖拽或浏览目录（留空默认输出到待换人声所在目录）")
        self.out_edit.textChanged.connect(lambda _t: self._notify_config_changed())
        self.btn_pick_out = QPushButton("浏览")
        self.btn_pick_out.setObjectName("OutlineBtn")
        self.btn_pick_out.setFixedHeight(INPUT_H)
        self.btn_pick_out.setCursor(Qt.PointingHandCursor)
        self.btn_pick_out.clicked.connect(self._pick_out_dir)
        r_out.addWidget(lbl_o)
        r_out.addWidget(self.out_edit, 1)
        r_out.addWidget(self.btn_pick_out)
        in_col.addLayout(r_out)

        card.body_layout.addWidget(in_well)

        # ---- Model & params well ----
        param_well = QFrame()
        param_well.setObjectName("WellBox")
        param_col = QVBoxLayout(param_well)
        param_col.setContentsMargins(SP_MD, SP_MD, SP_MD, SP_MD)
        param_col.setSpacing(SP_SM)

        r_mod = QHBoxLayout()
        r_mod.setSpacing(SP_SM)
        lbl_m = QLabel("RVC 模型")
        lbl_m.setObjectName("MutedBody")
        lbl_m.setFixedWidth(64)
        self.model_combo = QComboBox()
        _setup_clean_combo(self.model_combo, self)
        self.model_combo.currentIndexChanged.connect(lambda _i: self._notify_config_changed())
        self.btn_refresh = QPushButton()
        self.btn_refresh.setObjectName("OutlineBtn")
        self.btn_refresh.setFixedSize(INPUT_H, INPUT_H)
        self.btn_refresh.setIcon(
            stateful_icon("refresh", THEME["muted"], THEME["text"], THEME["disabled"], size=14)
        )
        self.btn_refresh.setIconSize(QSize(14, 14))
        self.btn_refresh.setCursor(Qt.PointingHandCursor)
        self.btn_refresh.setToolTip("重新扫描 rvc_models/ 目录")
        self.btn_refresh.clicked.connect(self.refresh_models)

        self.btn_open_rvc_dir = QPushButton("RVC 目录")
        self.btn_open_rvc_dir.setObjectName("OutlineBtn")
        self.btn_open_rvc_dir.setFixedHeight(INPUT_H)
        self.btn_open_rvc_dir.setCursor(Qt.PointingHandCursor)
        self.btn_open_rvc_dir.setToolTip("打开 rvc_models/ 文件夹（放入角色 .pth 和可选 .index 文件）")
        self.btn_open_rvc_dir.clicked.connect(self._open_rvc_dir)

        r_mod.addWidget(lbl_m)
        r_mod.addWidget(self.model_combo, 1)
        r_mod.addWidget(self.btn_refresh)
        r_mod.addWidget(self.btn_open_rvc_dir)
        param_col.addLayout(r_mod)

        r_tune = QHBoxLayout()
        r_tune.setSpacing(SP_MD)
        lbl_p = QLabel("升降调")
        lbl_p.setObjectName("MutedBody")
        self.pitch_spin = QSpinBox()
        self.pitch_spin.setRange(-12, 12)
        self.pitch_spin.setValue(0)
        self.pitch_spin.setSuffix(" 半音")
        self.pitch_spin.setFixedHeight(INPUT_H)
        self.pitch_spin.setToolTip("男转女通常 +12，女转男通常 -12，同性别保持 0")
        self.pitch_spin.valueChanged.connect(lambda _v: self._notify_config_changed())

        lbl_idx = QLabel("特征检索")
        lbl_idx.setObjectName("MutedBody")
        self.index_slider = WarmSpeedSlider()
        self.index_slider.setRange(0, 100)
        self.index_slider.setValue(75)
        self.index_slider.setMinimumWidth(90)
        self.index_val = QLabel("0.75")
        self.index_val.setObjectName("BadgeNeutral")
        self.index_val.setFixedSize(44, 22)
        self.index_val.setAlignment(Qt.AlignCenter)
        self.index_slider.valueChanged.connect(self._on_index_rate_changed)

        r_tune.addWidget(lbl_p)
        r_tune.addWidget(self.pitch_spin)
        r_tune.addSpacing(SP_SM)
        r_tune.addWidget(lbl_idx)
        r_tune.addWidget(self.index_slider, 1)
        r_tune.addWidget(self.index_val)
        param_col.addLayout(r_tune)

        card.body_layout.addWidget(param_well)

        # ---- Progress & actions ----
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        card.body_layout.addWidget(self.progress_bar)

        act_row = QHBoxLayout()
        act_row.setSpacing(SP_SM)
        self.status_label = QLabel("将 RVC 模型（.pth + 可选 .index）放入 rvc_models/<角色名>/ 即可使用")
        self.status_label.setObjectName("MutedBody")
        act_row.addWidget(self.status_label, 1)

        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setObjectName("OutlineBtn")
        self.btn_cancel.setFixedHeight(PRIMARY_H)
        self.btn_cancel.setCursor(Qt.PointingHandCursor)
        self.btn_cancel.clicked.connect(self._cancel)
        self.btn_cancel.hide()
        act_row.addWidget(self.btn_cancel)

        self.btn_run = QPushButton("开始换声")
        self.btn_run.setObjectName("PrimaryBtn")
        self.btn_run.setFixedHeight(PRIMARY_H)
        self.btn_run.setMinimumWidth(120)
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.clicked.connect(self._start)
        act_row.addWidget(self.btn_run)
        card.body_layout.addLayout(act_row)

        root.addWidget(card)

        # ---- Output card ----
        res_card = ModuleCard(
            "换声结果",
            body_margins=(SP_LG, SP_MD, SP_LG, SP_MD),
            body_spacing=SP_SM,
        )
        res_well = QFrame()
        res_well.setObjectName("WellBox")
        res_col = QVBoxLayout(res_well)
        res_col.setContentsMargins(SP_MD, SP_MD, SP_MD, SP_MD)
        res_col.setSpacing(SP_SM)

        r_rv = QHBoxLayout()
        r_rv.setSpacing(SP_SM)
        lbl_rv = QLabel("换声人声")
        lbl_rv.setObjectName("MutedBody")
        lbl_rv.setFixedWidth(64)
        self.out_vocals_label = QLabel("尚未生成")
        self.out_vocals_label.setObjectName("MutedBody")
        self.btn_play_voc = QPushButton("试听")
        self.btn_play_voc.setObjectName("OutlineBtn")
        self.btn_play_voc.setFixedHeight(28)
        self.btn_play_voc.setEnabled(False)
        self.btn_play_voc.setCursor(Qt.PointingHandCursor)
        self.btn_play_voc.clicked.connect(lambda: self._preview(self._last_vocals))
        r_rv.addWidget(lbl_rv)
        r_rv.addWidget(self.out_vocals_label, 1)
        r_rv.addWidget(self.btn_play_voc)
        res_col.addLayout(r_rv)

        r_rm = QHBoxLayout()
        r_rm.setSpacing(SP_SM)
        lbl_rm = QLabel("混音成品")
        lbl_rm.setObjectName("MutedBody")
        lbl_rm.setFixedWidth(64)
        self.out_mixed_label = QLabel("尚未生成（需填入伴奏）")
        self.out_mixed_label.setObjectName("MutedBody")
        self.btn_play_mix = QPushButton("试听")
        self.btn_play_mix.setObjectName("OutlineBtn")
        self.btn_play_mix.setFixedHeight(28)
        self.btn_play_mix.setEnabled(False)
        self.btn_play_mix.setCursor(Qt.PointingHandCursor)
        self.btn_play_mix.clicked.connect(lambda: self._preview(self._last_mixed))
        r_rm.addWidget(lbl_rm)
        r_rm.addWidget(self.out_mixed_label, 1)
        r_rm.addWidget(self.btn_play_mix)
        res_col.addLayout(r_rm)

        res_card.body_layout.addWidget(res_well)

        foot = QHBoxLayout()
        foot.addStretch(1)
        self.btn_open_res = QPushButton("打开输出目录")
        self.btn_open_res.setObjectName("OutlineBtn")
        self.btn_open_res.setFixedHeight(32)
        self.btn_open_res.setEnabled(False)
        self.btn_open_res.setCursor(Qt.PointingHandCursor)
        self.btn_open_res.clicked.connect(self._open_result_dir)
        foot.addWidget(self.btn_open_res)
        res_card.body_layout.addLayout(foot)

        root.addWidget(res_card)
        root.addStretch(1)

    def load_from_separation(self, vocals_path: str, inst_path: str) -> None:
        if vocals_path:
            self.vocals_edit.setText(os.path.normpath(vocals_path))
        if inst_path:
            self.inst_edit.setText(os.path.normpath(inst_path))
        self.status_label.setText("已自动填入分离出的人声与伴奏，选择 RVC 角色后点「开始换声」即可！")

    def _on_index_rate_changed(self, value: int) -> None:
        self.index_val.setText(f"{value / 100.0:.2f}")
        self._notify_config_changed()

    def refresh_models(self) -> None:
        os.makedirs(self.rvc_repo.models_dir, exist_ok=True)
        prev = str(self.model_combo.currentData() or "").strip()
        if not prev and self._config is not None:
            prev = (self._config.rvc_model_id or "").strip()
        self._models = self.rvc_repo.scan()
        with QSignalBlocker(self.model_combo):
            self.model_combo.clear()
            if not self._models:
                self.model_combo.addItem("（暂未检测到 RVC 模型 · 请点击右侧「RVC 目录」放入 .pth）", "")
                return
            target_idx = 0
            for idx, m in enumerate(self._models):
                suffix = "（含索引）" if m.index_path else ""
                self.model_combo.addItem(f"{m.display_name}{suffix}", m.id)
                if m.id == prev:
                    target_idx = idx
            self.model_combo.setCurrentIndex(target_idx)

    def _open_rvc_dir(self) -> None:
        os.makedirs(self.rvc_repo.models_dir, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.rvc_repo.models_dir))

    def _pick_vocals(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择待换声人声", "", _AUDIO_FILTER)
        if path:
            self.vocals_edit.setText(os.path.normpath(path))

    def _pick_inst(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择伴奏音频", "", _AUDIO_FILTER)
        if path:
            self.inst_edit.setText(os.path.normpath(path))

    def _pick_out_dir(self) -> None:
        cur = self.out_edit.text().strip().strip('"')
        start_dir = cur if (cur and os.path.isdir(cur)) else _known_desktop()
        folder = QFileDialog.getExistingDirectory(self, "选择换声输出目录", start_dir)
        if folder:
            self.out_edit.setText(os.path.normpath(folder))
            self._notify_config_changed()

    def _preview(self, path: str) -> None:
        if path and os.path.isfile(path):
            self.preview_audio.emit(path)

    def _open_result_dir(self) -> None:
        target = self._last_mixed or self._last_vocals
        if target:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(target)))

    def _set_busy(self, busy: bool) -> None:
        for w in (
            self.vocals_edit,
            self.btn_pick_voc,
            self.inst_edit,
            self.btn_pick_ins,
            self.out_edit,
            self.btn_pick_out,
            self.model_combo,
            self.btn_refresh,
            self.pitch_spin,
            self.index_slider,
            self.btn_run,
        ):
            w.setEnabled(not busy)
        self.btn_cancel.setVisible(busy)
        self.progress_bar.setVisible(busy)
        self.btn_run.setText("换声中…" if busy else "开始换声")

    def _start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        src = self.vocals_edit.text().strip().strip('"')
        if not src or not os.path.isfile(src):
            self.status_label.setText("请先选择有效的待换声人声音频。")
            return
        model_id = str(self.model_combo.currentData() or "")
        preset = self.rvc_repo.get(model_id) if model_id else None
        if preset is None:
            self.status_label.setText("请先在 rvc_models/ 中放入 RVC 模型（.pth），然后点击刷新。")
            return
        py_exe = _gsv_python_exe(self._project_dir)
        if not os.path.isfile(py_exe):
            self.status_label.setText("未找到内置 GPU 运行环境（GPT-SoVITS\\runtime\\python.exe）。")
            return
        out_dir = self.out_edit.text().strip().strip('"') or os.path.dirname(os.path.abspath(src))
        inst = self.inst_edit.text().strip().strip('"')

        self._prepare_gpu_cb()
        self._set_busy(True)
        self.progress_bar.setValue(5)
        self.status_label.setText(f"正在启动 RVC 声音替换（{preset.display_name}）…")
        self._log_cb("info", f"开始 RVC 声音替换：{os.path.basename(src)} → {preset.display_name}")

        cmd = [
            py_exe,
            os.path.join(self._project_dir, "mambotts", "infra", "rvc_worker.py"),
            "--input",
            os.path.abspath(src),
            "--model-pth",
            preset.pth_path,
            "--index-path",
            preset.index_path,
            "--model-name",
            preset.display_name,
            "--output-dir",
            os.path.abspath(out_dir),
            "--project-dir",
            self._project_dir,
            "--pitch",
            str(int(self.pitch_spin.value())),
            "--index-rate",
            f"{self.index_slider.value() / 100.0:.2f}",
        ]
        if inst and os.path.isfile(inst):
            cmd.extend(["--instrumental", os.path.abspath(inst)])

        worker = _JsonWorkerThread(cmd, self._project_dir)
        worker.signals.progress.connect(self._on_progress)
        worker.signals.done.connect(self._on_done)
        self._worker = worker
        worker.start()

    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.status_label.setText("正在取消换声任务…")

    def _on_progress(self, pct: int, stage: str) -> None:
        self.progress_bar.setValue(max(0, min(100, pct)))
        if stage:
            self.status_label.setText(stage)

    def _on_done(self, payload: dict) -> None:
        self._worker = None
        self._set_busy(False)
        if payload.get("canceled"):
            self.status_label.setText("已取消声音替换。")
            self._log_cb("info", "已取消声音替换。")
            return
        if payload.get("ok"):
            self._last_vocals = str(payload.get("vocals") or "")
            self._last_mixed = str(payload.get("mixed") or "")
            self.out_vocals_label.setText(os.path.basename(self._last_vocals) or "无")
            self.out_vocals_label.setToolTip(self._last_vocals)
            self.out_mixed_label.setText(
                os.path.basename(self._last_mixed) if self._last_mixed else "未混音（未指定伴奏）"
            )
            self.out_mixed_label.setToolTip(self._last_mixed)
            self.btn_play_voc.setEnabled(bool(self._last_vocals))
            self.btn_play_mix.setEnabled(bool(self._last_mixed))
            self.btn_open_res.setEnabled(bool(self._last_vocals or self._last_mixed))
            self.status_label.setText("声音替换完成！可点击试听。")
            self._log_cb("ok", f"RVC 声音替换完成 → {self._last_mixed or self._last_vocals}")
            if self._last_mixed or self._last_vocals:
                self.preview_audio.emit(self._last_mixed or self._last_vocals)
        else:
            msg = str(payload.get("message") or "声音替换失败")
            first_line = msg.splitlines()[0][:80]
            self.status_label.setText(f"换声失败：{first_line}")
            self._log_cb("error", f"RVC 声音替换失败：{msg}")
