"""Bounded CN inventory use for one outstanding daily commission."""

from __future__ import annotations

import hashlib
import os
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path, PureWindowsPath

import psutil
import win32gui
import win32process

from src.core.game_window import local_capture_hwnd
from src.core.user_data import USER_DATA
from src.data.feature_list import FeatureList
from src.data.page import page_main, page_menu
from src.image.commission_items import (
    bag_candidates,
    on_items_page,
    read_detail,
    read_gain,
    read_quantity,
    removed_last,
    visible_items,
)
from src.image.frame_processes import make_hsv_isolator, uid_rect
from src.image.hsv_config import HSVRange
from src.interaction.child_session import is_child_session_interaction, is_child_session_window
from src.interaction.cloud_game import CloudCapture
from src.tasks.queue_members import ReviewRequired


def supports_inventory(task):
    """Commission names persist in Chinese on all servers. Check the actual client and both locales."""
    if task.runtime_locale != "zh_CN" or task.lang.locale != "zh_CN":
        return False
    device = getattr(task.executor, "device_manager", None)
    window = getattr(device, "hwnd_window", None)
    path = getattr(window, "exe_full_path", None)
    if device is None or not isinstance(path, str) or not PureWindowsPath(path).is_absolute():
        return False
    return (
        PureWindowsPath(path).name.casefold() == "azurpromilia.exe"
        and not is_child_session_window(window)
        and not is_child_session_interaction(task.executor.interaction)
        and not isinstance(device.capture_method, CloudCapture)
        and isinstance(task.lang.commission.payment, re.Pattern)
        and bool(task.lang.commission.daily_spend)
    )


def _window(task):
    device = task.executor.device_manager
    hwnd = local_capture_hwnd(device.hwnd_window)
    if (
        not hwnd
        or not device.capture_method
        or not win32gui.IsWindowVisible(hwnd)
        or not win32gui.IsWindowEnabled(hwnd)
        or hwnd != win32gui.GetForegroundWindow()
        or win32gui.GetClassName(hwnd) != "UnityWndClass"
    ):
        return None
    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    proc = psutil.Process(pid)
    if proc.name().casefold() != "azurpromilia.exe":
        return None
    # 国服每日在北京时间 04:00 刷新。
    day = (datetime.now(UTC) + timedelta(hours=4)).date()
    return (
        hwnd,
        pid,
        proc.create_time(),
        device.capture_method,
        task.executor.interaction,
        task.current_account_id,
        day,
    )


def _role(task, frame):
    """只在内存比较角色，不把标识交给带日志、截图的任务 OCR。"""
    height, width = frame.shape[:2]
    x, y, w, h = uid_rect(width, height)

    def read(area):
        result = task.executor.ocr_lib().ocr(area.copy())
        words = result[0] if result else None
        if not words or any(not 0.95 <= confidence <= 1 for _, (_, confidence) in words):
            return ""
        return "".join(text for _, (text, _) in words).strip()

    digits = read(frame[y : y + h, x : x + w, :3])
    if not re.fullmatch(r"[0-9]{5,20}", digits):
        return None
    # The wider strip must also contain the UID label. Reject a clipped first digit.
    label = read(frame[height - round(height / 32) :, width // 16 : round(width * 0.16), :3])
    if not re.fullmatch(r"UID\s*[:：]?\s*" + digits, label):
        return None
    return hashlib.sha256(digits.encode("ascii")).hexdigest()


class SupplySession:
    def __init__(self, task):
        self.task = task
        self.window = _window(task)
        self.role = None
        self.last_use = None
        self.before_battle = None
        self.context = vars(task).get("queue_context")
        self.message = task.tr("请核对委托体力和道具库存，已停止自动操作。")
        self.check()
        if self.context and self.context.pending_review:
            raise ReviewRequired(self.message)

    def check(self):
        self.task.executor.check_enabled()
        if self.context:
            self.context.check()
            self.context.check_target()
        if not supports_inventory(self.task) or not self.window or _window(self.task) != self.window:
            raise ReviewRequired(self.message)

    def bind_world(self):
        """Start from two frames of the active world, before checking daily progress."""
        self.check()
        if self.role or not self.task.ui_ensure(page_main):
            raise ReviewRequired(self.message)
        if not self.pair(lambda frame: True if self.task._ui_page_appear_in_frame(page_main, frame) else None):
            raise ReviewRequired(self.message)

    def authorize_use(self):
        self.check()
        if (
            self.task.commission_name != "银光闪闪"
            or self.task._sub_task_cfg("每日体力不足时使用库存体力药") is not True
        ):
            raise ReviewRequired(self.message)

    def same_role(self, frame):
        self.check()
        role = _role(self.task, frame)
        if not role or (self.role is not None and role != self.role):
            raise ReviewRequired(self.message)
        self.role = role

    @property
    def pending(self) -> Path:
        if not self.role:
            raise ReviewRequired(self.message)
        return USER_DATA / "commission" / (self.role + ".pending")

    def reconcile(self, progress, balance):
        """A previous use requires independent receipt and inventory proof before wallet reconciliation."""
        return self.reconcile_wallet(self.pending, progress, balance, self.check)

    @staticmethod
    def reconcile_wallet(pending, progress, balance, check):
        if not pending.is_file() or type(balance) is not int:
            return False
        if pending.is_symlink() or pending.stat().st_size > 256:
            return False
        record = pending.read_bytes()
        parts = record.splitlines()
        if len(parts) != 2:
            return False
        try:
            kind, stamp, power, stock, used, score = map(int, parts[0].split())
        except ValueError:
            return False
        if (
            kind not in (1, 2)
            or not 0 <= power < 30
            or not 1 <= stock <= 9999
            or (used, score) != (progress.used, progress.score)
            or not 0 <= time.time_ns() - stamp <= 90_000_000_000
            or (stamp // 1_000_000_000 + 14400) // 86400 != (int(time.time()) + 14400) // 86400
            or parts[1] != f"received 60 {stock - 1}".encode()
            or balance - power not in (60, 61)
        ):
            return False
        check()
        if pending.read_bytes() != record:
            return False
        pending.unlink()
        return True

    def fresh(self, frame):
        executor = self.task.executor
        stamp = executor._last_frame_time
        if executor._frame is not frame or not 0 <= time.time() - stamp < 2.5:
            raise ReviewRequired(self.message)
        return stamp

    def pair(self, inspect):
        previous = None
        for frame in self.task.loop(10, raise_if_time_out=False):
            if frame is None or self.task.is_loading_screen(frame):
                previous = None
                continue
            self.check()
            start = self.fresh(frame)
            reading = inspect(frame)
            if reading is not None:
                self.same_role(frame)
            self.check()
            if self.fresh(frame) != start:
                raise ReviewRequired(self.message)
            if (
                reading is not None
                and previous
                and previous[0] is not frame
                and reading == previous[1]
                and 0 < start - previous[2] < 2.5
            ):
                return reading
            previous = frame, reading, start
        return None

    def click(self, point):
        self.check()
        if not point or self.task.click(*point) is False:
            raise ReviewRequired(self.message)

    def _entry(self, frame):
        if self.task._ui_page_appear_in_frame(page_menu, frame):
            icon = self.task.find_one(
                FeatureList.menu_backpack,
                frame=frame,
                mask_function=make_hsv_isolator(HSVRange.WHITE, invert=False),
                box=self.task.box_of_screen(0.55, 0.85, 0.65, 0.95),
            )
            if icon:
                return icon.center()
        return None

    def open_inventory(self):
        if not self.task.ui_ensure(page_menu):
            raise ReviewRequired(self.message)
        self.click(self.pair(self._entry))

    def close_inventory(self):
        self.check()
        self.task.send_key("esc")

    def replenish(self, progress, power, cost):
        """仅点两次不同页面的「使用」各一次。不得用购买原初之流的加号。"""
        if not progress.units(cost) or cost != 30 or type(power) is not int or not 0 <= power < cost:
            return False
        if self.pending.exists():
            return False
        if self.context and self.context.pending_review:
            raise ReviewRequired(self.message)
        self.authorize_use()
        self.open_inventory()
        choice = self.pair(lambda f: bag_candidates(self.task, f))
        if not choice:
            if not self.pair(lambda f: True if on_items_page(self.task, f) else None):
                raise ReviewRequired(self.message)
            self.close_inventory()
            return False
        self.click(choice.button)
        before = None

        def selected(frame):
            nonlocal before
            row = read_detail(self.task, frame)
            if row and row.stock == 1:
                before = visible_items(frame)
                if not before or len(before) <= row.slot:
                    return None
            return row

        detail = self.pair(selected)
        if not detail or (choice.name, choice.stock, choice.slot) != (detail.name, detail.stock, detail.slot):
            raise ReviewRequired(self.message)
        self.authorize_use()
        self.click(detail.button)

        def quote(frame):
            return read_quantity(self.task, frame, detail, power)

        confirm = self.pair(quote)
        if not confirm:
            raise ReviewRequired(self.message)
        # 在确认前持久化。只有明确尚未发出，或三种回执齐全时才可撤回。
        self.pending.parent.mkdir(parents=True, exist_ok=True)
        with self.pending.open("x", encoding="ascii") as out:
            kind = 2 if choice.name == self.task.lang.commission.timed_droplet else 1
            out.write(f"{kind} {time.time_ns()} {power} {choice.stock} {progress.used} {progress.score}\n")
            out.flush()
            os.fsync(out.fileno())
        try:
            if self.pair(quote) != confirm:
                raise ReviewRequired(self.message)
            self.authorize_use()
        except BaseException:
            self.pending.unlink()
            raise
        self.last_use = time.monotonic()
        self.click(confirm)
        self.click(self.pair(lambda f: read_gain(self.task, f)))
        if detail.stock == 1:

            def disappeared(frame):
                if on_items_page(self.task, frame) and removed_last(before, visible_items(frame), detail.slot):
                    return True
                return None

            verified = self.pair(disappeared)
        else:
            after = self.pair(lambda f: read_detail(self.task, f))
            verified = after and after.name == detail.name and after.stock == detail.stock - 1
        self.check()
        if not verified and not self.pair(lambda f: True if on_items_page(self.task, f) else None):
            raise ReviewRequired(self.message)
        if verified:
            with self.pending.open("a", encoding="ascii") as out:
                out.write(f"received 60 {detail.stock - 1}\n")
                out.flush()
                os.fsync(out.fileno())
        self.close_inventory()
        return bool(verified)

    def credited(self, before, after):
        if type(before) is not int or type(after) is not int or self.last_use is None:
            return False
        # 在一次短流程中允许多回复一点。仅用药、成功页和库存三者都已核实时调用。
        elapsed = time.monotonic() - self.last_use
        return 0 <= elapsed <= 90 and after - before in (60, 61)
