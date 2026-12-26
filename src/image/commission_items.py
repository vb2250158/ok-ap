"""Read the CN inventory and its independent item quantity dialog."""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class Item:
    name: str
    stock: int
    button: tuple[int, int]
    slot: int = -1


def _read(task, frame, rect, height=720, *, line=False):
    left, top, right, bottom = rect
    box = task.box_of_screen(left / 1280, top / 720, right / 1280, bottom / 720)
    return task.ocr(box=box, frame=frame, target_height=height, threshold=0.1, det=not line)


def _single(rows):
    return rows[0] if len(rows) == 1 and 0.95 <= rows[0].confidence <= 1 else None


def _image(frame):
    return cv2.resize(frame[:, :, :3], (1280, 720), interpolation=cv2.INTER_AREA)


def _dark_button(pixels):
    dark = pixels.max(axis=2) < 100
    white = pixels.min(axis=2) > 195
    return dark.mean() >= 0.86 and 0.008 < white.mean() < 0.075


def _droplet(icon):
    mask = cv2.inRange(icon, (90, 90, 135), (148, 255, 255))
    return 280 <= cv2.countNonZero(mask) <= 1000 and cv2.countNonZero(mask[-22:]) >= 70


COLUMNS = (154, 253, 353, 452, 552, 651, 751, 850)


def visible_items(frame):
    """Read the complete visible sequence, retaining only tiny in-memory icon samples.

    A full viewport is valid. Missing items, holes or unrecognised slots cannot
    prove a disappearance. Do not require the entire bag to fit in one view.
    """
    image = _image(frame)
    items = []
    end = False
    for y in (185, 296, 407, 518, 629):
        for x in COLUMNS:
            patch = image[y - 33 : y + 32, x - 34 : x + 34]
            if (patch.min(axis=2) > 211).mean() >= 0.07:
                if end:
                    return None
                items.append(cv2.resize(patch, (24, 24), interpolation=cv2.INTER_AREA))
            elif 52 < patch.max() < 160 and patch.max(axis=2).std() < 15:
                end = True
            else:
                return None
    return items


def removed_last(before, after, slot):
    if not before or after is None or not 0 <= slot < len(before):
        return False
    if len(after) != len(before) - 1 and not len(before) == len(after) == 5 * len(COLUMNS):
        return False

    def same(left, right):
        return cv2.absdiff(left, right).mean() < 12

    if any(same(before[slot], icon) for icon in after):
        return False
    remainder = before[:slot] + before[slot + 1 :]
    return all(same(icon, after[i]) for i, icon in enumerate(remainder))


def on_items_page(task, frame):
    language = task.lang.commission
    title = _single(_read(task, frame, (26, 18, 155, 71)))
    tab = _single(_read(task, frame, (16, 139, 101, 218), 2160))
    return bool(title and title.name == language.bag and tab and tab.name == language.bag_items)


def bag_candidates(task, frame):
    """The eight-column item page differs from the nine-column home materials page.

    Grid colour is only a hint for selecting a card. The detail and dialog must independently
    name the item and state the quantity, effect and balance before consumption.
    """
    language = task.lang.commission
    if not on_items_page(task, frame):
        return None
    hsv = cv2.cvtColor(_image(frame), cv2.COLOR_BGR2HSV)
    timed, normal = [], []
    # Only inspect the first visible line. A different layout must not shift the pick to another item.
    for x in COLUMNS:
        if not _droplet(hsv[148:219, x - 37 : x + 37]):
            continue
        clock = cv2.inRange(hsv[195:214, x - 40 : x - 22], (0, 120, 145), (38, 255, 255))
        if cv2.countNonZero(clock) >= 20:
            timed.append(x)
        elif cv2.countNonZero(cv2.inRange(hsv[148:172, x - 37 : x + 37], (90, 90, 135), (148, 255, 255))) < 35:
            normal.append(x)
    choices = timed or normal
    if len(choices) != 1:
        return None
    x = choices[0]
    count = _single(_read(task, frame, (x - 20, 216, x + 20, 250), 2160, line=True))
    if not count or not re.fullmatch(r"[1-9][0-9]{0,3}", count.name):
        return None
    item = language.timed_droplet if timed else language.droplet
    return Item(item, int(count.name), (round(x * task.width / 1280), round(185 * task.height / 720)), COLUMNS.index(x))


def _button(rows, name):
    box = _single([row for row in rows if row.name == name])
    return box.center() if box else None


def read_detail(task, frame):
    lang = task.lang.commission
    item = bag_candidates(task, frame)
    if item is None:
        return None
    body = _read(task, frame, (902, 78, 1265, 361))
    count = _single(_read(task, frame, (921, 122, 945, 147), 2160, line=True))
    actions = _read(task, frame, (950, 558, 1210, 663))
    if not count or count.name != str(item.stock):
        return None
    names = [b.name for b in body if 0.95 <= b.confidence <= 1]
    button = _button(actions, lang.use_item)
    if not button or any(names.count(k) != 1 for k in (lang.total_stock, item.name, lang.power)):
        return None
    if item.name not in (lang.timed_droplet, lang.droplet) or len({lang.timed_droplet, lang.droplet} & set(names)) != 1:
        return None
    effect = lang.effect if item.name == lang.timed_droplet else lang.ordinary_effect
    if len([name for name in names if effect.fullmatch(name)]) != 1:
        return None
    if len(actions) != 1 + int(item.name == lang.timed_droplet):
        return None
    if item.name == lang.timed_droplet and not any(
        lang.expires.fullmatch(row.name) and 0.95 <= row.confidence <= 1 for row in actions
    ):
        return None
    if any(lang.payment.search(row.name) for row in body + actions) or not _dark_button(
        _image(frame)[614:652, 950:1220]
    ):
        return None
    return Item(item.name, item.stock, button, item.slot)


def read_quantity(task, frame, expected, power):
    lang = task.lang.commission
    rows = _read(task, frame, (125, 167, 1150, 542))
    # This is a separate dialog. Never reuse the detail page's identically labelled button.
    if not rows or any(not 0.95 <= b.confidence <= 1 or lang.payment.search(b.name) for b in rows):
        return None
    names = [b.name for b in rows]
    if any(names.count(s) != 1 for s in (lang.owned, expected.name, "MIN", "MAX", lang.use_item)):
        return None
    if expected.name not in (lang.timed_droplet, lang.droplet) or not expected.name:
        return None
    timed = expected.name == lang.timed_droplet
    effect = lang.effect if timed else lang.ordinary_effect
    # Five controls, two numeric readings and one effect. A timed drop also names the expiry and countdown.
    if len(rows) != 8 + 2 * int(timed) or sum(bool(effect.fullmatch(s)) for s in names) != 1:
        return None
    if names.count(lang.expiry_note) != int(timed) or sum(bool(lang.expires.fullmatch(s)) for s in names) != int(timed):
        return None
    if not (0 <= expected.slot < len(COLUMNS)) or type(expected.stock) is not int or expected.stock <= 0:
        return None
    # Fail on any extra numeric label, including an embedded price.
    amounts = [b for b in rows if b.name.isascii() and b.name.isdecimal()]
    if [b.name for b in amounts] != [str(expected.stock), "1"]:
        return None
    for name, x, y in (("MIN", 537, 480), ("MAX", 828, 480), (expected.name, 588, 228)):
        pos = _button(rows, name)
        if pos is None or abs(pos[0] * 1280 / task.width - x) > 35 or abs(pos[1] * 720 / task.height - y) > 10:
            return None
    for row, x, y in ((amounts[0], 172, 218), (amounts[1], 682, 480)):
        if abs(row.center()[0] * 1280 / task.width - x) > 20 or abs(row.center()[1] * 720 / task.height - y) > 10:
            return None
    quantity = _single(_read(task, frame, (642, 467, 708, 495), 2160))
    wallet = _single(_read(task, frame, (1132, 15, 1265, 65)))
    button = _button(rows, lang.use_item)
    if not quantity or quantity.name != "1" or not wallet or wallet.name != f"{power}/300" or not button:
        return None
    if not (0.72 < button[0] / task.width < 0.81 and 0.64 < button[1] / task.height < 0.69):
        return None
    face = _image(frame)[462:501, 872:1083]
    # The only bright ink allowed inside the dark bar is the centred use label.
    sides = np.concatenate((face[6:32, 16:72], face[6:32, 137:197]), axis=1)
    if (sides.max(axis=2) > 145).sum() > 6:
        return None
    return button if _dark_button(face) else None


def read_gain(task, frame):
    lang = task.lang.commission
    title = _single(_read(task, frame, (599, 179, 685, 217), 2160))
    amount = _single(_read(task, frame, (555, 387, 724, 455)))
    close = _single(_read(task, frame, (482, 533, 785, 621)))
    if (
        not title
        or not amount
        or not close
        or (title.name, amount.name, close.name) != (lang.obtained, "60", lang.close_gain)
    ):
        return None
    hsv = cv2.cvtColor(_image(frame), cv2.COLOR_BGR2HSV)
    if _droplet(hsv[312:384, 603:679]):
        return close.center()
    return None
