"""Daily commission allowance. Never infer the daily objective from the wallet alone."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.data.feature_list import FeatureList
from src.image.frame_processes import make_hsv_isolator
from src.image.hsv_config import HSVRange


@dataclass(frozen=True, slots=True)
class DailyPower:
    used: int
    score: int
    ready: int

    def units(self, cost: int) -> int:
        """Only the last indivisible claim may exceed the in-game objective."""
        if (
            type(cost) is not int
            or cost not in (30, 40)
            or type(self.used) is not int
            or not 0 <= self.used < 200
            or type(self.score) is not int
            or self.score not in range(0, 101, 20)
            or type(self.ready) is not int
            or self.ready < 0
            or self.ready % 20
            or self.score + self.ready >= 100
        ):
            return 0
        return (200 - self.used + cost - 1) // cost

    def multiplier(self, cost: int, power: int) -> int:
        if type(power) is not int or not 0 <= power <= 999:
            return 0
        units = self.units(cost)
        return min(3, units, power // cost) if units else 0

    def advanced(self, previous: DailyPower, debit: int) -> bool:
        expected = previous.used + debit
        return (
            type(debit) is int
            and debit in (30, 40, 60, 80, 90, 120)
            and self.score >= previous.score
            and self.used in (expected, min(200, expected))
        )


def _read_row(rows, label, height) -> int | None:
    """The old layout puts progress in parentheses. The new layout puts it under the row title."""
    titles = [box for box in rows if label and label in box.name]
    progress = [box for box in rows if "/200" in box.name]
    if len(titles) != 1 or len(progress) != 1:
        return None
    title, amount = titles[0], progress[0]
    if not (0.95 <= title.confidence <= 1 and 0.95 <= amount.confidence <= 1):
        return None
    pattern = r"(0|[1-9][0-9]{0,2})/200"
    if title is amount:
        match = re.fullmatch(re.escape(label) + r"\(" + pattern + r"\)", title.name)
    elif title.name == label and 0 < amount.y - title.y < height * 0.055 and abs(amount.x - title.x) < height * 0.035:
        match = re.fullmatch(pattern, amount.name)
    else:
        return None
    return int(match[1]) if match and int(match[1]) <= 200 else None


def read_daily_power(task, frame) -> DailyPower | None:
    isolate = make_hsv_isolator(HSVRange.WHITE, invert=True)
    if not task.find_one(FeatureList.active_daily_check, frame=frame, mask_function=isolate):
        return None
    if task.find_one(FeatureList.active_weekly_check, frame=frame, mask_function=isolate):
        return None

    def read(*rect):
        return task.ocr(box=task.box_of_screen(*rect), frame=frame)

    lang = task.lang.commission
    score_text = read(0.153, 0.86, 0.31, 0.95)
    labels = [box for box in score_text if box.name == lang.daily_activity and 0.95 <= box.confidence <= 1]
    if not lang.daily_activity or not lang.daily_claim or len(labels) != 1:
        return None
    numbers = sorted((box for box in score_text if re.search(r"\d", box.name)), key=lambda box: box.x)
    if not all(0.95 <= box.confidence <= 1 for box in numbers):
        return None
    score = re.fullmatch(r"(0|20|40|60|80|100)/100", "".join(box.name for box in numbers))
    if not score:
        return None
    # A clipped leading digit can leave a confident zero. The title shifts with the digit count.
    if int(score[1]) == 0 and labels[0].center()[0] >= task.width * 0.237:
        return None
    rows = read(0.47, 0.122, 0.785, 0.84)
    used = _read_row(rows, lang.daily_spend, task.height)
    if used is None:
        return None
    # An available reward may supply 40 points. Prefer free rewards if they could finish the day.
    buttons = read(0.834, 0.122, 0.935, 0.83)
    ready = 0
    # A completed counter aligned with an unreadable button is still a potential free claim.
    completed = [
        box for box in rows if re.search(r"(?:^|\()([1-9]\d*)/\1\)?$", box.name) and box.x >= task.width * 0.49
    ]
    if any(not any(abs(row.center()[1] - b.center()[1]) < task.height * 0.04 for b in buttons) for row in completed):
        return None
    for button in buttons:
        if (
            button.name != lang.daily_claim
            and 0.9 <= button.confidence <= 1
            and not any(abs(row.center()[1] - button.center()[1]) < task.height * 0.04 for row in completed)
        ):
            continue
        rewards = [
            row.name
            for row in rows
            if row.name in ("20", "40")
            and row.confidence >= 0.95
            and row.x < task.width * 0.49
            and abs(row.center()[1] - button.center()[1]) < 0.04 * task.height
        ]
        ready += 20 if rewards == ["20"] else 40
    if not ready and task.find_one(
        FeatureList.active_daily_claim_task, frame=frame, box=task.box_of_screen(0.89, 0.14, 0.92, 0.83)
    ):
        return None
    return DailyPower(used, int(score[1]), ready)
