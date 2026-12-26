import gettext
import logging
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from ok import Box
from ok.feature.Box import find_boxes_by_name
from ok.feature.FeatureSet import FeatureSet
from onnxocr.onnx_paddleocr import ONNXPaddleOcr

from src.config import config
from src.core.i18n import ensure_mo_compiled
from src.data.feature_list import FeatureList
from src.data.lang import get_lang_accessor
from src.tasks.onetime.commission_daily_task import (
    BOARD_POWER_BOX,
    CHEST_CLAIM_BOX,
    CHEST_CLAIM_BUTTON,
    CHEST_POWER_BOX,
    CHEST_REWARD_BOX,
    COMMISSION_COSTS,
    COMMISSION_LABEL_BOX,
    COMMISSION_NAME_KEYS,
    COMMISSION_PAGES,
    COMMISSION_START_BOX,
    COMMISSION_TITLE_BOX,
    EVENT_CHEST_POWER_BOX,
    EVENT_OBJECTIVE_BOX,
    EVENT_TEAM_TITLE_BOX,
    CommissionDailyTask,
    EventStage,
)

SCREENSHOTS = Path(__file__).resolve().parents[1] / "ok_templates"
FIXTURES = Path(__file__).parent / "fixtures" / "commission"
SCREEN_PAIRS = {
    "CN": (SCREENSHOTS / "screenshot_20260924_232613.png", SCREENSHOTS / "screenshot_20260925_001334.png"),
    # 日文实机样本保留原分辨率下的目标按钮和相邻按钮。
    "JP": (FIXTURES / "ja_start_buttons.png", FIXTURES / "ja_result_buttons.png"),
}


def _imread(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path))
    assert frame is not None, f"无法读取测试样本: {path}"
    return frame


class TestCommissionButtons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # ty: ignore[invalid-argument-type]  ok-script 3.0.27 FeatureSet.__init__ 漏标 str | None
        cls.templates = FeatureSet(debug=False, coco_json=None, **config["template_matching"])
        cls.auto_off = _imread(SCREENSHOTS / "screenshot_20260924_233956.png")
        cls.battle = _imread(SCREENSHOTS / "screenshot_20260924_235313.png")
        cls.listing = _imread(SCREENSHOTS / "screenshot_20260923_223434.png")

    def replay(self, start, result, size=(1920, 1080)):
        executor = Mock(feature_set=self.templates, pause_start=None)
        executor.method.width, executor.method.height = size
        executor.device_manager.supported_ratio = 16 / 9

        def frames():
            for frame in (start, self.auto_off, self.auto_off, self.battle, self.auto_off, result, self.listing):
                executor.frame = cv2.resize(frame, size)
                yield executor.frame

        executor.next_frame.side_effect = frames()
        task = CommissionDailyTask(executor, Mock())
        task.config = {"使用游戏内自动战斗": True}
        task.ui_ensure = Mock()
        task.ocr = Mock(return_value=[])
        task.sleep = Mock()
        task.click = Mock()
        task.send_key = Mock()
        with patch("src.tasks.onetime.commission_daily_task.Combat") as combat:
            task.run_once()
            combat.assert_not_called()
        task.send_key.assert_called_once_with("f1")
        return [call.args[0] for call in task.click.call_args_list]

    def test_clicks_start_and_return_in_each_locale(self):
        for locale, pair in SCREEN_PAIRS.items():
            start, result = (_imread(path) for path in pair)
            for width, height in ((1920, 1080), (2560, 1440)):
                with self.subTest(locale=locale, size=(width, height)):
                    clicks = self.replay(start, result, (width, height))
                    self.assertEqual(len(clicks), 2)
                    button_bounds = ((1382, 917, 1771, 972), (1153, 919, 1411, 969))
                    for box, bounds in zip(clicks, button_bounds, strict=True):
                        x, y = box.center()
                        left, top, right, bottom = bounds
                        self.assertTrue(left <= x * 1920 / width <= right and top <= y * 1080 / height <= bottom)

    def test_team_list_and_retry_do_not_trigger_clicks(self):
        start, result = (_imread(path) for path in SCREEN_PAIRS["JP"])
        # 抹掉目标按钮文字，保留按钮底色及相邻的「チームリスト」和「再挑戦」。
        start[930:958, 1500:1650] = start[944, 1490]
        result[930:958, 1240:1325] = result[944, 1230]
        self.assertEqual(self.replay(start, result), [])

    def test_auto_combat_state_on_dungeon_and_menu_screens(self):
        executor = Mock(feature_set=self.templates, pause_start=None)
        executor.method.width, executor.method.height = 1920, 1080
        executor.device_manager.supported_ratio = 16 / 9
        task = CommissionDailyTask(executor, Mock())
        for frame, expected in ((self.battle, True), (self.auto_off, False), (self.listing, None)):
            with self.subTest(expected=expected):
                self.assertIs(task._game_auto_combat_enabled(frame), expected)


class TestCommissionCombat(unittest.TestCase):
    def test_default_fights_only_with_auto_off_and_waits_for_chest(self):
        for initially_on in (False, True):
            with self.subTest(initially_on=initially_on):
                self.replay_combat(initially_on)

    def replay_combat(self, initially_on):
        executor = Mock(pause_start=None)
        executor.method.width, executor.method.height = 1920, 1080
        executor.device_manager.supported_ratio = 16 / 9
        task = CommissionDailyTask(executor, Mock())
        task.config = {}
        task.ui_ensure = Mock()
        task.sleep = Mock()
        task._ui_page_appear_in_frame = lambda page, frame=None: frame == "board"
        task.is_loading_screen = Mock(return_value=False)
        task.find_button = Mock(side_effect=lambda box, *, frame, thresholds: "return" if frame == "result" else None)
        states = {
            "entry": initially_on,
            "before": initially_on,
            "investigate": False,
            "wave1": False,
            "gap": False,
            "wave2": False,
            "chest": False,
            "claim": False,
            "auto": True,
            "opening": False,
        }
        frames = iter(
            (
                "entry",
                "before",
                "hidden",
                "investigate",
                "wave1",
                "gap",
                "wave2",
                "chest",
                "claim",
                "auto",
                "opening",
                "result",
                "board",
            )
        )

        def advance(timeout):
            for frame in frames:
                executor.frame = frame
                yield frame
            self.fail("The commission did not return to the board")

        task.loop = Mock(side_effect=advance)
        task._game_auto_combat_enabled = lambda frame: states.get(frame)
        labels = {
            "investigate": "前往调查 0/1",
            "gap": "击败敌人波次 1/2",
            "chest": "宝箱を開けて、クエスト報酬を受け取る",
        }
        task.ocr = Mock(side_effect=lambda box, frame: [Box(0, 0, 1, 1, name=labels.get(frame, ""))])
        events = []
        task.send_key = Mock(side_effect=lambda key, **kwargs: events.append((task.frame, key)))
        task.click = Mock(side_effect=lambda button: events.append((task.frame, button)))

        def combat_once(*, raise_if_not_found):
            self.assertIs(states.get(task.frame), False)
            if task.frame in ("wave1", "wave2"):
                events.append((task.frame, "fight"))
                return True
            return False

        with patch("src.tasks.onetime.commission_daily_task.Combat") as combat:
            combat.return_value.combat_once.side_effect = combat_once
            task.run_once()

        expected = [("before", "f1")] if initially_on else []
        expected.extend(
            [("investigate", "w"), ("wave1", "fight"), ("wave2", "fight"), ("claim", "f1"), ("result", "return")]
        )
        self.assertEqual(events, expected)


class TestEventCommission(unittest.TestCase):
    def setUp(self):
        task = CommissionDailyTask(Mock(pause_start=None), Mock())
        task.config = {"选择委托": "银光闪闪"}
        task._account_override_provider = lambda _: {"选择委托": "祖灵战歌", "使用游戏内自动战斗": True}
        task.box_of_screen = Mock(side_effect=lambda *bounds: bounds)
        task._handle_bond_level_up = Mock(return_value=False)
        task.is_loading_screen = lambda frame=None: frame == "loading"
        task._ui_page_appear_in_frame = lambda page, frame=None: frame == "main"
        task._event_menu_visible = lambda frame: frame in ("list", "banner", "missing")
        task._event_menu_target = lambda frame, names: {"list": "row", "banner": "view"}.get(frame)
        task._event_challenge = lambda frame, names: "challenge" if frame in self.boards else None
        task._read_event_stage = lambda frame: self.boards[frame]
        task.find_button = Mock(
            side_effect=lambda box, *, frame, thresholds: (
                "start" if box == COMMISSION_START_BOX and frame in ("team", "wrong") else None
            )
        )
        task.ocr = Mock(
            side_effect=lambda box, *, frame, match: (
                box == EVENT_TEAM_TITLE_BOX and frame == "team" and match == "告灵之章"
            )
        )
        task._game_auto_combat_enabled = lambda frame: True if frame == "battle" else None
        task.click = task.send_key = Mock(side_effect=lambda action: self.actions.append((self.now, action)))
        self.finish = Mock()
        task._finish_commission = self.finish
        task.ui_ensure = task.detect_with_scroll = Mock(side_effect=AssertionError("活动不走普通委托选关"))
        task.active_time = lambda: self.now
        self.now = 0
        self.actions = []
        self.task = task
        self.boards = {
            "board": EventStage("告灵之章", 61, 30),
            "other": EventStage("归胜之章", 31, 30),
            "changed": EventStage("告灵之章", 31, 20),
            "paid": EventStage("告灵之章", 31, 30),
            "low": EventStage("告灵之章", 1, 30),
            "unreadable": None,
        }

    def frames(self, *sequence):
        def advance():
            for self.now, frame in sequence:
                yield frame
            self.fail("已到达目标后仍在请求下一帧")

        self.task.next_frame = Mock(side_effect=advance())

    def test_lost_inputs_and_delayed_transitions_use_only_current_source(self):
        self.frames(
            (1, "main"),
            (1.2, "main"),
            (2, "main"),
            (3, "main"),
            (4, None),
            (5, "missing"),
            (6, "list"),
            (7, "list"),
            (8, "list"),
            (9, "unknown"),
            (10, "banner"),
            (10.2, "banner"),
            (11, "banner"),
            (12, "loading"),
            (13, "unreadable"),
            (14, "board"),
            (15, "board"),
            (16, "other"),
            (17, "wrong"),
            (18, "team"),
            (19, "team"),
            (20, "loading"),
            (21, "battle"),
        )
        self.assertEqual(self.task.run_once(), self.boards["board"])
        self.assertEqual(
            self.actions,
            [
                (1, "f1"),
                (2, "f1"),
                (3, "f1"),
                (6, "row"),
                (7, "row"),
                (8, "row"),
                (10, "view"),
                (11, "view"),
                (14, "challenge"),
                (15, "challenge"),
                (18, "start"),
                (19, "start"),
            ],
        )
        self.finish.assert_called_once()
        self.assertEqual(self.finish.call_args.args, (True, 30))
        self.assertEqual(self.task.config["选择委托"], "银光闪闪")

    def test_repeat_requires_same_chapter_and_cost_and_lower_power_then_exits(self):
        self.frames(
            (1, "board"),
            (2, "team"),
            (3, "battle"),
            (4, "board"),
            (5, "other"),
            (6, "changed"),
            (7, "paid"),
            (8, "team"),
            (9, "battle"),
            (10, "low"),
            (11, "low"),
            (12, "low"),
            (13, "loading"),
            (14, "unknown"),
            (15, "banner"),
            (16, "banner"),
            (17, "main"),
        )
        self.task.run()
        self.assertEqual(self.finish.call_count, 2)
        self.assertEqual(
            self.actions,
            [
                (1, "challenge"),
                (2, "start"),
                (7, "challenge"),
                (8, "start"),
                (11, "esc"),
                (12, "esc"),
                (15, "esc"),
                (16, "esc"),
            ],
        )

    def test_unavailable_event_or_unverified_power_times_out_without_starting(self):
        for screen in ("missing", "unknown", "unreadable", "board"):
            with self.subTest(screen=screen):
                self.now = 0
                self.frames((1, screen), (62, screen))
                with self.assertRaises(TimeoutError):
                    self.task.run_once(self.boards["board"])
                self.assertEqual(self.actions, [])
                self.finish.assert_not_called()


class TestCommissionOcr(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_mo_compiled()
        cls.ocr = ONNXPaddleOcr(
            logger=logging.getLogger(__name__), use_angle_cls=False, use_npu=False, use_openvino=True
        )

    def make_task(self, width=1920, height=1080):
        executor = Mock(config=config, locale="zh_CN", pause_start=None, text_fix={}, ocr_po_translation=None)
        executor.method.width, executor.method.height = width, height
        executor.device_manager.supported_ratio = 16 / 9
        executor.blocked_by_pause.return_value = False
        executor.ocr_lib.return_value = self.ocr
        task = CommissionDailyTask(executor, Mock())
        task.config = {"选择委托": "银光闪闪"}
        return task

    def test_event_opens_selected_chapter_and_claims_with_event_power(self):
        for size in ((1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                self.replay_event(size)

    def replay_event(self, size):
        task = self.make_task(*size)
        task.config = {"选择委托": "祖灵战歌"}
        # 仅保留实机界面的识别区域，章节卡片和星数均不参与判断。
        menu, banner, board, team, reward, chest = (
            cv2.resize(_imread(FIXTURES / f"zh_event_{state}.png"), size)
            for state in ("menu", "banner", "board", "team", "reward", "chest")
        )
        result = cv2.resize(_imread(SCREEN_PAIRS["JP"][1]), size)
        self.assertEqual(task._read_power(chest, EVENT_CHEST_POWER_BOX), 133)
        self.assertIsNone(task._read_power(chest, CHEST_POWER_BOX))
        self.assertEqual(task._read_event_stage(board), EventStage("告灵之章", 132, 30))
        self.assertIsNone(task._event_challenge(board, ["无关活动"]))
        self.assertIsNone(task._event_menu_target(banner, ["无关活动"]))
        task.next_frame = Mock(return_value=board)
        self.assertFalse(task.should_ensure_main_on_start())
        task._ui_page_appear_in_frame = Mock(return_value=False)
        task._game_auto_combat_enabled = lambda frame: False if frame is reward else None
        task.sleep = Mock()
        task.click = Mock()
        task.send_key = Mock()
        now = 0
        task.active_time = lambda: now

        def frames():
            nonlocal now
            for frame in (menu, banner, board, team, reward, reward, chest, result, board):
                now += 1
                task.executor.frame = frame
                yield frame
            self.fail("未识别结算返回的活动关卡页")

        task.next_frame = Mock(side_effect=frames())
        with patch("src.tasks.onetime.commission_daily_task.Combat") as combat:
            combat.return_value.combat_once.return_value = False
            task.run_once()
        combat.return_value.combat_once.assert_called_once()
        self.assertTrue(task.ocr(frame=reward, box=task.box_of_screen(*EVENT_OBJECTIVE_BOX)))
        task.send_key.assert_not_called()
        expected = [(134, 672), (1568, 866), (1530, 994), (1576, 944), (1399, 749), (1281, 943)]
        clicks = [call.args[0].center() for call in task.click.call_args_list]
        for (x, y), (expected_x, expected_y) in zip(clicks, expected, strict=True):
            self.assertAlmostEqual(x * 1920 / size[0], expected_x, delta=10)
            self.assertAlmostEqual(y * 1080 / size[1], expected_y, delta=10)

    def test_chest_switches_from_three_to_one_then_returns(self):
        for size in ((1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                clicks = self.replay_chest(size)
                expected = [(1227, 409), (1252, 457), (1399, 749), (1399, 749), (1281, 943)]
                for (x, y), (ex, ey) in zip(clicks, expected, strict=True):
                    self.assertAlmostEqual(x * 1920 / size[0], ex, delta=10)
                    self.assertAlmostEqual(y * 1080 / size[1], ey, delta=10)

    def replay_chest(self, size):
        # 实机 46/300，默认选中 3 倍。保留原位置的体力、倍数、消耗和两个结算按钮。
        task = self.make_task(*size)
        default, options, selected = (
            cv2.resize(_imread(FIXTURES / f"zh_chest_{state}.png"), size)
            for state in ("default", "options", "selected")
        )
        result = cv2.resize(_imread(SCREEN_PAIRS["JP"][1]), size)
        board = cv2.resize(_imread(FIXTURES / "ja_material_labels.png"), size)
        self.assertEqual(task._read_power(default, CHEST_POWER_BOX), 46)

        def frames():
            # 第一次领取被吞，同一倍数和体力仍清晰可见时补发。
            for frame in (default, options, selected, selected, result, board):
                task.executor.frame = frame
                yield frame

        task.executor.next_frame.side_effect = frames()
        task._game_auto_combat_enabled = Mock(return_value=None)
        task._ui_page_appear_in_frame = lambda page, frame: frame is board
        task.sleep = Mock()
        task.click = Mock()
        task._finish_commission(True, COMMISSION_COSTS["daily_material"])
        return [call.args[0].center() for call in task.click.call_args_list]

    def test_changed_power_stops_resending_even_if_old_frame_reappears(self):
        task = self.make_task()
        task.loop = Mock(return_value=["chest", "chest", "chest", "board"])
        task.is_loading_screen = Mock(return_value=False)
        task._game_auto_combat_enabled = Mock(return_value=None)
        task._ui_page_appear_in_frame = Mock(side_effect=lambda _, frame: frame == "board")
        claim = Mock()
        task.find_button = Mock(
            side_effect=lambda *a, frame, thresholds: (
                claim if frame == "chest" and thresholds is CHEST_CLAIM_BUTTON else None
            )
        )
        task._read_power = Mock(side_effect=[180, 90, 180])
        task._chest_action = Mock(return_value=claim)
        task.sleep = Mock()
        task.click = Mock()
        task._finish_commission(True, 30)
        task.click.assert_called_once_with(claim)

    def test_chest_selects_two_when_ocr_reads_slash_as_one(self):
        task = self.make_task()
        frame = _imread(FIXTURES / "zh_chest_options.png")
        # Issue #111 的原图体力为 69/300，1080p 下 OCR 读成 691300。
        power_region = task.box_of_screen(*CHEST_POWER_BOX).crop_frame(frame)
        power_region[:] = _imread(FIXTURES / "zh_power_69.png")
        self.assertEqual(task._read_power(frame, CHEST_POWER_BOX), 69)
        action = task._chest_action(frame, Mock(), COMMISSION_COSTS["daily_material"])
        self.assertIsNotNone(action)
        self.assertAlmostEqual(action.center()[1], 502, delta=10)

    def test_board_power_limits_correction_to_known_suffix_and_range(self):
        task = self.make_task()
        for text, expected in (
            (" 311 ／ 300 ", 311),
            ("01300", 0),
            ("11300", 1),
            ("101 1 300", 101),
            ("3001300", 300),
            ("3011300", None),
            ("1300", None),
            ("69300", None),
            ("691200", None),
            ("691300+", None),
        ):
            with self.subTest(text=text):
                task.ocr = Mock(return_value=[Box(0, 0, 1, 1, name=text)])
                self.assertEqual(task._read_power(None, BOARD_POWER_BOX), expected)

    def test_chest_selects_highest_affordable_option_for_each_cost(self):
        task = self.make_task()
        frame = _imread(FIXTURES / "zh_chest_options.png")
        claim = task.find_button(task.box_of_screen(*CHEST_CLAIM_BOX), frame=frame, thresholds=CHEST_CLAIM_BUTTON)
        self.assertIsNotNone(claim)
        task.ocr = Mock(return_value=task.ocr(box=task.box_of_screen(*CHEST_REWARD_BOX), frame=frame))
        for group, cost in COMMISSION_COSTS.items():
            for power, y in (
                (cost - 1, None),
                (cost, 457),
                (2 * cost - 1, 457),
                (2 * cost, 502),
                (3 * cost - 1, 502),
                (3 * cost, 546),
                (300, 546),
            ):
                with self.subTest(group=group, power=power):
                    task._read_power = Mock(return_value=power)
                    action = task._chest_action(frame, claim, cost)
                    if y is None:
                        self.assertIsNone(action)
                    else:
                        self.assertAlmostEqual(action.center()[1], y, delta=10)

    def test_claim_requires_readable_power_and_matching_displayed_cost(self):
        task = self.make_task()
        frame = _imread(FIXTURES / "zh_chest_selected.png")
        claim = task.find_button(task.box_of_screen(*CHEST_CLAIM_BOX), frame=frame, thresholds=CHEST_CLAIM_BUTTON)
        self.assertIsNotNone(claim)
        # 46 点体力两种关卡都应选 1 倍，但画面显示消耗 30，不能按武备的 40 结算。
        self.assertIsNone(task._chest_action(frame, claim, 40))
        frame[30:82, 1700:1890] = 0
        self.assertIsNone(task._chest_action(frame, claim, 30))

    def test_japanese_menu_and_ocr_agree_on_every_stage(self):
        task = self.make_task()
        translations = gettext.translation("ok", localedir=SCREENSHOTS.parent / "i18n", languages=["ja_JP"])
        stages = task.sub_task_config_type["选择委托"]["options"]
        self.assertEqual(len(stages), 21)
        labels = [Box(0, 0, 1, 1, name=translations.gettext(stage)) for stage in stages]
        jp = get_lang_accessor("ja_JP").commission
        for stage, label in zip(stages, labels, strict=True):
            with self.subTest(stage=stage):
                self.assertNotEqual(label.name, stage)
                key = COMMISSION_NAME_KEYS[task.commission_types[stage]][stage]
                names = task.lang.commission.matchers_for_all_locales(key)
                self.assertIn(stage, names)
                self.assertEqual(find_boxes_by_name(labels, [getattr(jp, key)]), [label])
                self.assertEqual(find_boxes_by_name([*labels, Box(0, 0, 1, 1, name="")], names), [label])

    def test_japanese_equipment_stages_accept_whole_names_from_both_versions(self):
        jp = get_lang_accessor("ja_JP").commission
        menu = gettext.translation("ok", localedir=SCREENSHOTS.parent / "i18n", languages=["ja_JP"])
        for stage, current, previous in (
            ("苍雷之卫", "蒼雷の防護", "蒼雷の護り"),
            ("烈炎之佑", "烈炎の加護", "烈炎の護り"),
            ("湍流之守", "急流の守護", "急流の護り"),
            ("丘薮之陲", "丘陵の境界", "丘陵の辺境"),
            ("长风之护", "大気の抱擁", "大気の護り"),
            ("严寒之屏", "厳寒の防壁", "厳寒の壁"),
            ("日月之捍", "陽月の防衛", "日月の守り"),
            ("急炽之御", "急熾の障壁", "急熾の守り"),
        ):
            with self.subTest(stage=stage):
                self.assertEqual(menu.gettext(stage), current)
                matcher = getattr(jp, COMMISSION_NAME_KEYS["daily_equipment"][stage])
                labels = [Box(0, 0, 1, 1, name=s) for s in (current, previous, f"{current} IV", f"依頼・{previous}")]
                self.assertEqual(find_boxes_by_name(labels, [matcher]), labels[:2])

    def test_traditional_chinese_matches_only_the_requested_stage(self):
        # 台服 3384957 的关卡名。「無懼的戰砧」等名称与简体逐字转换的结果不同。
        expected = {
            "银光闪闪": "銀光閃閃",
            "结晶萃取": "結晶萃取",
            "千锤百炼": "千錘百鍊",
            "无惧之战砧": "無懼的戰砧",
            "凋零的挽歌": "凋零的輓歌",
            "温和的雷鸣": "溫和的雷鳴",
            "深巢梦魇": "深巢夢魘",
            "林间幻梦": "林間幻夢",
            "吞噬之渊": "吞噬之淵",
            "焚灼之域": "焚灼之域",
            "苍雷之卫": "蒼雷之衛",
            "烈炎之佑": "烈炎之佑",
            "常青之庇": "常青之庇",
            "湍流之守": "湍流之守",
            "丘薮之陲": "丘藪之陲",
            "长风之护": "長風之護",
            "厚岩之盾": "厚岩之盾",
            "严寒之屏": "嚴寒之屏",
            "日月之捍": "日月之捍",
            "急炽之御": "急熾之御",
            "祖灵战歌": "祖靈戰歌",
        }
        task = self.make_task()
        self.assertEqual(set(expected), set(task.commission_types))
        tw = get_lang_accessor("zh_TW").commission
        menu = gettext.translation("ok", localedir=SCREENSHOTS.parent / "i18n", languages=["zh_TW"])
        self.assertEqual(menu.gettext("选择委托"), "選擇委託")
        self.assertEqual(menu.gettext("每日委托-武备获取"), "每日委託-武備獲得")
        labels = {stage: Box(0, 0, 1, 1, name=name) for stage, name in expected.items()}
        candidates = [*labels.values(), Box(0, 0, 1, 1, name="")]
        for stage, label in labels.items():
            with self.subTest(stage=stage):
                key = COMMISSION_NAME_KEYS[task.commission_types[stage]][stage]
                self.assertEqual(menu.gettext(stage), label.name)
                # 即使简繁同名也要检查繁体词条，避免其他语言的匹配规则掩盖漏填。
                self.assertEqual(find_boxes_by_name(candidates, [getattr(tw, key)]), [label])
                names = task.lang.commission.matchers_for_all_locales(key)
                self.assertEqual(find_boxes_by_name(candidates, names), [label])

    def test_traditional_chinese_variants_match_whole_stage_names(self):
        tw = get_lang_accessor("zh_TW").commission
        # 卡片 OCR 会读出「錬」，台服的委托掉落说明另有「急熾之禦」写法。
        for matcher, text in (
            (tw.hundredfold_tempering, "千錘百錬"),
            (tw.hundredfold_tempering, "千錘百煉"),
            (tw.searing_guard, "急熾之禦"),
        ):
            with self.subTest(text=text):
                label = Box(0, 0, 1, 1, name=text)
                description = Box(0, 0, 1, 1, name=f"委託-{text}Ⅴ")
                self.assertEqual(find_boxes_by_name([label, description], matcher), [label])

    def test_material_list_and_selected_title_on_screenshots(self):
        samples = (
            (SCREENSHOTS / "screenshot_20260923_223434.png", "银光闪闪"),
            (FIXTURES / "ja_material_labels.png", "银光闪闪"),
            (FIXTURES / "zh_tw_material_labels.png", "千锤百炼"),
        )
        for path, selected in samples:
            frame = _imread(path)
            height, width = frame.shape[:2]
            task = self.make_task(width, height)
            task.executor.frame = frame
            task.find_one = Mock(return_value=None)
            with self.subTest(path=path.name, region="page"):
                for group, page in COMMISSION_PAGES.items():
                    self.assertEqual(task.ui_page_appear(page), group == "daily_material")
                button = task._single_challenge_button(frame)
                self.assertIsNotNone(button)
                x, y = button.center()
                self.assertGreater(x / width, 0.84)
                self.assertAlmostEqual(y / height, 0.82 if path.name.startswith("ja_") else 0.73, delta=0.02)
            centers = []
            for stage, key in COMMISSION_NAME_KEYS["daily_material"].items():
                with self.subTest(path=path.name, stage=stage):
                    names = task.lang.commission.matchers_for_all_locales(key)
                    cards = task.ocr(match=names, box=task.box_of_screen(*COMMISSION_LABEL_BOX), frame=frame)
                    self.assertEqual(len(cards), 1)
                    centers.append(cards[0].center()[0])
                    title = task.ocr(match=names, box=task.box_of_screen(*COMMISSION_TITLE_BOX), frame=frame)
                    self.assertEqual(bool(title), stage == selected)
            self.assertEqual(centers, sorted(set(centers)))

    def test_issue_194_selects_visible_card_or_starts_selected_stage_without_scrolling(self):
        # 保留原图中的卡片、标题和单人挑战按钮。第三张卡片读作「千錘百錬」，标题读作「千錘百鍊」。
        frame = _imread(FIXTURES / "zh_tw_material_labels.png")
        for stage, center in (("银光闪闪", (331, 645)), ("结晶萃取", (612, 707)), ("千锤百炼", (1744, 789))):
            with self.subTest(stage=stage):
                task = self.make_task()
                task.config = {"选择委托": stage, "使用游戏内自动战斗": True}
                task.executor.frame = frame
                task.executor.next_frame.return_value = frame
                task.ui_ensure = Mock()
                task._ui_page_appear_in_frame = Mock(return_value=True)
                task._game_auto_combat_enabled = Mock(side_effect=[None, True])
                task._finish_commission = Mock()
                task.sleep = Mock()
                task.scroll = Mock(side_effect=AssertionError("三张卡片均可见，不应滚动"))
                task.click = Mock()
                task.run_once()
                task.click.assert_called_once()
                target = task.click.call_args.args[0]
                x, y = getattr(target, "box", target).center()
                self.assertAlmostEqual(x, center[0], delta=10)
                self.assertAlmostEqual(y, center[1], delta=10)

    def test_each_run_uses_the_current_account_stage_in_both_regions(self):
        task = self.make_task()
        task.ui_ensure = Mock()
        task._ui_page_appear_in_frame = Mock(return_value=True)
        task.sleep = Mock()
        task.click = Mock()
        task.find_button = Mock(return_value=None)
        task._single_challenge_button = Mock(return_value=Box(100, 100, 15, 10))
        task.find_one = lambda feature, frame: frame == "combat" and feature == FeatureList.auto_combat_setting
        task.is_loading_screen = Mock(return_value=False)
        task.loop = lambda timeout: iter(("list", "detail", "combat") if timeout == 120 else ("done",))
        task.detect_with_scroll = lambda detector, **_: task._resolve_detector(detector).detect("cards")
        task.ocr = lambda match, frame, **_: find_boxes_by_name(labels_by_frame[frame], match)
        for group, stage, label in (
            ("daily_boss", "凋零的挽歌", "凋落の挽歌"),
            ("daily_equipment", "长风之护", "大気の護り"),
        ):
            with self.subTest(stage=stage):
                target = Box(10, 20, 50, 10, name=label)
                other = Box(80, 20, 50, 10, name="銀の輝き")
                labels_by_frame = {"list": [other], "cards": [other, target], "detail": [target]}
                task._account_override_provider = Mock(return_value={"选择委托": stage, "使用游戏内自动战斗": True})
                task.click.reset_mock()
                task.run_once()
                task.ui_ensure.assert_called_with(COMMISSION_PAGES[group])
                self.assertEqual(task.click.call_count, 2)
                self.assertIs(task.click.call_args_list[0].args[0].box, target)
                self.assertEqual(task.config["选择委托"], "银光闪闪")

    def test_silver_price_and_wallet_share_one_board(self):
        task = self.make_task()
        # ty: ignore[invalid-argument-type]  ok-script 3.0.27 FeatureSet.__init__ 漏标 str | None
        task.executor.feature_set = FeatureSet(debug=False, coco_json=None, **config["template_matching"])
        frame = _imread(SCREENSHOTS / "screenshot_20260923_223434.png")
        self.assertEqual(task._read_daily_wallet(frame), 179)
        for x1, y1, x2, y2 in [(1512, 274, 1712, 350), (1385, 591, 1588, 631), (1650, 25, 1768, 73)]:
            covered = frame.copy()
            covered[y1:y2, x1:x2] = 0
            self.assertIsNone(task._read_daily_wallet(covered))

    def test_issue_111_remains_affordable_without_an_inventory_visit(self):
        task = self.make_task()
        frame = _imread(FIXTURES / "zh_chest_options.png")
        task.box_of_screen(*CHEST_POWER_BOX).crop_frame(frame)[:] = _imread(FIXTURES / "zh_power_69.png")
        self.assertEqual(task._daily_counter(frame, CHEST_POWER_BOX), 69)

    def test_daily_wallet_never_borrows_on_repaired_or_ambiguous_text(self):
        task = self.make_task()
        lang = task.lang.commission

        def line(name):
            return Box(0, 0, 96, 22, name=name, confidence=0.999)

        with (
            patch.object(task, "_ui_page_appear_in_frame", return_value=True),
            patch.object(task, "_single_challenge_button", return_value=True),
        ):
            for text, narrow, expected in (
                ("691300", "69/300", 69),
                ("691300", "691300", 69),
                ("691300", "6/300", None),
                ("691300", "69/200", None),
                ("01300", "0/300", None),
                ("291300", "29/300", None),
                ("3011300", "301/300", None),
                ("69/300", "", 69),
                ("291200", "29/300", None),
                ("13/300", "", 13),
                ("311／300", "311/300", 311),
                ("311/300", "310/300", None),
            ):
                with (
                    self.subTest(text=text, narrow=narrow),
                    patch.object(
                        task,
                        "ocr",
                        side_effect=[
                            [line(lang.silver_glimmer)],
                            [line(lang.daily_cost)],
                            [line(text)],
                            [line(narrow)],
                            [line(narrow)],
                        ],
                    ),
                ):
                    self.assertEqual(task._read_daily_wallet(None), expected)

    def test_daily_objective_on_both_active_layouts(self):
        from src.tasks.commission_power import read_daily_power

        task = self.make_task()
        # ty: ignore[invalid-argument-type]  ok-script 3.0.27 FeatureSet.__init__ 漏标 str | None
        task.executor.feature_set = FeatureSet(debug=False, coco_json=None, **config["template_matching"])
        for name in ("screenshot_20261129_171645.png", "screenshot_20260925_133317.png"):
            frame = _imread(SCREENSHOTS / name)
            reading = read_daily_power(task, frame)
            if reading is None:
                self.fail("missing daily commission counter")
            self.assertEqual((reading.score, reading.used), (0, 0))
            self.assertEqual(reading.units(30), 7)
            frame[920:1030, 300:530] = 0
            self.assertIsNone(read_daily_power(task, frame))


class TestCommissionGoal(unittest.TestCase):
    def setUp(self):
        from src.tasks.commission_power import DailyPower

        self.progress = DailyPower
        fake = patch("src.tasks.commission_supply.SupplySession")
        self.addCleanup(fake.stop)
        self.supply = fake.start().return_value
        self.supply.pending.exists.return_value = False
        self.task = CommissionDailyTask(Mock(pause_start=None, locale="zh_CN"), Mock())
        self.task.executor.device_manager.hwnd_window.exe_full_path = "C:/Game/AzurPromilia.exe"
        self.task.config = {"选择委托": "银光闪闪", "每日体力不足时使用库存体力药": True}
        self.task.ui_ensure = Mock(return_value=True)
        self.wallet = Mock()
        self.task._get_power = self.wallet
        self.battle = Mock()
        self.task.run_once = self.battle
        self.progress_read = Mock()
        self.task._daily_progress = self.progress_read

    def test_existing_settings_and_account_override(self):
        self.task.config = {}
        self.wallet.side_effect = [90, 0]
        self.task.run()
        self.battle.assert_called_once_with()
        self.progress_read.assert_not_called()
        self.task._account_override_provider = lambda _: {"每日体力不足时使用库存体力药": True}
        self.progress_read.return_value = self.progress(200, 60, 0)
        self.task.run()
        self.progress_read.assert_called_once()
        self.battle.assert_called_once()

    def test_other_locales_and_clients_retain_the_native_path(self):
        from PySide6.QtCore import QLocale

        from src.interaction.cloud_game import CloudCapture

        win = self.task.executor.device_manager.hwnd_window
        for locale, cached, client, child in (
            ("zh_TW", "zh_TW", "AzurPromilia.exe", False),
            ("en_US", "en_US", "AzurPromilia.exe", False),
            ("ko_KR", "ko_KR", "AzurPromilia.exe", False),
            ("ja_JP", "zh_CN", "AzurPromiliaJP.exe", False),
            ("zh_CN", "zh_TW", "AzurPromilia.exe", False),
            (None, "zh_CN", "AzurPromilia.exe", False),
            ("zh_CN", "zh_CN", "AzurPromiliaJP.exe", False),
            ("zh_CN", "zh_CN", "unknown-AzurPromilia.exe", False),
            ("zh_CN", "zh_CN", "", False),
            ("zh_CN", "zh_CN", "AzurPromilia.exe", True),
            ("zh_CN", "zh_CN", "AzurPromilia.exe", "cloud"),
        ):
            with self.subTest(locale=locale, cached=cached, client=client, child=child):
                self.task.executor.locale = QLocale(locale) if locale else None
                self.task.lang = get_lang_accessor(cached)
                win.exe_full_path = "C:/Game/" + client if client else None
                win.is_child_session = child is True
                self.task.executor.device_manager.capture_method = (
                    Mock(spec=CloudCapture) if child == "cloud" else Mock()
                )
                self.wallet.side_effect = [69, 0]
                self.battle.reset_mock()
                self.task.run()
                self.battle.assert_called_once_with()
                self.progress_read.assert_not_called()
                self.supply.bind_world.assert_not_called()

    def test_last_round_only_and_stale_counter(self):
        before = self.progress(180, 60, 0)
        for end, wallet, accepted in (
            (self.progress(200, 60, 40), 270, True),
            (before, 270, False),
            (None, 270, False),
            (self.progress(200, 60, 40), 300, False),
        ):
            with self.subTest(end=end, wallet=wallet):
                self.progress_read.side_effect = [before, end]
                self.supply.pair.side_effect = [300, wallet]
                self.battle.reset_mock()
                self.battle.return_value = 30
                if accepted:
                    self.assertTrue(self.task.run())
                else:
                    with self.assertRaises(RuntimeError):
                        self.task.run()
                self.battle.assert_called_once_with(limit=1, supply=self.supply)

    def test_partial_power_and_pending_review(self):
        self.progress_read.side_effect = [self.progress(0, 20, 0), self.progress(60, 20, 0)]
        self.supply.pair.side_effect = [64, 4, 4]
        self.supply.replenish.return_value = False
        self.battle.return_value = 60
        self.task.run()
        self.battle.assert_called_once_with(limit=2, supply=self.supply)
        self.supply.pending.exists.return_value = True
        self.supply.pair.side_effect = [30, 0, 0]
        self.progress_read.side_effect = [self.progress(60, 20, 0), self.progress(90, 20, 0)]
        self.battle.return_value = 30
        self.assertFalse(self.task.run())
        self.assertEqual(self.battle.call_count, 2)

    def test_no_more_claims_when_free_rewards_may_complete_the_day(self):
        for reading in (self.progress(170, 60, 40), self.progress(150, 100, 0), self.progress(200, 20, 0)):
            self.progress_read.return_value = reading
            self.task.run()
        self.wallet.assert_not_called()
        self.battle.assert_not_called()

    def test_no_supply_when_unverified_or_ready(self):
        for reading in (None, self.progress(80, 60, 40), self.progress(190, 80, 20)):
            self.progress_read.return_value = reading
            self.assertFalse(self.task.run())
        self.supply.replenish.assert_not_called()
        self.battle.assert_not_called()

    def test_reject_split_or_conflicting_rows(self):
        from src.tasks.commission_power import _read_row

        title = Box(920, 250, 210, 26, name="goal")
        counter = Box(920, 282, 50, 26, name="120/200")
        self.assertEqual(_read_row([title, counter], "goal", 1080), 120)
        for boxes in (
            [title, counter, counter],
            [title, Box(920, 380, 50, 26, name="120/200")],
            [title, Box(920, 282, 50, 26, confidence=0.8, name="120/200")],
            [title, Box(920, 282, 50, 26, name="120/300")],
            [title, Box(920, 282, 50, 26, name="201/200")],
        ):
            self.assertIsNone(_read_row(boxes, "goal", 1080))

    def test_borrow_only_when_one_claim_is_unaffordable(self):
        progress = self.progress(180, 20, 0)
        self.progress_read.side_effect = [progress, self.progress(200, 20, 40)]
        self.supply.pair.side_effect = [21, 81, 51]
        self.battle.return_value = 30
        self.assertTrue(self.task.run())
        self.supply.replenish.assert_called_once_with(progress, 21, 30)
        self.battle.assert_called_once_with(limit=1, supply=self.supply)
        self.supply.reconcile.assert_called_once_with(progress, 81)

    def test_use_each_dose_only_when_next_single_is_short(self):
        p = self.progress
        self.progress_read.side_effect = [p(120, 20, 0), p(180, 20, 0), p(200, 20, 40)]
        self.supply.pair.side_effect = [29, 89, 29, 29, 89, 59]
        self.battle.side_effect = [60, 30]
        self.assertTrue(self.task.run())
        self.assertEqual([c.kwargs["limit"] for c in self.battle.call_args_list], [2, 1])
        self.assertEqual([c.args[1] for c in self.supply.replenish.call_args_list], [29, 29])

    def test_natural_tick_avoids_second_dose(self):
        p = self.progress
        self.progress_read.side_effect = [p(120, 20, 0), p(180, 20, 0), p(200, 20, 40)]
        self.supply.pair.side_effect = [29, 89, 29, 30, 0]
        self.battle.side_effect = [60, 30]
        self.assertTrue(self.task.run())
        self.supply.replenish.assert_called_once()
        self.assertEqual([c.kwargs["limit"] for c in self.battle.call_args_list], [2, 1])

    def test_overflow_or_old_review_cannot_block_existing_energy(self):
        p = self.progress
        self.progress_read.side_effect = [p(180, 20, 0), p(200, 20, 40)]
        self.supply.pending.exists.return_value = True
        self.supply.reconcile.side_effect = OSError
        self.supply.pair.side_effect = [330, 300]
        self.battle.return_value = 30
        self.assertTrue(self.task.run())
        self.supply.replenish.assert_not_called()
        self.battle.assert_called_once_with(limit=1, supply=self.supply)

    def test_unclear_debit_stops_without_new_battle(self):
        self.progress_read.return_value = self.progress(180, 20, 0)
        self.supply.pair.side_effect = [21, None]
        self.supply.credited.return_value = False
        self.assertFalse(self.task.run())
        self.supply.pending.unlink.assert_not_called()
        self.battle.assert_not_called()


class TestInventorySupply(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from src.tasks import commission_supply as supply

        self.supply = supply
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.actor = "a" * 64
        self.window = self.replace("_window", return_value="game")
        self.identity = self.replace("_role", return_value=self.actor)
        directory = patch.object(supply, "USER_DATA", Path(temp.name))
        self.addCleanup(directory.stop)
        directory.start()
        self.task = Mock()
        self.task.commission_name = "银光闪闪"
        self.task.runtime_locale = "zh_CN"
        self.task.executor.device_manager.hwnd_window.exe_full_path = "C:/Game/AzurPromilia.exe"
        self.task.lang = get_lang_accessor("zh_CN")
        self.task._sub_task_cfg.return_value = True
        self.task.tr.side_effect = str
        self.task.is_loading_screen.return_value = False

        def frames(*args, **kwargs):
            import time

            for lag in (0.3, 0.1):
                self.task.executor._frame = object()
                self.task.executor._last_frame_time = time.time() - lag
                yield self.task.executor._frame

        self.task.loop.side_effect = frames
        self.session = supply.SupplySession(self.task)
        self.session.role = self.actor
        self.session._entry = Mock(return_value=(15, 14))
        self.goal = self.supply_goal()
        self.choice = self.replace("bag_candidates", return_value=supply_item(2, (20, 30)))
        self.detail = self.replace("read_detail", side_effect=[supply_item(q, (90, 60)) for q in (2, 2, 1, 1)])
        self.quantity = self.replace("read_quantity", return_value=(70, 35))
        self.gain = self.replace("read_gain", return_value=(80, 80))
        self.replace("on_items_page", return_value=True)

    def replace(self, name, **kw):
        fixture = patch.object(self.supply, name, **kw)
        self.addCleanup(fixture.stop)
        return fixture.start()

    @staticmethod
    def supply_goal():
        from src.tasks.commission_power import DailyPower

        return DailyPower(180, 20, 0)

    def test_one_item_only_and_block_restart_until_balance_verified(self):
        self.assertTrue(self.session.replenish(self.goal, 29, 30))
        self.assertEqual(
            [c.args for c in self.task.click.call_args_list], [(15, 14), (20, 30), (90, 60), (70, 35), (80, 80)]
        )
        self.assertTrue(self.session.credited(29, 89))
        self.assertTrue(self.session.credited(29, 90))
        self.assertFalse(self.session.credited(29, 91))
        self.assertFalse(self.session.credited(29, None))
        self.task.click.reset_mock()
        session = self.supply.SupplySession(self.task)
        session.role = self.actor
        self.assertFalse(session.replenish(self.goal, 0, 30))
        self.task.click.assert_not_called()

    def test_restart_reconciles_only_received_stock_and_matching_balance(self):
        from src.tasks.commission_power import DailyPower

        self.assertTrue(self.session.replenish(self.goal, 21, 30))
        session = self.supply.SupplySession(self.task)
        session.role = self.actor
        self.task.click.reset_mock()
        self.assertFalse(session.reconcile(self.goal, 21))
        self.assertFalse(session.reconcile(self.goal, 80))
        self.assertFalse(session.reconcile(self.goal, 83))
        self.assertFalse(session.reconcile(DailyPower(150, 20, 0), 81))
        with patch.object(self.supply.time, "time_ns", return_value=0):
            self.assertFalse(session.reconcile(self.goal, 81))
        self.assertTrue(session.pending.exists())
        self.assertTrue(session.reconcile(self.goal, 81))
        self.assertFalse(session.pending.exists())
        self.assertFalse(session.reconcile(self.goal, 81))
        self.task.click.assert_not_called()

    def test_world_pair_must_precede_active_and_bag(self):
        self.session.role = None
        self.task._ui_page_appear_in_frame.return_value = True
        self.session.bind_world()
        self.assertEqual(self.session.role, self.actor)
        self.identity.return_value = "b" * 64
        with self.assertRaises(self.supply.ReviewRequired):
            self.session.replenish(self.goal, 0, 30)
        self.task.click.assert_not_called()

    def test_revoked_setting_blocks_last_click(self):
        self.task._sub_task_cfg.side_effect = [True, True, False]
        with self.assertRaises(self.supply.ReviewRequired):
            self.session.replenish(self.goal, 21, 30)
        self.assertEqual(self.task.click.call_count, 3)
        self.assertFalse(self.session.pending.exists())

    def test_locale_change_after_first_quote_refuses_use(self):
        def change(*args):
            self.task.runtime_locale = "ja_JP"
            return (70, 35)

        self.quantity.side_effect = change
        with self.assertRaises(self.supply.ReviewRequired):
            self.session.replenish(self.goal, 21, 30)
        self.assertFalse(self.session.pending.exists())
        self.assertEqual(self.task.click.call_count, 3)

    def test_mismatched_stage_blocks_bag(self):
        self.task.commission_name = "结晶萃取"
        with self.assertRaises(self.supply.ReviewRequired):
            self.session.replenish(self.goal, 21, 30)
        self.task.click.assert_not_called()

    def test_missing_receipt_keeps_pending(self):
        self.gain.return_value = None
        with self.assertRaises(self.supply.ReviewRequired):
            self.session.replenish(self.goal, 0, 30)
        self.assertTrue(self.session.pending.exists())
        self.assertFalse(self.session.replenish(self.goal, 0, 30))
        self.assertFalse(self.session.reconcile(self.goal, 60))
        self.assertTrue(self.session.pending.exists())
        self.assertEqual(self.task.click.call_count, 4)

    def test_quantity_changed_before_submit(self):
        self.quantity.side_effect = [(70, 35), (70, 35), None, None]
        with self.assertRaises(self.supply.ReviewRequired):
            self.session.replenish(self.goal, 0, 30)
        self.assertFalse(self.session.pending.exists())
        self.assertEqual(self.task.click.call_count, 3)

    def test_no_new_item_when_affordable_or_inactive(self):
        from src.tasks.commission_power import DailyPower

        for progress, power in (
            (self.goal, 30),
            (self.goal, 89),
            (self.goal, -1),
            (self.goal, None),
            (DailyPower(200, 40, 0), 0),
            (DailyPower(150, 100, 0), 0),
            (DailyPower(150, 60, 40), 0),
        ):
            self.assertFalse(self.session.replenish(progress, power, 30))
        self.task.click.assert_not_called()

    def test_stale_identity_or_window(self):
        self.identity.side_effect = [self.actor, "b" * 64]
        with self.assertRaises(self.supply.ReviewRequired):
            self.session.replenish(self.goal, 0, 30)
        self.window.return_value = None
        with self.assertRaises(self.supply.ReviewRequired):
            self.session.replenish(self.goal, 0, 30)
        self.task.click.assert_not_called()

    def test_stale_capture_and_cancel_do_not_authorize_use(self):
        self.task.loop.side_effect = lambda *a, **kw: iter([object()])
        with self.assertRaises(self.supply.ReviewRequired):
            self.session.replenish(self.goal, 0, 30)
        self.task.executor.check_enabled.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            self.session.replenish(self.goal, 0, 30)
        self.task.click.assert_not_called()
        self.assertFalse(self.session.pending.exists())

    def test_ambiguous_stock_retains_review(self):
        self.detail.side_effect = [supply_item(2, (90, 60))] * 4
        self.assertFalse(self.session.replenish(self.goal, 0, 30))
        self.assertTrue(self.session.pending.exists())
        self.task.send_key.assert_called_once_with("esc")

    def test_last_bottle_commits_once(self):
        self.choice.return_value = supply_item(1, (20, 30))
        self.detail.side_effect = [supply_item(1, (90, 60))] * 2
        before = [np.full((12, 12, 3), i * 40, np.uint8) for i in range(5)]
        after = before[:3] + before[4:]
        self.replace("visible_items", side_effect=[before, before, after, after])
        self.assertTrue(self.session.replenish(self.goal, 0, 30))
        self.assertTrue(self.session.credited(0, 60))
        self.assertEqual(self.task.click.call_count, 5)
        self.assertTrue(self.session.pending.exists())

    def test_one_left_requires_exactly_one_disappearance(self):
        from src.image.commission_items import removed_last

        def icon(i):
            return np.full((12, 12, 3), (i % 4 * 55, i // 4 % 4 * 65, i // 16 * 70), dtype=np.uint8)

        for count in (9, 40):
            before = [icon(i) for i in range(count)]
            after = before[:2] + before[3:]
            self.assertTrue(removed_last(before, after, 2))
            self.assertEqual(removed_last(before, [*after, icon(41)], 2), count == 40)
            self.assertFalse(removed_last(before, [*after[:2], icon(19), *after[3:]], 2))
            self.assertFalse(removed_last(before, before[:-1], 2))
            self.assertFalse(removed_last(before, before[1:], 2))
            self.assertFalse(removed_last(before, None, 2))
            self.assertFalse(removed_last(before, after[1:], 2))


class TestSupplyChoice(unittest.TestCase):
    def test_role_needs_two_consistent_rectangles(self):
        import hashlib

        from src.tasks.commission_supply import _role

        task = Mock()
        read = task.executor.ocr_lib.return_value.ocr

        def word(text, confidence=1.0):
            return [[(None, (text, confidence))]]

        key = "111223344"
        for size in ((720, 1280), (1080, 1920), (2160, 3840)):
            frame = np.zeros((*size, 3), np.uint8)
            read.side_effect = [word(key), word("UID:" + key)]
            self.assertEqual(_role(task, frame), hashlib.sha256(key.encode()).hexdigest())
            for left, right in (
                (key[1:], "UID:" + key),
                (key, "UID:" + key[1:]),
                (key, key),
                (key, "UID:0" + key),
                (key, "UID:" + key + "1"),
                ("x" + key, "UID:" + key),
            ):
                read.side_effect = [word(left), word(right)]
                self.assertIsNone(_role(task, frame))
            read.side_effect = [word(key), word("UID:" + key, 0.94)]
            self.assertIsNone(_role(task, frame))

    def test_only_unambiguous_single_use(self):
        from src.image.commission_items import Item, read_quantity

        task = CommissionDailyTask(Mock(pause_start=None, locale="zh_CN"), Mock())
        task.executor.method.width = 1280
        task.executor.method.height = 720
        lang = task.lang.commission
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[475:484, 962:992] = 235

        def box(name, x=620, y=320):
            return Box(x - 10, y - 6, 20, 12, name=name, confidence=0.99)

        item = Item(lang.timed_droplet, 2, (1086, 632), 3)
        rows = [
            box(lang.owned),
            box("2", 172, 218),
            box(item.name, 588, 228),
            box("使用后可恢复60点原初之流。需留意，此物将在一定时间后消散。"),
            box(lang.expiry_note),
            box("MIN", 537, 480),
            box("1", 682, 480),
            box("MAX", 828, 480),
            box(lang.use_item, 978, 480),
            box("12天3小时"),
        ]

        def decide(sample, amount="1", wallet="21/300"):
            with patch("src.image.commission_items._read", side_effect=[sample, [box(amount)], [box(wallet)]]):
                return read_quantity(task, frame, item, 21)

        self.assertEqual(decide(rows), (978, 480))
        self.assertIsNone(decide(rows, "2"))
        self.assertIsNone(decide(rows, wallet="121/300"))
        for bad in ["120秘虹晶", "恢复原初之流", "付费", "120", "购买", "1", "使用"]:
            self.assertIsNone(decide([*rows, box(bad)]))
            self.assertIsNone(decide([*rows[:4], box(bad), *rows[5:]]))
        for index, replacement in (
            (1, box("3", 172, 218)),
            (2, box(lang.droplet, 588, 228)),
            (5, box("MAX", 537, 480)),
            (6, box("2", 682, 480)),
            (8, box(lang.use_item, 1086, 632)),
        ):
            self.assertIsNone(decide([*rows[:index], replacement, *rows[index + 1 :]]))
        timed = item
        item = Item(lang.droplet, 2, (1086, 632), 2)
        ordinary = [*rows[:2], box(lang.droplet, 588, 228), box("使用后可恢复60点原初之流。"), *rows[5:9]]
        self.assertEqual(decide(ordinary), (978, 480))
        self.assertIsNone(decide(rows))
        self.assertIsNone(decide([*ordinary[:3], rows[3], *ordinary[4:]]))
        self.assertIsNone(decide([*ordinary, box(lang.expiry_note)]))
        self.assertIsNone(decide([*ordinary, box("到账")]))
        self.assertIsNone(decide([*ordinary, box("12天3小时")]))
        item = timed
        self.assertIsNone(decide(ordinary))
        frame[474:484, 1020:1034] = 216
        self.assertIsNone(decide(rows))


def supply_item(stock, button):
    from src.image.commission_items import Item

    return Item("supply", stock, button, 3)
