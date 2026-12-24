# -*- coding: utf-8 -*-
"""《环带斗牌》纯视觉识别引擎（OpenCV + NumPy，无抓屏/UI 依赖）。

负责从一帧 16:9 BGR 图像中识别：
1. 当前阶段：calling（夺权阶段）/ playing（对局中）/ settlement（结算）/ unknown
2. 三家角色：landlord（军阀）/ peasant（拓荒者）/ None
3. 三家剩余张数徽章：0..20（支持缺少 3/4/9 模板时返回 None 不瞎猜）
4. 己方手牌点数序列（按竖向接缝切分，自适应 1~20 张，颜色区分大小王）
5. 顶部 3 张军阀牌（底牌）点数序列
6. 中央圆桌左/右出牌区点数序列（动态定位整段白色牌面 + 接缝切分，兼容单张/顺子/连对/飞机/炸弹/王炸）
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .cards import Rank
from .geometry import DEFAULT_LAYOUT, Box, Layout, build_layout
from .templates import TemplateSet

PHASE_UNKNOWN = "unknown"
PHASE_LOBBY = "lobby"
PHASE_READY = "ready"
PHASE_ROOM = "room"
PHASE_MATCHING = "matching"
PHASE_CALLING = "calling"
PHASE_PLAYING = "playing"
PHASE_SETTLEMENT = "settlement"

ROLE_LANDLORD = "landlord"
ROLE_PEASANT = "peasant"


@dataclass(frozen=True)
class FrameObservation:
    phase: str
    roles: dict[str, str | None]
    badges: dict[str, int | None]
    my_hand: list[Rank]
    top_cards: list[Rank]
    left_played: list[Rank]
    right_played: list[Rank]
    left_played_raw_count: int
    right_played_raw_count: int
    hand_seam_count: int
    hand_unrecognized: int
    left_unrecognized: int
    right_unrecognized: int
    left_passed: bool = False
    right_passed: bool = False


def ink_mask_bgr(bgr: np.ndarray, green_thr: int = 158) -> np.ndarray:
    """提取白底牌面上的深色或洋红色字形墨迹（前景=255, 背景=0）。

    游戏内黑色花色/点数 RGB 均偏低，洋红色花色/点数 G 通道极低；
    用 G 通道阈值可同时干净地提取黑字与红字。
    """
    g = bgr[:, :, 1]
    return np.where(g < green_thr, 255, 0).astype(np.uint8)


def is_red_ink(bgr: np.ndarray, mask: np.ndarray) -> bool:
    """判定一段字形墨迹是否为红色/洋红色（用于区分大王与小王）。"""
    pts = bgr[mask > 0]
    if pts.size == 0:
        return False
    r = pts[:, 2].astype(np.int16)
    g = pts[:, 1].astype(np.int16)
    return float(np.median(r - g)) > 48.0


def _merge_x_runs(xs: np.ndarray, gap: int = 3) -> list[tuple[int, int]]:
    if xs.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    s = int(xs[0])
    p = s
    for v in xs[1:]:
        iv = int(v)
        if iv - p <= gap:
            p = iv
        else:
            runs.append((s, p + 1))
            s = iv
            p = iv
    runs.append((s, p + 1))
    return runs


def find_hand_bounds(frame: np.ndarray, layout: Layout) -> tuple[int, int, int, int] | None:
    """定位底部己方手牌的整块白底边界 (x1, y1, x2, y2)。"""
    hb = layout.hand_band
    roi = frame[hb.y1:hb.y2, hb.x1:hb.x2]
    if roi.size == 0:
        return None
    wmask = (roi[:, :, 0] > 205) & (roi[:, :, 1] > 205) & (roi[:, :, 2] > 205)
    min_row_white = max(30, layout.px(260))
    ys = np.where(wmask.sum(axis=1) > min_row_white)[0]
    if ys.size < layout.px(120):
        return None
    y1 = hb.y1 + int(ys[0])
    y2 = hb.y1 + int(ys[-1]) + 1
    # 取卡牌下半部分白底区域确定左右边界（避开桌面反光与点数文字）
    sub_y1 = max(0, y2 - hb.y1 - layout.px(52))
    sub_y2 = max(sub_y1 + 1, y2 - hb.y1 - layout.px(18))
    col_ratio = wmask[sub_y1:sub_y2, :].mean(axis=0)
    xs = np.where(col_ratio > 0.45)[0]
    if xs.size < layout.px(40):
        return None
    x1 = hb.x1 + int(xs[0])
    x2 = hb.x1 + int(xs[-1]) + 1
    return x1, y1, x2, y2


def find_hand_seams(frame: np.ndarray, bounds: tuple[int, int, int, int], layout: Layout) -> list[int]:
    """通过贯穿牌身高度的暗竖线接缝切出每张手牌的左右边界。"""
    x1, y1, x2, y2 = bounds
    strip = frame[y1 + layout.px(4):y2 - layout.px(4), x1:x2]
    if strip.size == 0:
        return []
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    seam_score = (gray < 218).mean(axis=0)

    raw_seams: list[int] = []
    i = 0
    max_seam_w = max(4, layout.px(9))
    while i < len(seam_score):
        if seam_score[i] > 0.72:
            j = i
            while j < len(seam_score) and seam_score[j] > 0.52:
                j += 1
            if j - i <= max_seam_w:
                best = i + int(np.argmax(seam_score[i:j]))
                raw_seams.append(x1 + best)
            i = j
        else:
            i += 1

    # 强制补齐左右外边界
    min_gap = max(14, layout.px(32))
    if not raw_seams or raw_seams[0] - x1 > min_gap:
        raw_seams.insert(0, x1)
    if x2 - raw_seams[-1] > min_gap:
        raw_seams.append(x2)

    # 去重过近的接缝（保留分数更高者，此处简化为合并）
    cleaned: list[int] = [raw_seams[0]]
    for sx in raw_seams[1:]:
        if sx - cleaned[-1] >= min_gap:
            cleaned.append(sx)
    return cleaned


def _extract_rank_mask_from_slice(
    bgr_slice: np.ndarray,
    layout: Layout,
    *,
    is_played: bool = False,
    is_top: bool = False,
) -> tuple[np.ndarray | None, bool, bool]:
    """从单张牌的顶部切条提取干净点数墨迹掩码。

    返回 (mask, is_joker, is_red)。
    """
    h, w = bgr_slice.shape[:2]
    if h < 10 or w < 10:
        return None, False, False

    ink = ink_mask_bgr(bgr_slice, green_thr=152 if is_played else 158)
    # 顶牌/出牌区顶部 1..4 行常包含卡片外框暗横线，先按行密度整行抹除，
    # 避免它与左边缘竖线粘连成一个 L 形大连通块。
    if is_played or is_top:
        border_rows = max(2, layout.px(6))
        for ry in range(min(border_rows, h)):
            if (ink[ry, :] > 0).mean() > 0.48:
                ink[ry, :] = 0
    # 剔除贴近最外边缘的细竖接缝线条（不误删字形本身）
    pad_edge = max(1, layout.px(5 if is_played else 2))
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    clean = np.zeros_like(ink)

    min_area = layout.area(16 if is_played else 36)
    min_h = max(6, layout.px(11 if is_played else 16))
    max_line_w = max(2, layout.px(6 if is_played else 8))
    max_line_h = int(h * 0.65)

    valid_comps: list[tuple[int, int, int, int, int]] = []
    for i in range(1, n):
        cx, cy, cw, ch, ca = [int(v) for v in st[i]]
        if ca < min_area or ch < min_h:
            continue
        # 剔除顶牌或出牌区上沿的横条边框
        if (is_top or is_played) and cw >= int(w * 0.72) and ch <= max(6, layout.px(14)):
            continue
        # 出牌区切片中，跳过落在下半截的花色图标（点数始终从卡片顶部 1..10px 起）
        if is_played and cy >= int(h * 0.58):
            continue
        # 细竖接缝 / 外框边
        if cw <= max_line_w and ch >= max_line_h:
            continue
        # 贴在最外边缘的窄暗影（透视边框或斜向接缝碎片）
        # 注意：左/右最外卡的斜边高达 slice 高度 ~78%+，而数字 "10" 的 "1" 较短且偏内，
        # 因此宽 <=14px 的边缘块仅在足够高（>=75%）时才作为外框丢弃；极窄碎片（<=5px）仍一律丢弃。
        if cx <= pad_edge or cx + cw >= w - pad_edge:
            if is_played and ((cw <= layout.px(5)) or (cw <= layout.px(14) and ch >= int(h * 0.78))):
                continue
            if (not is_played) and cw <= layout.px(10) and ch >= int(h * 0.45):
                continue
        clean[lab == i] = 255
        valid_comps.append((cx, cy, cw, ch, ca))

    if not valid_comps:
        return None, False, False

    # 检测竖排 JOKER：通常在窄切片上竖直排列至少 2 个字母（如 J / O / K），总高显著大于宽
    xs_all = np.where(clean > 0)[1]
    ys_all = np.where(clean > 0)[0]
    if xs_all.size == 0:
        return None, False, False
    span_w = int(xs_all.max() - xs_all.min() + 1)
    span_h = int(ys_all.max() - ys_all.min() + 1)
    red = is_red_ink(bgr_slice, clean)

    # 手牌/顶牌/出牌的 JOKER 判定：
    # 在手牌顶条（高度 ~70px）中，"J" + "O" 竖排两段，总墨迹宽很窄（~19px@1440p），而普通单字宽 >= 28px（除了窄 J，但 J 是单连通块！）
    comp_count = len(valid_comps)
    narrow_thr = layout.px(24 if not is_played else 16)
    if is_played:
        # 出牌区顶部切条里，若出现竖排 JOKER（宽 <= 16 且至少 2 个上下排列的小连通域）
        if comp_count >= 2 and span_w <= narrow_thr and span_h >= int(h * 0.65):
            return clean, True, red
    elif is_top:
        # 顶牌右侧可能带兔耳插画（x>=36），判定竖排 JOKER 时仅看左侧 34px 列的连通块
        left_col = [c for c in valid_comps if c[0] < layout.px(34)]
        left_col.sort(key=lambda c: c[1])
        if len(left_col) >= 2:
            lc_x1 = min(c[0] for c in left_col)
            lc_x2 = max(c[0] + c[2] for c in left_col)
            vertical_stack = (
                left_col[1][1] >= left_col[0][1] + left_col[0][3] - max(1, layout.px(3))
                and (lc_x2 - lc_x1) <= layout.px(28)
            )
            if vertical_stack:
                jmask = np.zeros_like(clean)
                for cx, cy, cw, ch, _ in left_col:
                    jmask[cy:cy + ch, cx:cx + cw] = clean[cy:cy + ch, cx:cx + cw]
                return jmask, True, is_red_ink(bgr_slice, jmask)
    else:
        # 手牌点数区 y=918..988（h=70）：普通 J 是 1 个连通块且高约 55px；
        # 竖排 JOKER 是 2 个上下叠放的字母（J + O，宽 ~19px，y 明显断开）
        valid_comps.sort(key=lambda c: c[1])
        vertical_stack = (
            comp_count >= 2
            and valid_comps[1][1] >= valid_comps[0][1] + valid_comps[0][3] - 2
            and span_w <= layout.px(28)
        )
        if vertical_stack:
            return clean, True, red

    # 裁剪紧致外接框
    y1, y2 = int(ys_all.min()), int(ys_all.max()) + 1
    x1, x2 = int(xs_all.min()), int(xs_all.max()) + 1
    return clean[y1:y2, x1:x2], False, red


def read_my_hand(
    frame: np.ndarray,
    tpl: TemplateSet,
    layout: Layout = DEFAULT_LAYOUT,
) -> tuple[list[Rank], int, int]:
    """读取底部己方手牌点数序列。

    返回 (识别到的点数列表, 切分出的张数, 未识别张数)。
    """
    bounds = find_hand_bounds(frame, layout)
    if bounds is None:
        return [], 0, 0
    seams = find_hand_seams(frame, bounds, layout)
    if len(seams) < 2:
        return [], 0, 0

    ranks: list[Rank] = []
    unrecognized = 0
    ry1 = layout.hand_rank_y1
    ry2 = layout.hand_rank_y2
    max_cards = len(seams) - 1
    for i in range(max_cards):
        sx1, sx2 = seams[i], seams[i + 1]
        # 右侧最后一张牌很宽（含大花色图标），只取其左侧点数宽度，避免花色混入
        max_rank_w = layout.px(74)
        crop_x1 = sx1 + layout.px(2)
        crop_x2 = min(sx2 - layout.px(1), sx1 + max_rank_w)
        if crop_x2 <= crop_x1 + 4:
            unrecognized += 1
            continue
        sl = frame[ry1:ry2, crop_x1:crop_x2]
        mask, is_joker, is_red = _extract_rank_mask_from_slice(sl, layout)
        if mask is None:
            unrecognized += 1
            continue
        if is_joker:
            ranks.append(Rank.BIG_JOKER if is_red else Rank.SMALL_JOKER)
            continue
        r, _sc = tpl.match_rank(mask, prefer_played=False, min_score=0.62)
        if r is None:
            unrecognized += 1
        else:
            ranks.append(r)
    return ranks, max_cards, unrecognized


def top_cards_revealed(frame: np.ndarray, layout: Layout = DEFAULT_LAYOUT) -> bool:
    """判断顶部 3 张军阀牌（底牌）是否已翻开为白色正面。"""
    white_hits = 0
    for box in layout.top_card_boxes:
        roi = box.crop(frame)
        if roi.size == 0:
            continue
        wratio = float(((roi[:, :, 0] > 210) & (roi[:, :, 1] > 210) & (roi[:, :, 2] > 210)).mean())
        if wratio > 0.35:
            white_hits += 1
    return white_hits == 3


def read_top_cards(
    frame: np.ndarray,
    tpl: TemplateSet,
    layout: Layout = DEFAULT_LAYOUT,
) -> list[Rank]:
    """读取顶部已翻开的 3 张军阀牌。"""
    if not top_cards_revealed(frame, layout):
        return []
    out: list[Rank] = []
    for box in layout.top_card_boxes:
        # 顶牌点数位于左上角 y=4..62（恰好涵盖竖排 J+O，避开 y>=63 的花色图标）
        sub = frame[
            box.y1 + layout.px(4):box.y1 + layout.px(63),
            box.x1 + layout.px(4):box.x1 + layout.px(66),
        ]
        mask, is_joker, is_red = _extract_rank_mask_from_slice(sub, layout, is_top=True)
        if mask is None:
            continue
        if is_joker:
            out.append(Rank.BIG_JOKER if is_red else Rank.SMALL_JOKER)
            continue
        r, _sc = tpl.match_rank(mask, prefer_played=False, min_score=0.58)
        if r is not None:
            out.append(r)
    return out


def _find_played_blob(frame: np.ndarray, region: Box, layout: Layout) -> Box | None:
    roi = region.crop(frame)
    if roi.size == 0:
        return None
    wm = ((roi[:, :, 0] > 180) & (roi[:, :, 1] > 180) & (roi[:, :, 2] > 180)).astype(np.uint8)
    k = max(3, layout.px(9))
    wm = cv2.morphologyEx(wm, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(wm, 8)
    best: Box | None = None
    best_area = 0
    min_area = layout.area(3500)
    min_h = layout.px(70)
    for i in range(1, n):
        cx, cy, cw, ch, ca = [int(v) for v in st[i]]
        if ca > min_area and ch > min_h and ca > best_area:
            best_area = ca
            best = Box(region.x1 + cx, region.y1 + cy, region.x1 + cx + cw, region.y1 + cy + ch)
    return best


def _slice_played_cards(frame: np.ndarray, blob: Box, layout: Layout) -> list[tuple[int, int, int, int]]:
    """把中央出牌区的整段白色牌面切成单张点数框 (x1, y1, x2, y2)。

    通过贯穿牌身高度的暗竖线接缝投影定位多张连出（顺子/连对/飞机/炸弹/三带一）的每一张牌，
    比单看顶部字形连通域更抗「10 与接缝轻微接触」；最后一张牌只取其左侧点数宽度。
    """
    top_h = max(20, layout.px(40))
    y1 = blob.y1
    y2 = min(blob.y2, blob.y1 + top_h)

    # 单张出牌（宽度 ~118px@1440p，两张起 >=160px）：直接取左侧点数区，防止 "4"/"K" 竖笔被误切为卡缝
    if blob.w < layout.px(145):
        return [(blob.x1 + layout.px(2), y1, min(blob.x2 - layout.px(2), blob.x1 + layout.px(58)), y2)]

    full = frame[blob.y1 + layout.px(12):blob.y2 - layout.px(10), blob.x1:blob.x2]
    if full.size == 0:
        return []
    gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
    seam_score = (gray < 210).mean(axis=0)

    # 记录完整暗接缝峰值，并将每条接缝裁剪宽度限制在 peak±1px，
    # 防止 "10 10 10 10" 炸弹中紧贴接缝的窄数字 "1" 被吞掉。
    left_margin = layout.px(12)
    right_margin = layout.px(65)
    raw_seams: list[tuple[int, float]] = []
    i = left_margin
    end_limit = max(left_margin, len(seam_score) - right_margin)
    while i < end_limit:
        if seam_score[i] > 0.50:
            j = i
            while j < end_limit and seam_score[j] > 0.46:
                j += 1
            peak = i + int(np.argmax(seam_score[i:j]))
            raw_seams.append((peak, float(seam_score[peak])))
            i = j
        else:
            i += 1

    # 合并过近接缝（保留投影分数最高的一条）
    min_card_step = max(18, layout.px(36))
    clean_seams: list[tuple[int, float]] = []
    for peak, sc in raw_seams:
        if not clean_seams or peak - clean_seams[-1][0] >= min_card_step:
            clean_seams.append((peak, sc))
        elif sc > clean_seams[-1][1]:
            clean_seams[-1] = (peak, sc)

    half = max(1, layout.px(1))
    boxes: list[tuple[int, int, int, int]] = []
    max_last_w = layout.px(56)
    cur_x = blob.x1 + layout.px(2)
    for peak, _ in clean_seams:
        cx2 = blob.x1 + peak - half
        if cx2 - cur_x >= layout.px(18):
            boxes.append((cur_x, y1, cx2, y2))
        cur_x = blob.x1 + peak + half + 1
    # 最后一张牌
    last_x2 = min(blob.x2 - layout.px(2), cur_x + max_last_w)
    if last_x2 - cur_x >= layout.px(18):
        boxes.append((cur_x, y1, last_x2, y2))
    return boxes


def _detect_played_joker(frame: np.ndarray, blob: Box, x1: int, x2: int, layout: Layout) -> tuple[bool, bool]:
    """检测出牌区单张竖排 JOKER（贯穿整张牌高的 J/O/K/E/R），返回 (is_joker, is_red)。"""
    fy1 = blob.y1 + layout.px(2)
    fy2 = blob.y2 - layout.px(4)
    full = frame[fy1:fy2, x1:x2]
    if full.size == 0:
        return False, False
    h, w = full.shape[:2]
    mk = ink_mask_bgr(full, green_thr=152)
    # 剔除顶边暗横线
    for ry in range(min(max(2, layout.px(5)), h)):
        if (mk[ry, :] > 0).mean() > 0.55:
            mk[ry, :] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(mk, 8)
    # 竖排单个字母尺寸范围（@1440p 约 12..20 x 14..20；@1080p 约 9..16 x 11..16）
    min_lh = max(7, layout.px(12))
    max_lh = max(16, layout.px(26))
    max_lw = max(16, layout.px(26))
    min_area = layout.area(28)
    # 仅看左侧字母列（避开小王右侧小丑插画）
    col_limit = max(18, layout.px(32))
    letters: list[tuple[int, int, int, int, int]] = []
    for i in range(1, n):
        cx, cy, cw, ch, ca = [int(v) for v in st[i]]
        if ca < min_area or cx >= col_limit:
            continue
        if min_lh <= ch <= max_lh and cw <= max_lw and (cw <= max_lw):
            # 过滤贴左边缘的细长竖边
            if cx <= layout.px(3) and cw <= layout.px(8) and ch >= int(h * 0.4):
                continue
            letters.append((cx, cy, cw, ch, i))
    if len(letters) < 4:
        return False, False
    letters.sort(key=lambda c: c[1])
    # 至少 4 个字母竖向依次不重叠且中心 x 基本对齐
    chain = [letters[0]]
    for c in letters[1:]:
        prev = chain[-1]
        if c[1] >= prev[1] + prev[3] - max(2, layout.px(3)):
            if abs((c[0] + c[2] / 2) - (prev[0] + prev[2] / 2)) <= max(6, layout.px(10)):
                chain.append(c)
    if len(chain) < 4:
        return False, False
    span_h = (chain[-1][1] + chain[-1][3]) - chain[0][1]
    if span_h < int(h * 0.65):
        return False, False
    jmask = np.zeros_like(mk)
    for _, _, _, _, idx in chain:
        jmask[lab == idx] = 255
    return True, is_red_ink(full, jmask)


def _extract_double_row_boxes(
    frame: np.ndarray,
    blob: Box,
    layout: Layout,
) -> tuple[list[tuple[int, int, int, int]], Box, list[tuple[int, int, int, int]]] | None:
    """将双行重叠出牌（如 7+ 张长顺子/连对/飞机）拆成 (row1_boxes, row2_blob, row2_boxes)。"""
    r2_y1 = blob.y2 - layout.px(119)
    if r2_y1 <= blob.y1 + layout.px(24):
        return None
    # 1) 从完全低于第一行的底带定位第二行左右边界
    bot_y1 = max(blob.y1, blob.y2 - layout.px(22))
    bot_y2 = max(bot_y1 + 1, blob.y2 - layout.px(6))
    bot = frame[bot_y1:bot_y2, blob.x1:blob.x2]
    if bot.size == 0:
        return None
    wbot = ((bot[:, :, 0] > 180) & (bot[:, :, 1] > 180) & (bot[:, :, 2] > 180)).mean(axis=0)
    xs_bot = np.where(wbot > 0.50)[0]
    if xs_bot.size < layout.px(60):
        return None
    r2_x1 = blob.x1 + int(xs_bot[0])
    r2_x2 = blob.x1 + int(xs_bot[-1]) + 1
    r2_blob = Box(r2_x1, r2_y1, r2_x2, blob.y2)

    # 2) 在第一行自身白底区间内定位左/右边界与竖直卡缝（避开第二行错位接缝与透视暗边）
    r1_sy1 = blob.y1 + layout.px(6)
    r1_sy2 = max(r1_sy1 + 1, r2_y1 - layout.px(3))
    r1_roi = frame[r1_sy1:r1_sy2, blob.x1:blob.x2]
    if r1_roi.size == 0:
        return None
    wm1 = ((r1_roi[:, :, 0] > 180) & (r1_roi[:, :, 1] > 180) & (r1_roi[:, :, 2] > 180)).mean(axis=0)
    xs1 = np.where(wm1 > 0.35)[0]
    if xs1.size < layout.px(60):
        return None
    r1_x1 = max(blob.x1, blob.x1 + int(xs1[0]) - layout.px(3))
    r1_x2 = min(blob.x2, blob.x1 + int(xs1[-1]) + 1)

    r1_gray = cv2.cvtColor(frame[r1_sy1:r1_sy2, r1_x1:r1_x2], cv2.COLOR_BGR2GRAY)
    r1_seam = (r1_gray < 215).mean(axis=0)
    left_margin = layout.px(12)
    end_limit = max(left_margin, len(r1_seam) - layout.px(65))
    raw_seams: list[tuple[int, float]] = []
    i = left_margin
    while i < end_limit:
        if r1_seam[i] > 0.72:
            j = i
            while j < end_limit and r1_seam[j] > 0.65:
                j += 1
            peak = i + int(np.argmax(r1_seam[i:j]))
            raw_seams.append((peak, float(r1_seam[peak])))
            i = j
        else:
            i += 1
    min_step = max(18, layout.px(36))
    clean_seams: list[tuple[int, float]] = []
    for pk, sc in raw_seams:
        if not clean_seams or pk - clean_seams[-1][0] >= min_step:
            clean_seams.append((pk, sc))
        elif sc > clean_seams[-1][1]:
            clean_seams[-1] = (pk, sc)

    half = max(1, layout.px(1))
    r1_y2 = min(blob.y2, blob.y1 + max(20, layout.px(44)))
    r1_boxes: list[tuple[int, int, int, int]] = []
    cur_x = r1_x1
    for pk, _ in clean_seams:
        cx2 = r1_x1 + pk - half
        if cx2 - cur_x >= layout.px(18):
            r1_boxes.append((cur_x, blob.y1, cx2, r1_y2))
        cur_x = r1_x1 + pk + half + 1
    last_x2 = min(r1_x2 - layout.px(2), cur_x + layout.px(56))
    if last_x2 - cur_x >= layout.px(18):
        r1_boxes.append((cur_x, blob.y1, last_x2, r1_y2))

    r2_boxes = _slice_played_cards(frame, r2_blob, layout)
    return r1_boxes, r2_blob, r2_boxes


def read_played_side(
    frame: np.ndarray,
    region: Box,
    tpl: TemplateSet,
    layout: Layout = DEFAULT_LAYOUT,
) -> tuple[list[Rank], int, int]:
    """读取左侧或右侧对手出牌区的点数列表。

    兼容单行与双行重叠出牌（7+ 张长顺子/连对/飞机）。
    返回 (识别点数列表, 切分张数, 未识别张数)。
    """
    blob = _find_played_blob(frame, region, layout)
    if blob is None:
        return [], 0, 0
    is_double = blob.h >= layout.px(142)
    # 过滤仍在半空飞行的牌面（单行落桌 y1≈493..498, y2≈613；双行落桌 y1≈467, y2≈635 @1440p）
    if is_double:
        if blob.y1 < layout.px(448) or blob.y2 < layout.px(612):
            return [], 0, 0
    else:
        if blob.y1 < layout.px(486) or blob.y2 < layout.px(602):
            return [], 0, 0

    def _match_boxes(boxes: list[tuple[int, int, int, int]], *, allow_joker: bool) -> tuple[list[Rank], int]:
        out: list[Rank] = []
        unrec = 0
        for (x1, y1, x2, y2) in boxes:
            if allow_joker:
                is_j, is_red = _detect_played_joker(frame, blob, x1, x2, layout)
                if is_j:
                    out.append(Rank.BIG_JOKER if is_red else Rank.SMALL_JOKER)
                    continue
            sl = frame[y1:y2, x1:x2]
            mask, is_joker, is_red = _extract_rank_mask_from_slice(sl, layout, is_played=True)
            if mask is None:
                continue
            if is_joker:
                out.append(Rank.BIG_JOKER if is_red else Rank.SMALL_JOKER)
                continue
            r, _sc = tpl.match_rank(mask, prefer_played=True, min_score=0.58)
            if r is None:
                unrec += 1
            else:
                out.append(r)
        return out, unrec

    if is_double:
        split = _extract_double_row_boxes(frame, blob, layout)
        if split is not None:
            r1_boxes, _r2_blob, r2_boxes = split
            r1_ranks, r1_unrec = _match_boxes(r1_boxes, allow_joker=False)
            r2_ranks, r2_unrec = _match_boxes(r2_boxes, allow_joker=False)
            ranks = r1_ranks + r2_ranks
            unrec = r1_unrec + r2_unrec
            return ranks, len(ranks) + unrec, unrec

    boxes = _slice_played_cards(frame, blob, layout)
    ranks, unrecognized = _match_boxes(boxes, allow_joker=True)
    return ranks, len(ranks) + unrecognized, unrecognized


def detect_role(frame: np.ndarray, box: Box) -> str | None:
    """识别座位角色徽章：绿色=军阀(landlord)，黄色=拓荒者(peasant)，无=None。"""
    roi = box.crop(frame)
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    yel = float(((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] > 140) & (hsv[:, :, 2] > 140)).mean())
    grn = float(((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 70) & (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 100)).mean())
    if grn >= 0.16 and grn > yel:
        return ROLE_LANDLORD
    if yel >= 0.18 and yel > grn:
        return ROLE_PEASANT
    return None


def read_badge_number(
    frame: np.ndarray,
    box: Box,
    tpl: TemplateSet,
    layout: Layout = DEFAULT_LAYOUT,
    *,
    min_score: float = 0.64,
) -> int | None:
    """读取座位剩余张数徽章里的 1~2 位白色数字（0..20）。"""
    roi = box.crop(frame)
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    wm = np.where(gray > 195, 255, 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(wm, 8)
    min_h = max(8, layout.px(14))
    max_h = max(18, layout.px(34))
    min_area = layout.area(20)
    comps: list[tuple[int, int, int, int, int]] = []
    for i in range(1, n):
        cx, cy, cw, ch, ca = [int(v) for v in st[i]]
        if min_h <= ch <= max_h and ca >= min_area and cw <= layout.px(26):
            comps.append((cx, cy, cw, ch, i))
    if not comps or len(comps) > 2:
        return None
    comps.sort(key=lambda c: c[0])
    digits: list[str] = []
    for cx, cy, cw, ch, idx in comps:
        mask = np.where(lab[cy:cy + ch, cx:cx + cw] == idx, 255, 0).astype(np.uint8)
        d, _sc = tpl.match_badge_digit(mask, min_score=min_score)
        if d is None:
            return None
        digits.append(str(d))
    val = int("".join(digits))
    return val if 0 <= val <= 20 else None


def looks_like_settlement(frame: np.ndarray, layout: Layout = DEFAULT_LAYOUT) -> bool:
    """检测结算界面：顶部出现高饱和黄色横条（按行最大占比）+ 大面积深黑背景。"""
    bar = layout.settlement_bar.crop(frame)
    body = layout.settlement_body.crop(frame)
    if bar.size == 0 or body.size == 0:
        return False
    hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    yel = (hsv[:, :, 0] >= 20) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] > 150) & (hsv[:, :, 2] > 180)
    if float(yel.mean(axis=1).max()) < 0.50:
        return False
    dark = float((cv2.cvtColor(body, cv2.COLOR_BGR2GRAY) < 35).mean())
    return dark > 0.42


def looks_like_matching(frame: np.ndarray, layout: Layout = DEFAULT_LAYOUT) -> bool:
    """检测「匹配成功」过渡页：左侧纯青绿高亮面板 + 右侧暗色模糊背景。"""
    left = layout.matching_left_panel.crop(frame)
    right = layout.matching_right_bg.crop(frame)
    if left.size == 0 or right.size == 0:
        return False
    hsv = cv2.cvtColor(left, cv2.COLOR_BGR2HSV)
    grn = float(((hsv[:, :, 0] >= 36) & (hsv[:, :, 0] <= 60) & (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 170)).mean())
    if grn < 0.85:
        return False
    right_mean = float(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY).mean())
    return right_mean < 95.0


def looks_like_lobby(frame: np.ndarray, layout: Layout = DEFAULT_LAYOUT) -> bool:
    """检测主页面（蓝/绿双主题通用）：右下青色「组队参与」+ 黄色「开始匹配」按钮。"""
    c_roi = layout.lobby_cyan_btn.crop(frame)
    y_roi = layout.lobby_yellow_btn.crop(frame)
    if c_roi.size == 0 or y_roi.size == 0:
        return False
    ch = cv2.cvtColor(c_roi, cv2.COLOR_BGR2HSV)
    yh = cv2.cvtColor(y_roi, cv2.COLOR_BGR2HSV)
    cyan = float(((ch[:, :, 0] >= 85) & (ch[:, :, 0] <= 105) & (ch[:, :, 1] > 120) & (ch[:, :, 2] > 170)).mean())
    yel = float(((yh[:, :, 0] >= 22) & (yh[:, :, 0] <= 34) & (yh[:, :, 1] > 170) & (yh[:, :, 2] > 200)).mean())
    return cyan >= 0.55 and yel >= 0.55


def looks_like_ready(frame: np.ndarray, layout: Layout = DEFAULT_LAYOUT) -> bool:
    """检测准备页面（快速匹配）：底边通栏黄色边条 + 左上深黑背景 + 右下黄色按钮。"""
    bar = layout.ready_bottom_bar.crop(frame)
    dark = layout.ready_top_dark.crop(frame)
    y_roi = layout.lobby_yellow_btn.crop(frame)
    if bar.size == 0 or dark.size == 0 or y_roi.size == 0:
        return False
    bh = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    yh = cv2.cvtColor(y_roi, cv2.COLOR_BGR2HSV)
    rbar = float(((bh[:, :, 0] >= 22) & (bh[:, :, 0] <= 34) & (bh[:, :, 1] > 170) & (bh[:, :, 2] > 200)).mean())
    rdark = float((cv2.cvtColor(dark, cv2.COLOR_BGR2GRAY) < 50).mean())
    ryel = float(((yh[:, :, 0] >= 22) & (yh[:, :, 0] <= 34) & (yh[:, :, 1] > 170) & (yh[:, :, 2] > 200)).mean())
    return rbar >= 0.70 and rdark >= 0.60 and ryel >= 0.45


def looks_like_room(frame: np.ndarray, layout: Layout = DEFAULT_LAYOUT) -> bool:
    """检测房间页面（游乐房间）：中右大面积浅灰白底 + 左上绿色渐变区 + 右下黄色「开始匹配」按钮。"""
    light = layout.room_light_body.crop(frame)
    green = layout.room_top_green.crop(frame)
    y_roi = layout.lobby_yellow_btn.crop(frame)
    if light.size == 0 or green.size == 0 or y_roi.size == 0:
        return False
    lratio = float((cv2.cvtColor(light, cv2.COLOR_BGR2GRAY) > 195).mean())
    gh = cv2.cvtColor(green, cv2.COLOR_BGR2HSV)
    gratio = float(((gh[:, :, 0] >= 35) & (gh[:, :, 0] <= 62) & (gh[:, :, 1] > 90) & (gh[:, :, 2] > 140)).mean())
    yh = cv2.cvtColor(y_roi, cv2.COLOR_BGR2HSV)
    yratio = float(((yh[:, :, 0] >= 22) & (yh[:, :, 0] <= 34) & (yh[:, :, 1] > 170) & (yh[:, :, 2] > 200)).mean())
    return lratio >= 0.70 and gratio >= 0.55 and yratio >= 0.45


def analyze_frame(
    frame: np.ndarray,
    tpl: TemplateSet,
    layout: Layout | None = None,
) -> FrameObservation:
    """完整解析单帧画面并返回结构化观察结果。"""
    if layout is None:
        h, w = frame.shape[:2]
        layout = build_layout(w, h)

    roles = {
        "left": detect_role(frame, layout.role_left),
        "right": detect_role(frame, layout.role_right),
        "bottom": detect_role(frame, layout.role_bottom),
    }

    if looks_like_settlement(frame, layout):
        return FrameObservation(
            phase=PHASE_SETTLEMENT,
            roles=roles,
            badges={"left": None, "right": None, "bottom": None},
            my_hand=[],
            top_cards=[],
            left_played=[],
            right_played=[],
            left_played_raw_count=0,
            right_played_raw_count=0,
            hand_seam_count=0,
            hand_unrecognized=0,
            left_unrecognized=0,
            right_unrecognized=0,
        )

    if looks_like_matching(frame, layout):
        return FrameObservation(
            phase=PHASE_MATCHING,
            roles={"left": None, "right": None, "bottom": None},
            badges={"left": None, "right": None, "bottom": None},
            my_hand=[],
            top_cards=[],
            left_played=[],
            right_played=[],
            left_played_raw_count=0,
            right_played_raw_count=0,
            hand_seam_count=0,
            hand_unrecognized=0,
            left_unrecognized=0,
            right_unrecognized=0,
        )

    for fn, ph in (
        (looks_like_lobby, PHASE_LOBBY),
        (looks_like_ready, PHASE_READY),
        (looks_like_room, PHASE_ROOM),
    ):
        if fn(frame, layout):
            return FrameObservation(
                phase=ph,
                roles={"left": None, "right": None, "bottom": None},
                badges={"left": None, "right": None, "bottom": None},
                my_hand=[],
                top_cards=[],
                left_played=[],
                right_played=[],
                left_played_raw_count=0,
                right_played_raw_count=0,
                hand_seam_count=0,
                hand_unrecognized=0,
                left_unrecognized=0,
                right_unrecognized=0,
            )

    hand, seam_cnt, hand_unrec = read_my_hand(frame, tpl, layout)
    revealed = top_cards_revealed(frame, layout)
    landlord_cnt = sum(1 for v in roles.values() if v == ROLE_LANDLORD)

    has_all_roles = all(roles[k] is not None for k in ("left", "right", "bottom"))
    if revealed or (has_all_roles and landlord_cnt == 1):
        phase = PHASE_PLAYING
    elif seam_cnt >= 14:
        phase = PHASE_CALLING
    else:
        phase = PHASE_UNKNOWN

    badges = {
        "left": read_badge_number(frame, layout.badge_left, tpl, layout) if phase != PHASE_UNKNOWN else None,
        "right": read_badge_number(frame, layout.badge_right, tpl, layout) if phase != PHASE_UNKNOWN else None,
        "bottom": read_badge_number(frame, layout.badge_bottom, tpl, layout) if phase != PHASE_UNKNOWN else None,
    }
    top = read_top_cards(frame, tpl, layout) if phase == PHASE_PLAYING else []
    lp, lp_raw, lp_unrec = read_played_side(frame, layout.played_left, tpl, layout) if phase == PHASE_PLAYING else ([], 0, 0)
    rp, rp_raw, rp_unrec = read_played_side(frame, layout.played_right, tpl, layout) if phase == PHASE_PLAYING else ([], 0, 0)
    # 仅在对应出牌区没有白底牌面时检测「放弃」高亮胶囊，彻底避免和白牌混淆
    l_pass = (
        tpl.match_pass_text(layout.pass_left.crop(frame), scale=layout.scale)[0]
        if (phase == PHASE_PLAYING and not lp and lp_raw == 0)
        else False
    )
    r_pass = (
        tpl.match_pass_text(layout.pass_right.crop(frame), scale=layout.scale)[0]
        if (phase == PHASE_PLAYING and not rp and rp_raw == 0)
        else False
    )

    return FrameObservation(
        phase=phase,
        roles=roles,
        badges=badges,
        my_hand=hand,
        top_cards=top,
        left_played=lp,
        right_played=rp,
        left_played_raw_count=lp_raw,
        right_played_raw_count=rp_raw,
        hand_seam_count=seam_cnt,
        hand_unrecognized=hand_unrec,
        left_unrecognized=lp_unrec,
        right_unrecognized=rp_unrec,
        left_passed=l_pass,
        right_passed=r_pass,
    )
