package io.github.zuogeren.hddpcounter

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * 《环带斗牌》纯 Kotlin 视觉识别引擎（与 PC 端 core/vision.py 逻辑一一对应）。
 */
object Vision {

    private data class Comp(val x: Int, val y: Int, val w: Int, val h: Int, val area: Int, val label: Int)

    private data class RankExtract(val bin: BooleanArray, val w: Int, val h: Int, val isJoker: Boolean, val isRed: Boolean)

    private fun readPixels(bmp: Bitmap, box: Box): IntArray {
        val bw = box.w
        val bh = box.h
        if (bw <= 0 || bh <= 0) return IntArray(0)
        val px = IntArray(bw * bh)
        bmp.getPixels(px, 0, bw, box.x1, box.y1, bw, bh)
        return px
    }

    /** 将 ARGB 像素转为 OpenCV 尺度 HSV (H:0..180, S:0..255, V:0..255)。 */
    private fun rgbToHsv(c: Int, out: IntArray) {
        val r = (c shr 16) and 0xFF
        val g = (c shr 8) and 0xFF
        val b = c and 0xFF
        val mx = max(r, max(g, b))
        val mn = min(r, min(g, b))
        val d = mx - mn
        val v = mx
        val s = if (mx == 0) 0 else (d * 255) / mx
        val h = if (d == 0) 0 else when (mx) {
            r -> ((30 * (g - b)) / d + 180) % 180
            g -> (30 * (b - r)) / d + 60
            else -> (30 * (r - g)) / d + 120
        }
        out[0] = h
        out[1] = s
        out[2] = v
    }

    private fun luma(c: Int): Int {
        val r = (c shr 16) and 0xFF
        val g = (c shr 8) and 0xFF
        val b = c and 0xFF
        return (299 * r + 587 * g + 114 * b) / 1000
    }

    private fun isWhite(c: Int, thr: Int): Boolean =
        ((c shr 16) and 0xFF) > thr && ((c shr 8) and 0xFF) > thr && (c and 0xFF) > thr

    private fun isRedInk(px: IntArray, mask: BooleanArray): Boolean {
        val diffs = ArrayList<Int>(64)
        for (i in mask.indices) {
            if (mask[i]) {
                val c = px[i]
                diffs.add(((c shr 16) and 0xFF) - ((c shr 8) and 0xFF))
            }
        }
        if (diffs.isEmpty()) return false
        diffs.sort()
        return diffs[diffs.size / 2] > 48
    }

    /** 8-连通域标记（BFS，轻量无递归）。 */
    private fun connectedComponents(bin: BooleanArray, w: Int, h: Int): Pair<IntArray, List<Comp>> {
        val labels = IntArray(w * h)
        val comps = ArrayList<Comp>()
        val queue = IntArray(w * h)
        var nextLabel = 1
        for (y in 0 until h) {
            for (x in 0 until w) {
                val start = y * w + x
                if (!bin[start] || labels[start] != 0) continue
                val lbl = nextLabel++
                var head = 0
                var tail = 0
                queue[tail++] = start
                labels[start] = lbl
                var minX = x; var maxX = x; var minY = y; var maxY = y
                while (head < tail) {
                    val cur = queue[head++]
                    val cy = cur / w
                    val cx = cur - cy * w
                    if (cx < minX) minX = cx
                    if (cx > maxX) maxX = cx
                    if (cy < minY) minY = cy
                    if (cy > maxY) maxY = cy
                    val y0 = max(0, cy - 1)
                    val y1 = min(h - 1, cy + 1)
                    val x0 = max(0, cx - 1)
                    val x1 = min(w - 1, cx + 1)
                    for (ny in y0..y1) {
                        val ro = ny * w
                        for (nx in x0..x1) {
                            val ni = ro + nx
                            if (bin[ni] && labels[ni] == 0) {
                                labels[ni] = lbl
                                queue[tail++] = ni
                            }
                        }
                    }
                }
                comps.add(Comp(minX, minY, maxX - minX + 1, maxY - minY + 1, tail, lbl))
            }
        }
        return labels to comps
    }

    // ------------------------------------------------------------ 页面检测
    fun looksLikeSettlement(bmp: Bitmap, lay: Layout): Boolean {
        val bar = lay.settlementBar
        val body = lay.settlementBody
        if (bar.w <= 0 || bar.h <= 0 || body.w <= 0 || body.h <= 0) return false
        val bpx = readPixels(bmp, bar)
        val hsv = IntArray(3)
        var maxRowRatio = 0f
        for (y in 0 until bar.h) {
            var yel = 0
            val ro = y * bar.w
            for (x in 0 until bar.w) {
                rgbToHsv(bpx[ro + x], hsv)
                if (hsv[0] in 20..36 && hsv[1] > 150 && hsv[2] > 180) yel++
            }
            val ratio = yel.toFloat() / bar.w
            if (ratio > maxRowRatio) maxRowRatio = ratio
        }
        if (maxRowRatio < 0.50f) return false
        val dpx = readPixels(bmp, body)
        var dark = 0
        for (c in dpx) if (luma(c) < 35) dark++
        return dark.toFloat() / dpx.size > 0.42f
    }

    fun looksLikeMatching(bmp: Bitmap, lay: Layout): Boolean {
        val left = lay.matchingLeftPanel
        val right = lay.matchingRightBg
        if (left.w <= 0 || left.h <= 0 || right.w <= 0 || right.h <= 0) return false
        val lpx = readPixels(bmp, left)
        val hsv = IntArray(3)
        var grn = 0
        for (c in lpx) {
            rgbToHsv(c, hsv)
            if (hsv[0] in 36..60 && hsv[1] > 100 && hsv[2] > 170) grn++
        }
        if (grn.toFloat() / lpx.size < 0.85f) return false
        val rpx = readPixels(bmp, right)
        var sum = 0L
        for (c in rpx) sum += luma(c)
        return (sum.toFloat() / rpx.size) < 95f
    }

    fun looksLikeLobby(bmp: Bitmap, lay: Layout): Boolean {
        val cb = lay.lobbyCyanBtn
        val yb = lay.lobbyYellowBtn
        if (cb.w <= 0 || cb.h <= 0 || yb.w <= 0 || yb.h <= 0) return false
        val hsv = IntArray(3)
        val cpx = readPixels(bmp, cb)
        var cyan = 0
        for (c in cpx) {
            rgbToHsv(c, hsv)
            if (hsv[0] in 85..105 && hsv[1] > 120 && hsv[2] > 170) cyan++
        }
        if (cyan.toFloat() / cpx.size < 0.55f) return false
        val ypx = readPixels(bmp, yb)
        var yel = 0
        for (c in ypx) {
            rgbToHsv(c, hsv)
            if (hsv[0] in 22..34 && hsv[1] > 170 && hsv[2] > 200) yel++
        }
        return yel.toFloat() / ypx.size >= 0.55f
    }

    fun looksLikeReady(bmp: Bitmap, lay: Layout): Boolean {
        val bar = lay.readyBottomBar
        val dark = lay.readyTopDark
        val yb = lay.lobbyYellowBtn
        if (bar.w <= 0 || bar.h <= 0 || dark.w <= 0 || dark.h <= 0 || yb.w <= 0 || yb.h <= 0) return false
        val hsv = IntArray(3)
        val bpx = readPixels(bmp, bar)
        var rbar = 0
        for (c in bpx) {
            rgbToHsv(c, hsv)
            if (hsv[0] in 22..34 && hsv[1] > 170 && hsv[2] > 200) rbar++
        }
        if (rbar.toFloat() / bpx.size < 0.70f) return false
        val dpx = readPixels(bmp, dark)
        var dcnt = 0
        for (c in dpx) if (luma(c) < 50) dcnt++
        if (dcnt.toFloat() / dpx.size < 0.60f) return false
        val ypx = readPixels(bmp, yb)
        var ryel = 0
        for (c in ypx) {
            rgbToHsv(c, hsv)
            if (hsv[0] in 22..34 && hsv[1] > 170 && hsv[2] > 200) ryel++
        }
        return ryel.toFloat() / ypx.size >= 0.45f
    }

    fun looksLikeRoom(bmp: Bitmap, lay: Layout): Boolean {
        val light = lay.roomLightBody
        val green = lay.roomTopGreen
        val yb = lay.lobbyYellowBtn
        if (light.w <= 0 || light.h <= 0 || green.w <= 0 || green.h <= 0 || yb.w <= 0 || yb.h <= 0) return false
        val lpx = readPixels(bmp, light)
        var lcnt = 0
        for (c in lpx) if (luma(c) > 195) lcnt++
        if (lcnt.toFloat() / lpx.size < 0.70f) return false
        val hsv = IntArray(3)
        val gpx = readPixels(bmp, green)
        var gcnt = 0
        for (c in gpx) {
            rgbToHsv(c, hsv)
            if (hsv[0] in 35..62 && hsv[1] > 90 && hsv[2] > 140) gcnt++
        }
        if (gcnt.toFloat() / gpx.size < 0.55f) return false
        val ypx = readPixels(bmp, yb)
        var ycnt = 0
        for (c in ypx) {
            rgbToHsv(c, hsv)
            if (hsv[0] in 22..34 && hsv[1] > 170 && hsv[2] > 200) ycnt++
        }
        return ycnt.toFloat() / ypx.size >= 0.45f
    }

    // ------------------------------------------------------------ 角色与徽章
    private fun detectRole(bmp: Bitmap, box: Box): String? {
        if (box.w <= 0 || box.h <= 0) return null
        val px = readPixels(bmp, box)
        val hsv = IntArray(3)
        var yel = 0
        var grn = 0
        for (c in px) {
            rgbToHsv(c, hsv)
            if (hsv[0] in 18..36 && hsv[1] > 140 && hsv[2] > 140) yel++
            if (hsv[0] in 35..70 && hsv[1] > 80 && hsv[2] > 100) grn++
        }
        val yr = yel.toFloat() / px.size
        val gr = grn.toFloat() / px.size
        return when {
            gr >= 0.16f && gr > yr -> Roles.LANDLORD
            yr >= 0.18f && yr > gr -> Roles.PEASANT
            else -> null
        }
    }

    private fun readBadgeNumber(bmp: Bitmap, box: Box, tpl: TemplateSet, lay: Layout): Int? {
        if (box.w <= 0 || box.h <= 0) return null
        val px = readPixels(bmp, box)
        val bin = BooleanArray(px.size) { luma(px[it]) > 195 }
        val (labels, comps) = connectedComponents(bin, box.w, box.h)
        val minH = max(8, lay.px(14))
        val maxH = max(18, lay.px(34))
        val minArea = lay.area(20)
        val maxW = lay.px(26)
        val valid = comps.filter { it.h in minH..maxH && it.area >= minArea && it.w <= maxW }.sortedBy { it.x }
        if (valid.isEmpty() || valid.size > 2) return null
        val sb = StringBuilder()
        for (c in valid) {
            val mask = BooleanArray(c.w * c.h)
            for (y in 0 until c.h) {
                for (x in 0 until c.w) {
                    if (labels[(c.y + y) * box.w + (c.x + x)] == c.label) mask[y * c.w + x] = true
                }
            }
            val (d, _) = tpl.matchBadgeDigit(mask, c.w, c.h)
            if (d == null) return null
            sb.append(d)
        }
        val v = sb.toString().toIntOrNull() ?: return null
        return if (v in 0..20) v else null
    }

    // ------------------------------------------------------------ 点数掩码提取
    private fun extractRankMask(
        px: IntArray,
        w: Int,
        h: Int,
        lay: Layout,
        isPlayed: Boolean = false,
        isTop: Boolean = false,
    ): RankExtract? {
        if (w < 10 || h < 10) return null
        val greenThr = if (isPlayed) 152 else 158
        val ink = BooleanArray(w * h) { ((px[it] shr 8) and 0xFF) < greenThr }
        if (isPlayed || isTop) {
            val rows = min(h, max(2, lay.px(6)))
            for (ry in 0 until rows) {
                var cnt = 0
                val ro = ry * w
                for (x in 0 until w) if (ink[ro + x]) cnt++
                if (cnt.toFloat() / w > 0.48f) {
                    for (x in 0 until w) ink[ro + x] = false
                }
            }
        }
        val (labels, comps) = connectedComponents(ink, w, h)
        val padEdge = max(1, lay.px(if (isPlayed) 5 else 2))
        val minArea = lay.area(if (isPlayed) 16 else 36)
        val minH = max(6, lay.px(if (isPlayed) 11 else 16))
        val maxLineW = max(2, lay.px(if (isPlayed) 6 else 8))
        val maxLineH = (h * 0.65f).toInt()
        val clean = BooleanArray(w * h)
        val valid = ArrayList<Comp>()
        for (c in comps) {
            if (c.area < minArea || c.h < minH) continue
            if ((isTop || isPlayed) && c.w >= (w * 0.72f).toInt() && c.h <= max(6, lay.px(14))) continue
            if (isPlayed && c.y >= (h * 0.58f).toInt()) continue
            if (c.w <= maxLineW && c.h >= maxLineH) continue
            if (c.x <= padEdge || c.x + c.w >= w - padEdge) {
                if (isPlayed && (c.w <= lay.px(5) || (c.w <= lay.px(14) && c.h >= (h * 0.78f).toInt()))) continue
                if (!isPlayed && c.w <= lay.px(10) && c.h >= (h * 0.45f).toInt()) continue
            }
            valid.add(c)
            for (y in c.y until c.y + c.h) {
                for (x in c.x until c.x + c.w) {
                    if (labels[y * w + x] == c.label) clean[y * w + x] = true
                }
            }
        }
        if (valid.isEmpty()) return null

        val red = isRedInk(px, clean)
        if (isTop) {
            val leftCol = valid.filter { it.x < lay.px(34) }.sortedBy { it.y }
            if (leftCol.size >= 2) {
                val lcX1 = leftCol.minOf { it.x }
                val lcX2 = leftCol.maxOf { it.x + it.w }
                val vStack = leftCol[1].y >= leftCol[0].y + leftCol[0].h - max(1, lay.px(3)) &&
                    (lcX2 - lcX1) <= lay.px(28)
                if (vStack) {
                    val jm = BooleanArray(w * h)
                    for (c in leftCol) {
                        for (y in c.y until c.y + c.h) {
                            for (x in c.x until c.x + c.w) if (clean[y * w + x]) jm[y * w + x] = true
                        }
                    }
                    return RankExtract(jm, w, h, isJoker = true, isRed = isRedInk(px, jm))
                }
            }
        } else if (!isPlayed) {
            // 仅看左侧字母列，防止移动端大王卡片右侧小装饰（如感叹号/红心边缘）撑宽 spanW
            val leftCol = valid.filter { it.x < lay.px(42) }.sortedBy { it.y }
            if (leftCol.size >= 2) {
                val lcX1 = leftCol.minOf { it.x }
                val lcX2 = leftCol.maxOf { it.x + it.w }
                val vStack = leftCol[1].y >= leftCol[0].y + leftCol[0].h - max(2, lay.px(4)) &&
                    (lcX2 - lcX1) <= lay.px(28)
                if (vStack) {
                    val jm = BooleanArray(w * h)
                    for (c in leftCol) {
                        for (y in c.y until c.y + c.h) {
                            for (x in c.x until c.x + c.w) if (clean[y * w + x]) jm[y * w + x] = true
                        }
                    }
                    return RankExtract(jm, w, h, isJoker = true, isRed = isRedInk(px, jm))
                }
            }
        }
        return RankExtract(clean, w, h, isJoker = false, isRed = red)
    }

    // ------------------------------------------------------------ 手牌与顶牌
    private fun findHandBounds(bmp: Bitmap, lay: Layout): Box? {
        val hb = lay.handBand
        if (hb.w <= 0 || hb.h <= 0) return null
        val px = readPixels(bmp, hb)
        val minRowWhite = max(30, lay.px(260))
        var firstY = -1
        var lastY = -1
        for (y in 0 until hb.h) {
            var cnt = 0
            val ro = y * hb.w
            for (x in 0 until hb.w) if (isWhite(px[ro + x], 205)) cnt++
            if (cnt > minRowWhite) {
                if (firstY == -1) firstY = y
                lastY = y
            }
        }
        if (firstY == -1 || (lastY - firstY + 1) < lay.px(120)) return null
        val subY1 = (lastY + 1 - lay.px(52)).coerceAtLeast(0)
        val subY2 = (lastY + 1 - lay.px(18)).coerceIn(subY1 + 1, hb.h)
        var firstX = -1
        var lastX = -1
        for (x in 0 until hb.w) {
            var cnt = 0
            for (y in subY1 until subY2) if (isWhite(px[y * hb.w + x], 205)) cnt++
            if (cnt.toFloat() / (subY2 - subY1) > 0.45f) {
                if (firstX == -1) firstX = x
                lastX = x
            }
        }
        if (firstX == -1 || (lastX - firstX + 1) < lay.px(40)) return null
        return Box(hb.x1 + firstX, hb.y1 + firstY, hb.x1 + lastX + 1, hb.y1 + lastY + 1)
    }

    private fun findHandSeams(bmp: Bitmap, bounds: Box, lay: Layout): List<Int> {
        val y1 = (bounds.y1 + lay.px(4)).coerceIn(0, lay.h)
        val y2 = (bounds.y2 - lay.px(4)).coerceIn(y1 + 1, lay.h)
        val bw = bounds.w
        val bh = y2 - y1
        if (bw <= 0 || bh <= 0) return emptyList()
        val px = IntArray(bw * bh)
        bmp.getPixels(px, 0, bw, bounds.x1, y1, bw, bh)
        val score = FloatArray(bw) { x ->
            var d = 0
            for (y in 0 until bh) if (luma(px[y * bw + x]) < 218) d++
            d.toFloat() / bh
        }
        val raw = ArrayList<Int>()
        val maxSeamW = max(4, lay.px(9))
        var i = 0
        while (i < bw) {
            if (score[i] > 0.72f) {
                var j = i
                var best = i
                while (j < bw && score[j] > 0.52f) {
                    if (score[j] > score[best]) best = j
                    j++
                }
                if (j - i <= maxSeamW) raw.add(bounds.x1 + best)
                i = j
            } else {
                i++
            }
        }
        val minGap = max(14, lay.px(32))
        if (raw.isEmpty() || raw.first() - bounds.x1 > minGap) raw.add(0, bounds.x1)
        if (bounds.x2 - raw.last() > minGap) raw.add(bounds.x2)
        val cleaned = ArrayList<Int>()
        cleaned.add(raw[0])
        for (k in 1 until raw.size) {
            if (raw[k] - cleaned.last() >= minGap) cleaned.add(raw[k])
        }
        return cleaned
    }

    private fun readMyHand(bmp: Bitmap, tpl: TemplateSet, lay: Layout): Triple<List<Rank>, Int, Int> {
        val bounds = findHandBounds(bmp, lay) ?: return Triple(emptyList(), 0, 0)
        val seams = findHandSeams(bmp, bounds, lay)
        if (seams.size < 2) return Triple(emptyList(), 0, 0)
        val out = ArrayList<Rank>()
        var unrec = 0
        val count = seams.size - 1
        // 移动端 17 张牌步进约 75px，略大于 PC 等比值，放宽点数裁剪上限避免切到 "10" 或宽字
        val maxRankW = lay.px(92)
        for (i in 0 until count) {
            val x1 = (seams[i] + lay.px(2)).coerceIn(0, lay.w)
            val x2 = min(seams[i + 1] - lay.px(1), seams[i] + maxRankW).coerceIn(x1, lay.w)
            val sl = Box(x1, lay.handRankY1, x2, lay.handRankY2)
            if (sl.w <= 4 || sl.h <= 4) { unrec++; continue }
            val ext = extractRankMask(readPixels(bmp, sl), sl.w, sl.h, lay)
            if (ext == null) { unrec++; continue }
            if (ext.isJoker) {
                out.add(if (ext.isRed) Rank.BIG_JOKER else Rank.SMALL_JOKER)
                continue
            }
            val (r, _) = tpl.matchRank(ext.bin, ext.w, ext.h, preferPlayed = false, minScore = 0.62)
            if (r == null) unrec++ else out.add(r)
        }
        return Triple(out, count, unrec)
    }

    private fun topCardsRevealed(bmp: Bitmap, lay: Layout): Boolean {
        var hits = 0
        for (box in lay.topCardBoxes) {
            if (box.w <= 0 || box.h <= 0) continue
            val px = readPixels(bmp, box)
            var w = 0
            for (c in px) if (isWhite(c, 210)) w++
            if (w.toFloat() / px.size > 0.35f) hits++
        }
        return hits == 3
    }

    private fun readTopCards(bmp: Bitmap, tpl: TemplateSet, lay: Layout): List<Rank> {
        if (!topCardsRevealed(bmp, lay)) return emptyList()
        val out = ArrayList<Rank>(3)
        for (box in lay.topCardBoxes) {
            val sub = Box(
                box.x1 + lay.px(4), box.y1 + lay.px(4),
                box.x1 + lay.px(66), box.y1 + lay.px(63),
            ).clamp(lay.w, lay.h)
            if (sub.w <= 4 || sub.h <= 4) continue
            val ext = extractRankMask(readPixels(bmp, sub), sub.w, sub.h, lay, isTop = true) ?: continue
            if (ext.isJoker) {
                out.add(if (ext.isRed) Rank.BIG_JOKER else Rank.SMALL_JOKER)
                continue
            }
            val (r, _) = tpl.matchRank(ext.bin, ext.w, ext.h, preferPlayed = false, minScore = 0.58)
            if (r != null) out.add(r)
        }
        return out
    }

    // ------------------------------------------------------------ 中央出牌与王炸
    private fun findPlayedBlob(bmp: Bitmap, region: Box, lay: Layout): Box? {
        if (region.w <= 0 || region.h <= 0) return null
        val px = readPixels(bmp, region)
        val raw = BooleanArray(px.size) { isWhite(px[it], 180) }
        // 标准闭运算 MORPH_CLOSE（先膨胀后腐蚀），保持外框 x1/y1/x2/y2 精确不外扩，
        // 避免把卡片左/上侧的深色桌面背景切进第 0 张牌的点数掩码。
        val r = max(1, lay.px(4))
        val rw = region.w
        val rh = region.h
        // 分离式膨胀（横 + 纵）
        val dTmp = BooleanArray(px.size)
        for (y in 0 until rh) {
            val ro = y * rw
            for (x in 0 until rw) {
                val x0 = max(0, x - r)
                val x1 = min(rw - 1, x + r)
                var hit = false
                for (nx in x0..x1) if (raw[ro + nx]) { hit = true; break }
                dTmp[ro + x] = hit
            }
        }
        val dilated = BooleanArray(px.size)
        for (y in 0 until rh) {
            val y0 = max(0, y - r)
            val y1 = min(rh - 1, y + r)
            val ro = y * rw
            for (x in 0 until rw) {
                var hit = false
                for (ny in y0..y1) if (dTmp[ny * rw + x]) { hit = true; break }
                dilated[ro + x] = hit
            }
        }
        // 分离式腐蚀（横 + 纵）
        val eTmp = BooleanArray(px.size)
        for (y in 0 until rh) {
            val ro = y * rw
            for (x in 0 until rw) {
                val x0 = max(0, x - r)
                val x1 = min(rw - 1, x + r)
                var all = true
                for (nx in x0..x1) if (!dilated[ro + nx]) { all = false; break }
                eTmp[ro + x] = all
            }
        }
        val closed = BooleanArray(px.size)
        for (y in 0 until rh) {
            val y0 = max(0, y - r)
            val y1 = min(rh - 1, y + r)
            val ro = y * rw
            for (x in 0 until rw) {
                var all = true
                for (ny in y0..y1) if (!eTmp[ny * rw + x]) { all = false; break }
                closed[ro + x] = all
            }
        }
        val (_, comps) = connectedComponents(closed, rw, rh)
        val minArea = lay.area(3500)
        val minH = lay.px(70)
        val best = comps.filter { it.area > minArea && it.h > minH }.maxByOrNull { it.area } ?: return null
        return Box(region.x1 + best.x, region.y1 + best.y, region.x1 + best.x + best.w, region.y1 + best.y + best.h)
            .clamp(lay.w, lay.h)
    }

    private fun slicePlayedCards(bmp: Bitmap, blob: Box, lay: Layout): List<Box> {
        val y1 = blob.y1
        val y2 = min(blob.y2, blob.y1 + max(20, lay.px(40)))
        if (blob.w < lay.px(145)) {
            return listOf(Box(blob.x1 + lay.px(2), y1, min(blob.x2 - lay.px(2), blob.x1 + lay.px(58)), y2).clamp(lay.w, lay.h))
        }
        val fy1 = (blob.y1 + lay.px(12)).coerceIn(0, lay.h)
        val fy2 = (blob.y2 - lay.px(10)).coerceIn(fy1 + 1, lay.h)
        val bh = fy2 - fy1
        val bw = blob.w
        val px = IntArray(bw * bh)
        bmp.getPixels(px, 0, bw, blob.x1, fy1, bw, bh)
        val score = FloatArray(bw) { x ->
            var d = 0
            for (y in 0 until bh) if (luma(px[y * bw + x]) < 210) d++
            d.toFloat() / bh
        }
        val leftMargin = lay.px(12)
        val endLimit = max(leftMargin, bw - lay.px(65))
        val raw = ArrayList<Pair<Int, Float>>()
        var i = leftMargin
        while (i < endLimit) {
            if (score[i] > 0.50f) {
                var j = i
                var peak = i
                while (j < endLimit && score[j] > 0.46f) {
                    if (score[j] > score[peak]) peak = j
                    j++
                }
                raw.add(peak to score[peak])
                i = j
            } else {
                i++
            }
        }
        val minStep = max(18, lay.px(36))
        val clean = ArrayList<Pair<Int, Float>>()
        for (item in raw) {
            if (clean.isEmpty() || item.first - clean.last().first >= minStep) {
                clean.add(item)
            } else if (item.second > clean.last().second) {
                clean[clean.lastIndex] = item
            }
        }
        val half = max(1, lay.px(1))
        val boxes = ArrayList<Box>()
        var curX = blob.x1 + lay.px(2)
        for ((peak, _) in clean) {
            val cx2 = blob.x1 + peak - half
            if (cx2 - curX >= lay.px(18)) boxes.add(Box(curX, y1, cx2, y2).clamp(lay.w, lay.h))
            curX = blob.x1 + peak + half + 1
        }
        val lastX2 = min(blob.x2 - lay.px(2), curX + lay.px(56))
        if (lastX2 - curX >= lay.px(18)) boxes.add(Box(curX, y1, lastX2, y2).clamp(lay.w, lay.h))
        return boxes
    }

    private fun detectPlayedJoker(bmp: Bitmap, blob: Box, x1: Int, x2: Int, lay: Layout): Pair<Boolean, Boolean> {
        val box = Box(x1, blob.y1 + lay.px(2), x2, blob.y2 - lay.px(4)).clamp(lay.w, lay.h)
        if (box.w <= 4 || box.h <= 10) return false to false
        val px = readPixels(bmp, box)
        val mk = BooleanArray(px.size) { ((px[it] shr 8) and 0xFF) < 152 }
        for (ry in 0 until min(box.h, max(2, lay.px(5)))) {
            var cnt = 0
            val ro = ry * box.w
            for (x in 0 until box.w) if (mk[ro + x]) cnt++
            if (cnt.toFloat() / box.w > 0.55f) for (x in 0 until box.w) mk[ro + x] = false
        }
        val (labels, comps) = connectedComponents(mk, box.w, box.h)
        val minLh = max(7, lay.px(12))
        val maxLh = max(16, lay.px(26))
        val maxLw = max(16, lay.px(26))
        val minArea = lay.area(28)
        val colLimit = max(18, lay.px(32))
        val letters = comps.filter {
            it.area >= minArea && it.x < colLimit &&
                it.h in minLh..maxLh && it.w <= maxLw &&
                !(it.x <= lay.px(3) && it.w <= lay.px(8) && it.h >= (box.h * 0.4f).toInt())
        }.sortedBy { it.y }
        if (letters.size < 4) return false to false
        val chain = ArrayList<Comp>()
        chain.add(letters[0])
        for (k in 1 until letters.size) {
            val c = letters[k]
            val p = chain.last()
            if (c.y >= p.y + p.h - max(2, lay.px(3)) &&
                abs((c.x + c.w / 2f) - (p.x + p.w / 2f)) <= max(6, lay.px(10))
            ) {
                chain.add(c)
            }
        }
        if (chain.size < 4) return false to false
        val spanH = (chain.last().y + chain.last().h) - chain.first().y
        if (spanH < (box.h * 0.65f).toInt()) return false to false
        val jmask = BooleanArray(px.size)
        for (c in chain) {
            for (y in c.y until c.y + c.h) {
                for (x in c.x until c.x + c.w) if (labels[y * box.w + x] == c.label) jmask[y * box.w + x] = true
            }
        }
        return true to isRedInk(px, jmask)
    }

    private fun extractDoubleRowBoxes(bmp: Bitmap, blob: Box, lay: Layout): Pair<List<Box>, List<Box>>? {
        val r2y1 = blob.y2 - lay.px(119)
        if (r2y1 <= blob.y1 + lay.px(24)) return null
        // 1) 从完全低于第一行的底带定位第二行左右边界
        val botY1 = max(blob.y1, blob.y2 - lay.px(22))
        val botY2 = max(botY1 + 1, blob.y2 - lay.px(6))
        val botBox = Box(blob.x1, botY1, blob.x2, botY2).clamp(lay.w, lay.h)
        if (botBox.w <= 0 || botBox.h <= 0) return null
        val botPx = readPixels(bmp, botBox)
        var r2MinX = -1
        var r2MaxX = -1
        for (x in 0 until botBox.w) {
            var wc = 0
            for (y in 0 until botBox.h) if (isWhite(botPx[y * botBox.w + x], 180)) wc++
            if (wc.toFloat() / botBox.h > 0.50f) {
                if (r2MinX < 0) r2MinX = x
                r2MaxX = x
            }
        }
        if (r2MinX < 0 || r2MaxX - r2MinX + 1 < lay.px(60)) return null
        val r2Blob = Box(blob.x1 + r2MinX, r2y1, blob.x1 + r2MaxX + 1, blob.y2).clamp(lay.w, lay.h)

        // 2) 在第一行自身白底区间内定位左/右边界与竖直卡缝（避开第二行错位接缝与透视暗边）
        val r1Sy1 = (blob.y1 + lay.px(6)).coerceIn(0, lay.h)
        val r1Sy2 = max(r1Sy1 + 1, r2y1 - lay.px(3)).coerceIn(r1Sy1 + 1, lay.h)
        val r1BandBox = Box(blob.x1, r1Sy1, blob.x2, r1Sy2).clamp(lay.w, lay.h)
        if (r1BandBox.w <= 0 || r1BandBox.h <= 0) return null
        val r1Px = readPixels(bmp, r1BandBox)
        var r1MinX = -1
        var r1MaxX = -1
        for (x in 0 until r1BandBox.w) {
            var wc = 0
            for (y in 0 until r1BandBox.h) if (isWhite(r1Px[y * r1BandBox.w + x], 180)) wc++
            if (wc.toFloat() / r1BandBox.h > 0.35f) {
                if (r1MinX < 0) r1MinX = x
                r1MaxX = x
            }
        }
        if (r1MinX < 0 || r1MaxX - r1MinX + 1 < lay.px(60)) return null
        val r1X1 = max(blob.x1, blob.x1 + r1MinX - lay.px(3))
        val r1X2 = min(blob.x2, blob.x1 + r1MaxX + 1)
        val r1W = r1X2 - r1X1
        if (r1W <= lay.px(40)) return null

        val r1Off = r1X1 - blob.x1
        val score = FloatArray(r1W) { x ->
            var d = 0
            val sx = r1Off + x
            for (y in 0 until r1BandBox.h) if (luma(r1Px[y * r1BandBox.w + sx]) < 215) d++
            d.toFloat() / r1BandBox.h
        }
        val leftMargin = lay.px(12)
        val endLimit = max(leftMargin, r1W - lay.px(65))
        val raw = ArrayList<Pair<Int, Float>>()
        var i = leftMargin
        while (i < endLimit) {
            if (score[i] > 0.72f) {
                var j = i
                var peak = i
                while (j < endLimit && score[j] > 0.65f) {
                    if (score[j] > score[peak]) peak = j
                    j++
                }
                raw.add(peak to score[peak])
                i = j
            } else {
                i++
            }
        }
        val minStep = max(18, lay.px(36))
        val clean = ArrayList<Pair<Int, Float>>()
        for (item in raw) {
            if (clean.isEmpty() || item.first - clean.last().first >= minStep) {
                clean.add(item)
            } else if (item.second > clean.last().second) {
                clean[clean.lastIndex] = item
            }
        }
        val half = max(1, lay.px(1))
        val r1Y2 = min(blob.y2, blob.y1 + max(20, lay.px(44)))
        val r1Boxes = ArrayList<Box>()
        var curX = r1X1
        for ((peak, _) in clean) {
            val cx2 = r1X1 + peak - half
            if (cx2 - curX >= lay.px(18)) r1Boxes.add(Box(curX, blob.y1, cx2, r1Y2).clamp(lay.w, lay.h))
            curX = r1X1 + peak + half + 1
        }
        val lastX2 = min(r1X2 - lay.px(2), curX + lay.px(56))
        if (lastX2 - curX >= lay.px(18)) r1Boxes.add(Box(curX, blob.y1, lastX2, r1Y2).clamp(lay.w, lay.h))

        val r2Boxes = slicePlayedCards(bmp, r2Blob, lay)
        return r1Boxes to r2Boxes
    }

    private fun readPlayedSide(bmp: Bitmap, region: Box, tpl: TemplateSet, lay: Layout): Triple<List<Rank>, Int, Int> {
        val blob = findPlayedBlob(bmp, region, lay) ?: return Triple(emptyList(), 0, 0)
        val isDouble = blob.h >= lay.px(142)
        // 过滤半空飞行的牌面（单行落桌 y1≈493..498, y2≈613；双行落桌 y1≈467, y2≈635 @1440p）
        if (isDouble) {
            if (blob.y1 < lay.px(448) || blob.y2 < lay.px(612)) return Triple(emptyList(), 0, 0)
        } else {
            if (blob.y1 < lay.px(486) || blob.y2 < lay.px(602)) return Triple(emptyList(), 0, 0)
        }

        fun matchBoxes(boxes: List<Box>, allowJoker: Boolean): Pair<List<Rank>, Int> {
            val out = ArrayList<Rank>()
            var unrec = 0
            for (sl in boxes) {
                if (sl.w <= 4 || sl.h <= 4) continue
                if (allowJoker) {
                    val (isJ, isRed) = detectPlayedJoker(bmp, blob, sl.x1, sl.x2, lay)
                    if (isJ) {
                        out.add(if (isRed) Rank.BIG_JOKER else Rank.SMALL_JOKER)
                        continue
                    }
                }
                val ext = extractRankMask(readPixels(bmp, sl), sl.w, sl.h, lay, isPlayed = true) ?: continue
                if (ext.isJoker) {
                    out.add(if (ext.isRed) Rank.BIG_JOKER else Rank.SMALL_JOKER)
                    continue
                }
                val (r, _) = tpl.matchRank(ext.bin, ext.w, ext.h, preferPlayed = true, minScore = 0.58)
                if (r == null) unrec++ else out.add(r)
            }
            return out to unrec
        }

        if (isDouble) {
            val split = extractDoubleRowBoxes(bmp, blob, lay)
            if (split != null) {
                val (r1Ranks, r1Unrec) = matchBoxes(split.first, allowJoker = false)
                val (r2Ranks, r2Unrec) = matchBoxes(split.second, allowJoker = false)
                val all = r1Ranks + r2Ranks
                val unrec = r1Unrec + r2Unrec
                return Triple(all, all.size + unrec, unrec)
            }
        }

        val (out, unrec) = matchBoxes(slicePlayedCards(bmp, blob, lay), allowJoker = true)
        return Triple(out, out.size + unrec, unrec)
    }

    private fun matchPass(bmp: Bitmap, box: Box, tpl: TemplateSet, lay: Layout): Boolean {
        if (box.w <= 0 || box.h <= 0) return false
        val px = readPixels(bmp, box)
        val gray = IntArray(px.size) { luma(px[it]) }
        return tpl.matchPassText(gray, box.w, box.h, lay.scale)
    }

    // ------------------------------------------------------------ 整帧解析
    fun analyzeFrame(bmp: Bitmap, tpl: TemplateSet, lay: Layout): FrameObservation {
        fun emptyObs(ph: String) = FrameObservation(
            phase = ph,
            roles = mapOf("left" to null, "right" to null, "bottom" to null),
            badges = mapOf("left" to null, "right" to null, "bottom" to null),
            myHand = emptyList(), topCards = emptyList(),
            leftPlayed = emptyList(), rightPlayed = emptyList(),
            leftPlayedRawCount = 0, rightPlayedRawCount = 0,
            handSeamCount = 0, handUnrecognized = 0, leftUnrecognized = 0, rightUnrecognized = 0,
        )

        if (looksLikeSettlement(bmp, lay)) return emptyObs(Phases.SETTLEMENT)
        if (looksLikeMatching(bmp, lay)) return emptyObs(Phases.MATCHING)
        if (looksLikeLobby(bmp, lay)) return emptyObs(Phases.LOBBY)
        if (looksLikeReady(bmp, lay)) return emptyObs(Phases.READY)
        if (looksLikeRoom(bmp, lay)) return emptyObs(Phases.ROOM)

        val roles = mapOf(
            "left" to detectRole(bmp, lay.roleLeft),
            "right" to detectRole(bmp, lay.roleRight),
            "bottom" to detectRole(bmp, lay.roleBottom),
        )
        val (hand, seamCnt, handUnrec) = readMyHand(bmp, tpl, lay)
        val revealed = topCardsRevealed(bmp, lay)
        val landlordCnt = roles.values.count { it == Roles.LANDLORD }
        val hasAllRoles = roles["left"] != null && roles["right"] != null && roles["bottom"] != null
        val phase = when {
            revealed || (hasAllRoles && landlordCnt == 1) -> Phases.PLAYING
            seamCnt >= 14 -> Phases.CALLING
            else -> Phases.UNKNOWN
        }
        val badges = if (phase != Phases.UNKNOWN) mapOf(
            "left" to readBadgeNumber(bmp, lay.badgeLeft, tpl, lay),
            "right" to readBadgeNumber(bmp, lay.badgeRight, tpl, lay),
            "bottom" to readBadgeNumber(bmp, lay.badgeBottom, tpl, lay),
        ) else mapOf("left" to null, "right" to null, "bottom" to null)

        val top = if (phase == Phases.PLAYING) readTopCards(bmp, tpl, lay) else emptyList()
        val (lp, lpRaw, lpUnrec) = if (phase == Phases.PLAYING) readPlayedSide(bmp, lay.playedLeft, tpl, lay) else Triple(emptyList(), 0, 0)
        val (rp, rpRaw, rpUnrec) = if (phase == Phases.PLAYING) readPlayedSide(bmp, lay.playedRight, tpl, lay) else Triple(emptyList(), 0, 0)
        val lPass = phase == Phases.PLAYING && lp.isEmpty() && lpRaw == 0 && matchPass(bmp, lay.passLeft, tpl, lay)
        val rPass = phase == Phases.PLAYING && rp.isEmpty() && rpRaw == 0 && matchPass(bmp, lay.passRight, tpl, lay)

        return FrameObservation(
            phase = phase,
            roles = roles,
            badges = badges,
            myHand = hand,
            topCards = top,
            leftPlayed = lp,
            rightPlayed = rp,
            leftPlayedRawCount = lpRaw,
            rightPlayedRawCount = rpRaw,
            handSeamCount = seamCnt,
            handUnrecognized = handUnrec,
            leftUnrecognized = lpUnrec,
            rightUnrecognized = rpUnrec,
            leftPassed = lPass,
            rightPassed = rPass,
        )
    }
}
