package com.rvc.android.tts

import kotlin.math.ln

/**
 * 中文 G2P：规整 -> 分词 -> 拼音 -> 变调 -> 音素 + word2ph。
 *
 * 算法逐条对齐 GPT-SoVITS 的 text/chinese2.py 与 text/tone_sandhi.py，输出供 [GsvTtsEngine] 使用。
 */
class GsvG2P(private val lex: GsvLexicon) {

    data class Result(
        val normalized: String,
        val symbols: List<String>,
        val word2ph: List<Int>,
    )

    private val logTotal: Double = if (lex.totalFrequency > 0) ln(lex.totalFrequency.toDouble()) else 0.0

    fun g2p(text: String): Result {
        val normalized = normalize(text)
        val pinyins = ArrayList<String>(normalized.length)
        val isPunct = ArrayList<Boolean>(normalized.length)

        var i = 0
        val n = normalized.length
        while (i < n) {
            val ch = normalized[i]
            if (ch.toString() in PUNCTUATION) {
                pinyins.add(ch.toString())
                isPunct.add(true)
                i++
                continue
            }
            if (!isHan(ch)) {
                i++
                continue
            }
            val start = i
            while (i < n && isHan(normalized[i])) i++
            for (seg in segment(normalized.substring(start, i))) {
                val pys = pinyinForWord(seg).toMutableList()
                val tag = lex.tags[seg] ?: "x"
                applyBuWord(seg, pys)
                applyYiWord(seg, pys)
                applyNeuralWord(seg, tag, pys)
                applyThreeWord(pys)
                for (p in pys) {
                    pinyins.add(p)
                    isPunct.add(false)
                }
            }
        }

        val symbols = ArrayList<String>(pinyins.size * 2)
        val word2ph = ArrayList<Int>(pinyins.size)
        for (idx in pinyins.indices) {
            if (isPunct[idx]) {
                symbols.add(pinyins[idx])
                word2ph.add(1)
                continue
            }
            val phones = pinyinToSymbols(pinyins[idx]) ?: continue
            symbols.addAll(phones)
            word2ph.add(phones.size)
        }
        return Result(normalized, symbols, word2ph)
    }

    // ------------------------------------------------------------------ 规整

    private fun normalize(text: String): String {
        var t = text.replace("嗯", "恩").replace("呣", "母")
        for ((k, v) in REP_MAP) t = t.replace(k, v)
        val out = StringBuilder(t.length)
        for (raw in t) {
            val ch = lex.traditional[raw.toString()] ?: raw.toString()
            if (isHan(ch.first()) || ch.toString() in PUNCTUATION) out.append(ch)
        }
        return out.toString()
    }

    private fun isHan(ch: Char): Boolean = ch in '\u4e00'..'\u9fa5'

    // ------------------------------------------------------------------ 分词

    /** 最大概率分词：score = ln(freq) - ln(total)，从右往左 DP。 */
    private fun segment(text: String): List<String> {
        val n = text.length
        if (n == 0) return emptyList()
        val scores = DoubleArray(n + 1) { Double.NEGATIVE_INFINITY }
        val lengths = IntArray(n)
        scores[n] = 0.0
        for (start in n - 1 downTo 0) {
            val maxLen = minOf(GsvLexicon.maxWordLength, n - start)
            for (len in 1..maxLen) {
                val freq = lex.words[text.substring(start, start + len)] ?: continue
                if (freq <= 0) continue
                val next = scores[start + len]
                if (next == Double.NEGATIVE_INFINITY) continue
                val score = ln(freq.toDouble()) - logTotal + next
                if (score > scores[start]) {
                    scores[start] = score
                    lengths[start] = len
                }
            }
            if (lengths[start] == 0) {
                lengths[start] = 1
                scores[start] = -logTotal + scores[start + 1]
            }
        }
        val out = ArrayList<String>(n)
        var i = 0
        while (i < n) {
            val step = maxOf(1, lengths[i])
            out.add(text.substring(i, i + step))
            i += step
        }
        return out
    }

    // ------------------------------------------------------------------ 拼音

    private fun pinyinForWord(word: String): List<String> {
        lex.polyphonic[word]?.let { return it }
        if (word.length == 1) return listOf(lex.singlePinyin[word] ?: "")
        return word.map { lex.singlePinyin[it.toString()] ?: "" }
    }

    private fun pinyinToSymbols(pinyin: String): List<String>? {
        if (pinyin.isEmpty()) return null
        val tone = toneOf(pinyin)
        val base = pinyin.trimEnd { it in '0'..'5' }
        val mapping = lex.opencpop[base] ?: return null
        val parts = mapping.split(' ')
        if (parts.size != 2) return null
        return listOf(parts[0], parts[1] + tone)
    }

    private fun toneOf(pinyin: String): Int {
        for (idx in pinyin.length - 1 downTo 0) {
            val c = pinyin[idx]
            if (c in '0'..'9') return c - '0'
        }
        return 0
    }

    private fun changeTone(pinyin: String, tone: Int): String =
        pinyin.trimEnd { it in '0'..'5' } + tone

    // ------------------------------------------------------------------ 变调

    private fun applyBuWord(word: String, pys: MutableList<String>) {
        if (word.contains('不') && word.length == 3 && word[1] == '不') {
            pys[1] = changeTone(pys[1], 5)
            return
        }
        val limit = minOf(word.length, pys.size - 1)
        for (i in 0 until limit) {
            if (word[i] == '不' && toneOf(pys[i + 1]) == 4) pys[i] = changeTone(pys[i], 2)
        }
    }

    private fun applyYiWord(word: String, pys: MutableList<String>) {
        if (!word.contains('一')) return
        val idx = word.indexOf('一')
        if (idx >= pys.size) return
        val rest = word.replace("一", "")
        if (rest.isNotEmpty() && rest.all { it in NUMBER_CHARS }) return
        if (word.length == 3 && word[0] == word[2]) {
            pys[idx] = changeTone(pys[idx], 5)
            return
        }
        if (word.startsWith("第一") && idx + 1 < pys.size) {
            pys[idx] = changeTone(pys[idx], 1)
            return
        }
        if (idx + 1 < pys.size && word[idx + 1].toString() !in PUNCTUATION) {
            pys[idx] = changeTone(pys[idx], if (toneOf(pys[idx + 1]) == 4) 2 else 4)
        }
    }

    private fun applyNeuralWord(word: String, pos: String, pys: MutableList<String>) {
        val limit = minOf(word.length, pys.size)
        for (i in 1 until limit) {
            if (word[i] == word[i - 1] && pos.isNotEmpty() && pos[0] in "nva") {
                pys[i] = changeTone(pys[i], 5)
            }
        }
        if (word.isEmpty()) return
        val last = word.length - 1
        val tail = word[last]
        when {
            tail in PARTICLES || tail in DE_CHARS -> pys[last] = changeTone(pys[last], 5)
            word.length == 1 && tail in LE_ZHE_GUO && pos in setOf("ul", "uz", "ug") -> pys[last] = changeTone(pys[last], 5)
            word.length > 1 && tail in MEN_ZI && pos in setOf("r", "n") -> pys[last] = changeTone(pys[last], 5)
            word.length > 1 && tail in SHANG_XIA_LI && pos in setOf("s", "l", "f") -> pys[last] = changeTone(pys[last], 5)
            word.length > 1 && tail in LAI_QU && word[word.length - 2] in LAI_QU_PRECEDED -> pys[last] = changeTone(pys[last], 5)
            else -> {
                val gi = word.indexOf('个')
                if (gi > 0 && gi < pys.size && (word[gi - 1].isDigit() || word[gi - 1] in GE_PRECEDED)) {
                    pys[gi] = changeTone(pys[gi], 5)
                }
            }
        }
    }

    private fun applyThreeWord(pys: MutableList<String>) {
        when (pys.size) {
            2 -> if (toneOf(pys[0]) == 3 && toneOf(pys[1]) == 3) pys[0] = changeTone(pys[0], 2)
            3 -> {
                if (toneOf(pys[0]) == 3 && toneOf(pys[1]) == 3) pys[0] = changeTone(pys[0], 2)
                if (toneOf(pys[1]) == 3 && toneOf(pys[2]) == 3) pys[1] = changeTone(pys[1], 2)
            }
            4 -> for (s in intArrayOf(0, 2)) {
                if (toneOf(pys[s]) == 3 && toneOf(pys[s + 1]) == 3) pys[s] = changeTone(pys[s], 2)
            }
        }
    }

    private companion object {
        val REP_MAP = mapOf(
            "：" to ",", "；" to ",", "，" to ",", "。" to ".", "！" to "!", "？" to "?",
            "\n" to ".", "·" to ",", "、" to ",", "..." to "…", "$" to ".", "/" to ",",
            "—" to "-", "~" to "…", "～" to "…",
        )
        val PUNCTUATION = setOf("!", "?", ",", "…", "-", ".", "'")
        const val PARTICLES = "吧呢哈啊呐噻嘛吖嗨哦哒额滴哩哟喽啰耶喔诶"
        const val DE_CHARS = "的地得"
        const val LE_ZHE_GUO = "了着过"
        const val MEN_ZI = "们子"
        const val SHANG_XIA_LI = "上下里"
        const val LAI_QU_PRECEDED = "上下进出回过起开"
        const val LAI_QU = "来去"
        const val GE_PRECEDED = "几有两半多各整每做是"
        const val NUMBER_CHARS = "零〇二三四五六七八九十百千万亿"
    }
}
