package com.rvc.android.tts

import org.json.JSONObject
import java.text.Normalizer

/**
 * RoBERTa-wwm-ext-large 的 WordPiece 分词器。
 *
 * ## 为什么自己写
 *
 * 需要的只是「中文句子 → token id 序列」这一条路径。HuggingFace 的
 * tokenizers 是 Rust 编译的 aarch64 .so（约 8MB），为一段 30 行的分词逻辑
 * 引入它不划算；而 BERT 的 WordPiece 规则本身足够简单：
 *
 *  1. BertNormalizer：clean_text（去控制字符、空白归一）、handle_chinese_chars
 *     （汉字两侧加空格）、lowercase、strip_accents
 *  2. BertPreTokenizer：按空白与标点切
 *  3. WordPiece：贪心最长匹配，未命中时用 `##` 前缀继续
 *  4. 加 [CLS] / [SEP]
 *
 * 中文字符在 vocab 里基本都是单字，所以第 3 步对中文几乎不触发 —— 这也是
 * 为什么中文 BERT 的分词结果就是「一字一 token」。
 */
class GsvTokenizer private constructor(
    private val vocab: Map<String, Int>,
    private val maxCharsPerWord: Int = 100,
) {

    companion object {
        const val CLS_ID = 101
        const val SEP_ID = 102
        const val PAD_ID = 0
        const val UNK_ID = 100

        /** 从 assets 读 tokenizer.json（首次调用会解析 ~269KB 的 JSON）。 */
        fun fromAsset(context: android.content.Context, assetPath: String): GsvTokenizer {
            val json = context.assets.open(assetPath).bufferedReader().use { it.readText() }
            return fromJson(json)
        }

        fun fromJson(json: String): GsvTokenizer {
            val root = JSONObject(json)
            val model = root.getJSONObject("model")
            val v = model.getJSONObject("vocab")
            val map = HashMap<String, Int>(v.length() * 2)
            val keys = v.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                map[k] = v.getInt(k)
            }
            return GsvTokenizer(map)
        }
    }

    /** 分词结果：ids 已含 [CLS]/[SEP]。 */
    data class Encoded(val ids: IntArray, val tokens: List<String>)

    fun encode(text: String): Encoded {
        val normalized = normalize(text)
        val pieces = ArrayList<String>()
        for (word in preTokenize(normalized)) {
            pieces.addAll(wordPiece(word))
        }
        val tokens = ArrayList<String>(pieces.size + 2)
        tokens.add("[CLS]")
        tokens.addAll(pieces)
        tokens.add("[SEP]")
        val ids = IntArray(tokens.size) { vocab[tokens[it]] ?: UNK_ID }
        return Encoded(ids, tokens)
    }

    /** 只要 id（BERT 输入用）。 */
    fun encodeIds(text: String): IntArray = encode(text).ids

    // ==================== BertNormalizer ====================

    private fun normalize(text: String): String {
        val sb = StringBuilder(text.length + 8)
        for (ch in text) {
            when {
                // clean_text：去掉控制字符（保留 \t \n \r）
                ch.code == 0 || ch.code == 0xFFFD -> continue
                ch.code < 32 && ch != '\t' && ch != '\n' && ch != '\r' -> continue
                // handle_chinese_chars：汉字两侧补空格
                isChinese(ch) -> { sb.append(' ').append(ch).append(' ') }
                // 其它空白统一成空格
                ch.isWhitespace() -> sb.append(' ')
                else -> sb.append(ch)
            }
        }
        // lowercase + strip_accents（中文场景 strip_accents 基本无操作，
        // 但英文里 café → cafe 需要它）
        var s = sb.toString().lowercase()
        if (s.any { it.code > 127 && !isChinese(it) }) {
            s = Normalizer.normalize(s, Normalizer.Form.NFD)
                .filter { Character.getType(it) != Character.NON_SPACING_MARK.toInt() }
        }
        return s
    }

    /** BERT 的「中文」判定：CJK 统一表意文字 + 扩展 A + 兼容区。 */
    private fun isChinese(ch: Char): Boolean {
        val c = ch.code
        return (c in 0x4E00..0x9FFF) ||
            (c in 0x3400..0x4DBF) ||
            (c in 0x20000..0x2A6DF) ||
            (c in 0xF900..0xFAFF) ||
            (c in 0x2F800..0x2FA1F)
    }

    // ==================== BertPreTokenizer ====================

    /**
     * 按空白与标点切。
     *
     * BERT 的规则是「标点自身成一个 token」，所以这里遇到标点就切断，
     * 并把标点作为独立片段输出。
     */
    private fun preTokenize(text: String): List<String> {
        val out = ArrayList<String>()
        val cur = StringBuilder()
        for (ch in text) {
            when {
                ch == ' ' -> {
                    if (cur.isNotEmpty()) { out.add(cur.toString()); cur.setLength(0) }
                }
                isPunctuation(ch) -> {
                    if (cur.isNotEmpty()) { out.add(cur.toString()); cur.setLength(0) }
                    out.add(ch.toString())
                }
                else -> cur.append(ch)
            }
        }
        if (cur.isNotEmpty()) out.add(cur.toString())
        return out
    }

    private fun isPunctuation(ch: Char): Boolean {
        // 与 Rust tokenizers 的 is_punctuation 对齐：
        // ASCII 标点 + Unicode P* 类别
        if (ch.code in 33..47 || ch.code in 58..64 ||
            ch.code in 91..96 || ch.code in 123..126
        ) return true
        return when (Character.getType(ch)) {
            Character.CONNECTOR_PUNCTUATION.toInt(),
            Character.DASH_PUNCTUATION.toInt(),
            Character.START_PUNCTUATION.toInt(),
            Character.END_PUNCTUATION.toInt(),
            Character.INITIAL_QUOTE_PUNCTUATION.toInt(),
            Character.FINAL_QUOTE_PUNCTUATION.toInt(),
            Character.OTHER_PUNCTUATION.toInt(),
            -> true
            else -> false
        }
    }

    // ==================== WordPiece ====================

    private fun wordPiece(word: String): List<String> {
        if (word.length > maxCharsPerWord) return listOf("[UNK]")
        val out = ArrayList<String>(4)
        var start = 0
        var isBad = false
        while (start < word.length) {
            var end = word.length
            var found: String? = null
            while (start < end) {
                val piece = if (start > 0) "##" + word.substring(start, end) else word.substring(start, end)
                if (vocab.containsKey(piece)) { found = piece; break }
                end--
            }
            if (found == null) { isBad = true; break }
            out.add(found)
            start = end
        }
        return if (isBad) listOf("[UNK]") else out
    }
}
