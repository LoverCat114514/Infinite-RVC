package com.rvc.android.tts

import android.content.Context
import java.io.BufferedReader
import java.io.InputStreamReader

/**
 * 中文 G2P 数据：分词词典、单字拼音、多音词、繁简映射、OpenCPOP 音素表。
 *
 * 全部来自 assets/gsv/g2p/。首次构造约 1-2 秒（1024 万字节的词典），之后常驻。
 */
class GsvLexicon private constructor(
    val words: HashMap<String, Int>,
    val tags: HashMap<String, String>,
    val totalFrequency: Long,
    val singlePinyin: Map<String, String>,
    val polyphonic: Map<String, List<String>>,
    val traditional: Map<String, String>,
    val opencpop: Map<String, String>,
) {

    companion object {
        private const val MAX_WORD_LENGTH = 16

        @Volatile
        private var instance: GsvLexicon? = null

        fun get(context: Context): GsvLexicon = instance ?: synchronized(this) {
            instance ?: load(context.applicationContext).also { instance = it }
        }

        /** 测试用：直接从已解压的目录读，不走 assets。 */
        fun fromDirectory(dir: java.io.File): GsvLexicon = load { name -> java.io.File(dir, name) }

        private fun load(context: Context): GsvLexicon = load { name ->
            java.io.File(context.cacheDir, "gsv-g2p-$name").also { f ->
                if (!f.exists()) {
                    context.assets.open("gsv/g2p/$name").use { input ->
                        f.outputStream().use { out -> input.copyTo(out, 64 * 1024) }
                    }
                }
            }
        }

        private fun load(resolve: (String) -> java.io.File): GsvLexicon {
            val words = HashMap<String, Int>(512 * 1024)
            val tags = HashMap<String, String>(512 * 1024)
            var total = 0L
            BufferedReader(InputStreamReader(resolve("contextual_lexicon.tsv").inputStream(), Charsets.UTF_8), 1 shl 16).use { reader ->
                while (true) {
                    val line = reader.readLine() ?: break
                    val parts = line.split('\t')
                    if (parts.size != 4) continue
                    val freq = parts[1].toIntOrNull() ?: continue
                    words[parts[0]] = freq
                    tags[parts[0]] = parts[2]
                    total += freq
                }
            }
            val single = readJsonObject(resolve("single_char_pinyin.json"))
                .mapValues { it.value as String }
            val poly = readJsonObject(resolve("polyphonic.json"))
                .mapValues { (_, v) -> (v as List<*>).map { it as String } }
            val trad = HashMap<String, String>(16 * 1024)
            BufferedReader(InputStreamReader(resolve("traditional_to_simplified.tsv").inputStream(), Charsets.UTF_8)).use { reader ->
                while (true) {
                    val line = reader.readLine() ?: break
                    val parts = line.split('\t')
                    if (parts.size == 2 && parts[0] != parts[1]) trad[parts[0]] = parts[1]
                }
            }
            val opencpop = HashMap<String, String>(2048)
            BufferedReader(InputStreamReader(resolve("opencpop-strict.txt").inputStream(), Charsets.UTF_8)).use { reader ->
                while (true) {
                    val line = reader.readLine() ?: break
                    val parts = line.split('\t')
                    if (parts.size == 2) opencpop[parts[0]] = parts[1]
                }
            }
            return GsvLexicon(words, tags, total, single, poly, trad, opencpop)
        }

        private fun readJsonObject(file: java.io.File): Map<String, Any?> {
            val text = file.readText(Charsets.UTF_8)
            val json = org.json.JSONObject(text)
            val out = HashMap<String, Any?>(json.length() * 2)
            val keys = json.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                val v = json.get(k)
                out[k] = when (v) {
                    is org.json.JSONArray -> (0 until v.length()).map { v.getString(it) }
                    else -> v.toString()
                }
            }
            return out
        }

        val maxWordLength: Int get() = MAX_WORD_LENGTH
    }
}
