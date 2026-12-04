package dev.moeflash.demo.extract

/**
 * Reads the top-level fields of a JSON object that is still being written, so the waiting screen
 * can fill the card as the model streams. Never throws: anything it cannot follow is left out, and
 * the finished answer is parsed properly by [buildRecord] anyway.
 *
 * Strings show what has arrived so far; numbers and literals show once complete; arrays (of objects or
 * strings, the only kinds the schemas use) report how many elements are finished.
 */
data class PartialValue(val text: String, val done: Boolean, val count: Int = -1)

fun partialFields(json: String): Map<String, PartialValue> {
    val out = LinkedHashMap<String, PartialValue>()
    var i = json.indexOf('{')
    if (i < 0) return out
    i++
    val n = json.length
    fun skipWs() { while (i < n && json[i].isWhitespace()) i++ }
    /** reads a string starting after the opening quote; returns (content, closed) */
    fun readString(): Pair<String, Boolean> {
        val sb = StringBuilder()
        while (i < n) {
            val c = json[i++]
            when {
                c == '"' -> return sb.toString() to true
                c == '\\' -> {
                    if (i >= n) return sb.toString() to false
                    when (val e = json[i++]) {
                        'n' -> sb.append(' ')
                        't' -> sb.append(' ')
                        'u' -> { if (i + 4 <= n) { json.substring(i, i + 4).toIntOrNull(16)?.let { sb.append(it.toChar()) }; i += 4 } else return sb.toString() to false }
                        else -> sb.append(e)
                    }
                }
                else -> sb.append(c)
            }
        }
        return sb.toString() to false
    }
    try {
        while (i < n) {
            skipWs()
            if (i >= n) break
            if (json[i] == ',') { i++; continue }
            if (json[i] == '}') break
            if (json[i] != '"') break
            i++
            val (key, keyClosed) = readString()
            if (!keyClosed) break
            skipWs()
            if (i >= n || json[i] != ':') break
            i++; skipWs()
            if (i >= n) { out[key] = PartialValue("", false); break }
            when (json[i]) {
                '"' -> { i++; val (v, closed) = readString(); out[key] = PartialValue(v, closed) }
                '[', '{' -> {
                    // walk the nested value, counting finished elements of an array
                    val isArray = json[i] == '['
                    var depth = 0; var count = 0; var closed = false
                    while (i < n) {
                        val c = json[i]
                        if (c == '"') {
                            i++; val (_, ok) = readString()
                            if (!ok) break
                            if (isArray && depth == 1) count++
                            continue
                        }
                        i++
                        when (c) {
                            '[', '{' -> depth++
                            ']', '}' -> {
                                depth--
                                if (isArray && depth == 1 && c == '}') count++
                                if (depth == 0) { closed = true; break }
                            }
                        }
                    }
                    out[key] = PartialValue("", closed, if (isArray) count else -1)
                    if (!closed) break
                }
                else -> {
                    val start = i
                    while (i < n && json[i] != ',' && json[i] != '}' && !json[i].isWhitespace()) i++
                    val done = i < n
                    out[key] = PartialValue(json.substring(start, i), done)
                    if (!done) break
                }
            }
        }
    } catch (e: Exception) { /* partial view only: keep what was read */ }
    return out
}
