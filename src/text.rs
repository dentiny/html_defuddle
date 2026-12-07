//! ECMAScript string semantics and escaping for text inserted into HTML.

/// JavaScript's `\s` as the body of a regex character class.
pub(crate) const JS_WHITESPACE_CLASS: &str = concat!(
    r"\t\n\x0B\f\r \u{a0}\u{1680}\u{2000}-\u{200a}",
    r"\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}\u{feff}"
);

/// JavaScript whitespace includes U+FEFF and excludes U+0085.
pub(crate) fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{9}'      // TAB
            | '\u{a}'    // LF
            | '\u{b}'    // VT
            | '\u{c}'    // FF
            | '\u{d}'    // CR
            | '\u{20}'   // SP
            | '\u{a0}'   // NBSP
            | '\u{feff}' // ZWNBSP
            | '\u{2028}' // LS
            | '\u{2029}' // PS
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}'
    )
}

pub(crate) fn js_trim(s: &str) -> &str {
    s.trim_matches(is_js_whitespace)
}

/// JavaScript string lengths count UTF-16 code units.
pub(crate) fn utf16_len(s: &str) -> usize {
    s.chars().map(char::len_utf16).sum()
}

/// Fold smart punctuation and whitespace for title comparisons.
pub(crate) fn normalize_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_whitespace = false;

    for ch in text.chars() {
        if is_js_whitespace(ch) {
            if !in_whitespace {
                out.push(' ');
                in_whitespace = true;
            }
            continue;
        }
        in_whitespace = false;

        match ch {
            '\u{2018}'..='\u{201b}' => out.push('\''),
            '\u{2012}'..='\u{2015}' => out.push('-'),
            '\u{201c}'..='\u{201f}' => out.push('"'),
            '\u{2026}' => out.push_str("..."),
            _ => out.push(ch),
        }
    }

    js_trim(&out).to_lowercase()
}

/// Escape text for insertion in parsed HTML.
pub(crate) fn escape_text(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Escape a double-quoted HTML attribute.
pub(crate) fn escape_attr(value: &str) -> String {
    escape_text(value).replace('"', "&quot;")
}

/// UTF-16 prefix ending at the last complete character within the limit.
pub(crate) fn utf16_prefix(text: &str, limit: usize) -> &str {
    let mut units = 0;
    for (offset, ch) in text.char_indices() {
        units += ch.len_utf16();
        if units > limit {
            return &text[..offset];
        }
    }
    text
}
