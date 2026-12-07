//! Refuse documents nested deep enough to be dangerous, before anything parses them.
//!
//! Several of this crate's DOM walks recurse without a bound, and html5ever's own tree builder
//! is super-linear in nesting depth for scope-sensitive elements. Both failure modes are fatal
//! rather than recoverable at the scale this runs at:
//!
//! * A Rust stack overflow is a **SIGSEGV**, not a panic. `catch_unwind` cannot see it and no
//!   Python `try`/`except` can catch it -- verified directly: `except BaseException` around
//!   `defuddle_rust.parse` still dies by signal 11. On a Ray worker that takes the worker and
//!   every in-flight task, not just the offending document.
//! * A deadline cannot help either. [`crate::parse`] releases the GIL and stays in Rust, so
//!   Python services no signals until it returns: a 5s `SIGALRM` set against a parse that ran
//!   for 245s fired at t+245.7s, when the call returned.
//!
//! That leaves refusing the document, which is what this does. Measured abort depths on the
//! release build (8 MiB main thread) were 20,000-85,000 depending on shape, and cost becomes
//! unreasonable long before that: defuddle's passes are O(depth^2) -- 1,000 nested `<div>`
//! already costs ~770ms against ~9ms for an ordinary page -- and html5ever spends 11s parsing
//! 100,000 nested `<div>` before any pass runs.
//!
//! # Why the scan is on the bytes and not on the parsed tree
//!
//! Because parsing is itself one of the costs being avoided: 100,000 nested `<div>` takes 11s
//! inside `Document::from`, and 500,000 does not finish. A post-parse check cannot prevent
//! that. Parsing is not *unsafe* -- 500,000 nested `<span>` parses in 92ms and drops in 1.3ms,
//! with no recursive `Drop` -- it is just far too slow to be the thing that decides.
//!
//! # Why a naive tag count will not do
//!
//! Counting every start tag reports depth 5,004 for a list of 5,000 `<li>` whose real tree is
//! 4 deep, and would refuse ordinary pages. Every such divergence comes from two closed
//! categories, and handling both is what makes this an honest bound:
//!
//! * **Optional end tags.** The spec lets `<p>`, `<li>`, `<td>` and friends be closed
//!   implicitly; a parser auto-closes them into siblings rather than depth.
//! * **RCDATA and RAWTEXT.** Markup inside `<script>`, `<style>`, `<textarea>`, `<title>`,
//!   `<xmp>`, `<iframe>`, `<noembed>`, `<noframes>` is text, not tags.
//!
//! Measured after handling both, against the depth html5ever actually builds: over 208 upstream
//! fixtures and 500 Common Crawl pages the scan's median error is **+1** level and its worst is
//! +36 (a page whose real depth is 13). The deepest real page in either corpus prescans at 49,
//! against a default threshold of [`MAX_NESTING_DEPTH`].
//!
//! The scan can also *under*-count, by up to 4 in the same corpora, because a parser synthesizes
//! `<html>`, `<head>`, `<body>` and `<tbody>` elements that never appear in the bytes. That is
//! why the threshold is set orders of magnitude below the danger rather than just above the
//! observed maximum.

/// Nesting depth at or above which a document is refused.
///
/// Set by cost, not by the abort ceiling, and the abort margin comes free. The passes are
/// quadratic in depth, so this bounds their worst case at roughly 50ms against the ~9ms an
/// ordinary document costs; it also sits ~80x below the shallowest abort measured (20,000) and
/// ~5x above the deepest real page seen in 708 documents (prescan 49, real 55).
pub const MAX_NESTING_DEPTH: usize = 256;

/// Elements with no end tag, which therefore never open a level.
const VOID: [&str; 19] = [
    "area", "base", "basefont", "bgsound", "br", "col", "embed", "frame", "hr", "img", "input",
    "keygen", "link", "meta", "param", "source", "track", "wbr", "image",
];

/// Elements whose content is text rather than markup, so a `<div>` inside one is four
/// characters and not a level.
const RAW_TEXT: [&str; 9] = [
    "script",
    "style",
    "textarea",
    "title",
    "xmp",
    "iframe",
    "noembed",
    "noframes",
    "plaintext",
];

/// Which currently-open elements a newly-opened one implicitly closes.
///
/// The HTML parser pops these rather than nesting, so a thousand `<li>` are a thousand siblings.
/// Only the cases that actually appear in documents are listed; anything missing costs an
/// over-estimate, never an under-estimate, and the threshold has the headroom to absorb it.
fn implicitly_closes(name: &str) -> &'static [&'static str] {
    match name {
        "li" => &["li"],
        "dt" | "dd" => &["dt", "dd"],
        "td" | "th" => &["td", "th"],
        "tr" => &["td", "th", "tr"],
        "tbody" | "thead" | "tfoot" => &[
            "td", "th", "tr", "tbody", "thead", "tfoot", "caption", "colgroup",
        ],
        "option" | "optgroup" => &["option", "optgroup"],
        "rt" | "rp" => &["rt", "rp"],
        "caption" => &["caption", "colgroup", "tbody", "thead", "tfoot"],
        "colgroup" => &["caption", "colgroup"],
        _ => &[],
    }
}

/// `<p>` is closed by any of these opening, which is why paragraph-per-line markup stays flat.
const CLOSES_PARAGRAPH: [&str; 28] = [
    "address",
    "article",
    "aside",
    "blockquote",
    "details",
    "div",
    "dl",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hgroup",
    "main",
    "menu",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "table",
];

/// Whether `html` is nested at least `limit` levels deep, stopping as soon as it knows.
///
/// # Arguments
///
/// * `html` - the raw document, exactly as it will be handed to the parser.
/// * `limit` - the depth to test against; [`MAX_NESTING_DEPTH`] unless a caller says otherwise.
///
/// # Returns
///
/// `true` when the document reaches `limit` levels and should be refused.
pub fn exceeds_nesting_limit(html: &str, limit: usize) -> bool {
    max_nesting_depth(html, Some(limit)) >= limit
}

/// The document's nesting depth, or `limit` as soon as the scan reaches it.
///
/// Exposed separately from [`exceeds_nesting_limit`] so tests can assert the measured depth
/// rather than only the verdict. Pass `None` to measure the whole document.
pub fn max_nesting_depth(html: &str, limit: Option<usize>) -> usize {
    let bytes = html.as_bytes();
    let mut stack: Vec<&str> = Vec::new();
    let mut deepest = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        // Advance to the next '<'; everything before it is text. `i` only ever lands after an
        // ASCII byte, so it is a character boundary, and `str::find` searches a word at a time.
        let Some(offset) = html.get(i..).and_then(|rest| rest.find('<')) else {
            break;
        };
        i += offset;

        if bytes[i..].starts_with(b"<!--") {
            i = match find_ci(bytes, i + 4, b"-->") {
                Some(end) => end + 3,
                None => break,
            };
            continue;
        }
        // Doctypes, processing instructions and bogus comments open nothing.
        if bytes[i..].starts_with(b"<!") || bytes[i..].starts_with(b"<?") {
            i = match bytes[i..].iter().position(|&b| b == b'>') {
                Some(p) => i + p + 1,
                None => break,
            };
            continue;
        }

        let closing = bytes[i..].starts_with(b"</");
        let name_start = i + if closing { 2 } else { 1 };
        let Some(name_len) = tag_name_len(&bytes[name_start..]) else {
            i += 1; // a bare '<' in text
            continue;
        };
        let name = &html[name_start..name_start + name_len];
        i = name_start + name_len;

        if closing {
            // Close the nearest matching open element, as a parser does; an end tag with no
            // match is ignored rather than unwinding the stack.
            if let Some(at) = stack
                .iter()
                .rposition(|open| open.eq_ignore_ascii_case(name))
            {
                stack.truncate(at);
            }
            continue;
        }

        if VOID.iter().any(|v| v.eq_ignore_ascii_case(name)) {
            continue;
        }
        if let Some(raw) = RAW_TEXT.iter().find(|r| r.eq_ignore_ascii_case(name)) {
            // Skip the element's text content wholesale; markup inside it is not markup.
            let mut close = String::with_capacity(raw.len() + 2);
            close.push_str("</");
            close.push_str(raw);
            i = match find_ci(bytes, i, close.as_bytes()) {
                Some(end) => end + close.len(),
                None => break,
            };
            continue;
        }

        let lower = name.to_ascii_lowercase();
        let closes = implicitly_closes(&lower);
        if !closes.is_empty() {
            while stack
                .last()
                .is_some_and(|open| closes.iter().any(|c| c.eq_ignore_ascii_case(open)))
            {
                stack.pop();
            }
        } else if CLOSES_PARAGRAPH.iter().any(|c| *c == lower) {
            while stack
                .last()
                .is_some_and(|open| open.eq_ignore_ascii_case("p"))
            {
                stack.pop();
            }
        }

        stack.push(name);
        if stack.len() > deepest {
            deepest = stack.len();
            if limit.is_some_and(|l| deepest >= l) {
                return deepest;
            }
        }
    }
    deepest
}

/// Length of the tag name starting at `bytes`, or `None` if this is not a tag.
fn tag_name_len(bytes: &[u8]) -> Option<usize> {
    if !bytes.first()?.is_ascii_alphabetic() {
        return None;
    }
    Some(
        bytes
            .iter()
            .position(|b| !(b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_' || *b == b':'))
            .unwrap_or(bytes.len()),
    )
}

/// Index of `needle` in `bytes` at or after `from`, matching ASCII case-insensitively.
///
/// Every needle starts with `<` or `-`, which no case folds into anything else, so each place its
/// first byte occurs is found a word at a time and only there is the rest compared.
fn find_ci(bytes: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if from >= bytes.len() || needle.is_empty() {
        return None;
    }
    let first = needle[0];
    if first.is_ascii_alphabetic() || !first.is_ascii() {
        return bytes[from..]
            .windows(needle.len())
            .position(|w| w.eq_ignore_ascii_case(needle))
            .map(|p| p + from);
    }
    let mut at = from;
    while let Some(p) = memchr(first, &bytes[at..]) {
        let start = at + p;
        let end = start + needle.len();
        if end > bytes.len() {
            return None;
        }
        if bytes[start..end].eq_ignore_ascii_case(needle) {
            return Some(start);
        }
        at = start + 1;
    }
    None
}

/// The first `byte` in `bytes`, eight at a time: a byte equal to `byte` is one XOR clears, and a
/// zero byte is one whose high bit the subtraction sets and the original's does not.
fn memchr(byte: u8, bytes: &[u8]) -> Option<usize> {
    const LOW: u64 = 0x0101_0101_0101_0101;
    const HIGH: u64 = 0x8080_8080_8080_8080;
    let pattern = LOW * u64::from(byte);
    let (chunks, rest) = bytes.as_chunks::<8>();
    for (n, chunk) in chunks.iter().enumerate() {
        let x = u64::from_le_bytes(*chunk) ^ pattern;
        let zero = x.wrapping_sub(LOW) & !x & HIGH;
        if zero != 0 {
            // The lowest flagged byte is a true zero: a borrow only flags bytes above one.
            return Some(n * 8 + zero.trailing_zeros() as usize / 8);
        }
    }
    rest.iter()
        .position(|&b| b == byte)
        .map(|p| chunks.len() * 8 + p)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The windowed search `find_ci` replaced.
    fn find_ci_reference(bytes: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
        if from >= bytes.len() || needle.is_empty() {
            return None;
        }
        bytes[from..]
            .windows(needle.len())
            .position(|w| w.eq_ignore_ascii_case(needle))
            .map(|p| p + from)
    }

    /// `find_ci` and `memchr` answer as the windowed search and `position` do, on random text of
    /// the bytes that matter around needles in every case, from every offset.
    #[test]
    fn find_ci_answers_as_the_windowed_search() {
        let pieces: [&[u8]; 12] = [
            b"<",
            b"/",
            b"-",
            b">",
            b"s",
            b"S",
            b"cript",
            b"CRIPT",
            b"--",
            b"x",
            b"\xc3\xa9",
            b"</sCrIpT",
        ];
        let needles: [&[u8]; 5] = [b"</script", b"</style", b"-->", b"</textarea", b"<"];
        let mut seed = 0x853c_49e6_748f_ea9bu64;
        let mut rand = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for _ in 0..3000 {
            let bytes: Vec<u8> = (0..rand(60))
                .flat_map(|_| pieces[rand(pieces.len())].iter().copied())
                .collect();
            for needle in needles {
                for from in 0..=bytes.len() {
                    assert_eq!(
                        find_ci(&bytes, from, needle),
                        find_ci_reference(&bytes, from, needle)
                    );
                }
            }
            for byte in [b'<', b'-', b'x', 0xc3, 0u8] {
                assert_eq!(memchr(byte, &bytes), bytes.iter().position(|&b| b == byte));
            }
        }
    }

    /// The whole point: genuine nesting is measured, so a dangerous document is refused.
    #[test]
    fn genuine_nesting_is_measured() {
        for tag in ["div", "span", "section", "blockquote"] {
            let html = format!(
                "{}x{}",
                format!("<{tag}>").repeat(3000),
                format!("</{tag}>").repeat(3000)
            );
            let depth = max_nesting_depth(&html, None);
            assert!(depth >= 3000, "{tag}: measured {depth}");
            assert!(exceeds_nesting_limit(&html, MAX_NESTING_DEPTH));
        }
    }

    /// Optional end tags are legal and everywhere. Counting them as depth -- which a naive tag
    /// counter does, reporting 5,004 for this -- would refuse ordinary archive and forum pages.
    #[test]
    fn elements_with_optional_end_tags_stay_flat() {
        let cases = [
            ("<ul>".to_string() + &"<li>item".repeat(5000) + "</ul>", 10),
            ("<p>text".repeat(5000), 10),
            (
                "<table>".to_string() + &"<tr><td>cell".repeat(2000) + "</table>",
                10,
            ),
            (
                "<dl>".to_string() + &"<dt>a<dd>b".repeat(3000) + "</dl>",
                10,
            ),
            (
                "<select>".to_string() + &"<option>o".repeat(4000) + "</select>",
                10,
            ),
        ];
        for (html, bound) in cases {
            let depth = max_nesting_depth(&html, None);
            assert!(depth < bound, "measured {depth} for {:.40}", html);
            assert!(!exceeds_nesting_limit(&html, MAX_NESTING_DEPTH));
        }
    }

    /// Markup inside a text-only element is text. `<textarea>` full of `<div>` is depth 1.
    #[test]
    fn markup_inside_raw_text_elements_is_not_markup() {
        for tag in [
            "script", "style", "textarea", "title", "xmp", "iframe", "noembed",
        ] {
            let html = format!("<{tag}>{}</{tag}>", "<div>".repeat(5000));
            let depth = max_nesting_depth(&html, None);
            assert!(depth < 5, "{tag}: measured {depth}");
            assert!(!exceeds_nesting_limit(&html, MAX_NESTING_DEPTH));
        }
    }

    #[test]
    fn comments_doctypes_and_stray_angle_brackets_open_nothing() {
        for html in [
            format!("<!--{}-->x", "<div>".repeat(5000)),
            format!(
                "<!DOCTYPE html><html><body>{}</body></html>",
                "a < b and c > d"
            ),
            "<p>5 < 6 and 7 > 3</p>".to_string(),
            "<!-- unterminated".to_string(),
            "<".to_string(),
            String::new(),
        ] {
            assert!(
                !exceeds_nesting_limit(&html, MAX_NESTING_DEPTH),
                "{html:.40}"
            );
        }
    }

    #[test]
    fn void_elements_never_open_a_level() {
        let html = "<img src=x><br><hr><input><meta><link>".repeat(5000);
        assert!(max_nesting_depth(&html, None) < 3);
    }

    /// Tag and attribute names arrive in any case; the scan must not be fooled by shouting.
    #[test]
    fn matching_is_case_insensitive() {
        let shouted = format!("{}x{}", "<DIV>".repeat(1000), "</DIV>".repeat(1000));
        assert!(exceeds_nesting_limit(&shouted, MAX_NESTING_DEPTH));
        let raw = format!("<TEXTAREA>{}</TEXTAREA>", "<div>".repeat(5000));
        assert!(!exceeds_nesting_limit(&raw, MAX_NESTING_DEPTH));
    }

    /// An end tag with nothing to close is ignored rather than unwinding the stack -- otherwise
    /// `</p>` sprinkled through a deep document would hide its depth. Measured: a naive
    /// balance counter reports depth 3 for this while the document is genuinely deep.
    #[test]
    fn unmatched_end_tags_do_not_hide_depth() {
        let html = "<div></p>".repeat(1000);
        assert!(exceeds_nesting_limit(&html, MAX_NESTING_DEPTH));
    }

    #[test]
    fn early_exit_stops_at_the_limit() {
        let html = format!("{}x", "<div>".repeat(100_000));
        assert_eq!(max_nesting_depth(&html, Some(256)), 256);
    }

    /// The scan must never be the slow part: it runs ahead of every document, 10B times.
    #[test]
    fn scanning_is_cheap() {
        use std::time::Instant;
        let doc = format!(
            "<html><body><article><h1>T</h1>{}</article></body></html>",
            "<div class=\"wrap\"><p>Some ordinary paragraph text here.</p></div>".repeat(2000)
        );
        let started = Instant::now();
        for _ in 0..100 {
            std::hint::black_box(exceeds_nesting_limit(&doc, MAX_NESTING_DEPTH));
        }
        let per_doc = started.elapsed() / 100;
        assert!(
            per_doc.as_micros() < 20_000,
            "{per_doc:?} per {}KB document",
            doc.len() / 1024
        );
    }
}
