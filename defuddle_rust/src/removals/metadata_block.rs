//! Port of `src/removals/metadata-block.ts` -- `removeMetadataBlock` (lines 1-34).
//!
//! One narrow rule: the first `h1` inside the extracted content, and up to three element siblings
//! after it, one of which may be a short date-bearing byline block. Upstream only calls this once
//! metadata extraction has already confirmed a published date or author, so the date test here is
//! a locator rather than the whole decision.
//!
//! The regex is where the fidelity work is. JavaScript's `\d`, `\s` and `\b` are ASCII-flavoured
//! in ways Rust's Unicode-by-default equivalents are not, and every one of those differences is
//! reachable from real crawl text, so each class is spelled out below instead of borrowed from
//! Rust's shorthand.

use dom_query::{Matcher, NodeRef, Selection};
use regex::Regex;
use std::sync::LazyLock;

use crate::dom::compile;

/// Month names, as upstream's alternation.
///
/// `(?i-u:)` rather than a global `(?i)`: Rust's case-insensitivity is Unicode simple folding, so
/// `(?i)st` also matches `ſt` (U+017F long s). JavaScript's non-`u` `i` flag explicitly refuses
/// any fold that maps a non-ASCII character onto an ASCII one, so it does not. Every literal in
/// the pattern is ASCII, so scoping the fold to ASCII costs nothing and matches JS exactly.
const MONTH: &str = concat!(
    r"(?i-u:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?",
    r"|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
);

/// The character set JavaScript's `\s` matches, as character-class body text.
///
/// `WhiteSpace` + `LineTerminator`: not Rust's `\s` (the `White_Space` property), which drops
/// U+FEFF and adds U+0085.
const JS_SPACE: &str =
    r"\t\n\x0B\f\r \u{a0}\u{1680}\u{2000}-\u{200a}\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}\u{feff}";

/// Matches dates: "March 24, 2026", "24 March 2026", or "2026-04-07".
///
/// Three deliberate departures from writing this with Rust's shorthand classes, all of them to
/// preserve upstream's matches exactly:
///
/// * `[0-9]` not `\d` -- Rust's `\d` is the `Nd` category, so it would accept Arabic-Indic digits
///   ("٢٠٢٦-٠١-٠٢") that JavaScript's ASCII `\d` rejects.
/// * [`JS_SPACE`] not `\s` -- see above.
/// * `(?-u:\b)` not `\b` -- Rust's `\b` is a Unicode word boundary, so "Publié2026-04-07" would
///   have no boundary before the year (é is a word character) where JavaScript, whose `\w` is
///   ASCII, does. ASCII `\b` can only ever match at a UTF-8 codepoint boundary, so unlike
///   `(?-u:\B)` it is accepted on a `&str` regex.
///
/// Only `is_match` is used, so Rust's leftmost-first search and JavaScript's backtracking agree:
/// they can disagree about *which* span matches, never about whether one exists.
static DATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    let sp = format!("[{JS_SPACE}]");
    let sp_or_comma = format!("[{JS_SPACE},]");
    let day = "[0-9]{1,2}";
    let year = "[0-9]{4}";
    let month_first = format!("{MONTH}{sp}+{day}{sp_or_comma}+{year}");
    let day_first = format!("{day}(?i-u:st|nd|rd|th)?{sp}+{MONTH}{sp}+{year}");
    let iso = format!("{year}[-/]{day}[-/]{day}");
    Regex::new(&format!(
        r"(?-u:\b)(?:{month_first}|{day_first}|{iso})(?-u:\b)"
    ))
    .expect("date pattern must compile")
});

static H1: LazyLock<Matcher> = LazyLock::new(|| compile("h1").expect("`h1` must parse"));

static P_OR_TIME: LazyLock<Matcher> =
    LazyLock::new(|| compile("p, time").expect("`p, time` must parse"));

/// `String.prototype.trim()` semantics, which differ from `str::trim()` at exactly two codepoints.
///
/// ECMAScript trims `White_Space` minus U+0085 (NEL, which `str::trim` *does* strip) plus U+FEFF
/// (which `str::trim` does *not*). Both edges shift the length measured against the 300-character
/// budget below, which is the one place that length decides whether an element is removed, so the
/// difference is reproduced rather than waved through.
fn js_trim(text: &str) -> &str {
    text.trim_matches(|c: char| (c.is_whitespace() && c != '\u{85}') || c == '\u{feff}')
}

/// Length in UTF-16 code units, which is what JavaScript's `String.length` counts.
///
/// Not bytes and not codepoints: 150 CJK characters are 450 bytes, and an emoji is one `char` but
/// two code units. Either substitute would move the 300-character cut-off around.
fn utf16_len(text: &str) -> usize {
    text.encode_utf16().count()
}

/// Removes a date-containing block that is a direct sibling of the `h1`.
///
/// Walks at most the three element siblings following the first `h1` inside `main_content` and
/// removes the first one that is non-empty, shorter than 300 UTF-16 code units, and contains a
/// date -- either in its own text or in a descendant `p` or `time`. Stops at the first removal.
/// Mutates the document in place and returns nothing; does nothing when there is no `h1`.
///
/// Complements `removeHeroHeader` (which targets containers wrapping `h1` + `time` together) and
/// the position-based inline metadata-div removal in `removeByContentPattern`. Upstream only
/// calls it once metadata extraction has confirmed the sibling is a byline
/// (`metadata.published || metadata.author`), which is what keeps it from eating real content;
/// that precondition lives in the caller here too.
pub fn remove_metadata_block(main_content: &NodeRef<'_>) {
    // `querySelector` searches descendants only and returns the first in document order, which is
    // what a `Selection` rooted at the node yields from its pre-order walk.
    let h1s = Selection::from(*main_content).select_matcher(&H1);
    let Some(content_h1) = h1s.nodes().first() else {
        return;
    };

    let mut sibling = content_h1.next_element_sibling();
    for _ in 0..3 {
        let Some(current) = sibling else { break };
        // Hoisted before the body exactly as upstream does, so a removal cannot strand the walk.
        // Upstream never reads it after a removal (that branch breaks), and neither does this --
        // but a detached node's `next_element_sibling()` is `None` here, so keeping the hoist
        // keeps the port safe against anyone later dropping the `break`.
        let next = current.next_element_sibling();

        let raw = current.text();
        let text = js_trim(&raw);
        // Short element adjacent to h1 containing a date -- it's a metadata block
        if !text.is_empty() && utf16_len(text) < 300 {
            let mut has_date = DATE_RE.is_match(text);
            if !has_date {
                // Reached when concatenating the descendants' text destroys the match: markup
                // like `<p>Updated</p><time>2026-04-07</time>` has no separator between "Updated"
                // and the year, so the word boundary the pattern needs is only there per-element.
                for el in Selection::from(current).select_matcher(&P_OR_TIME).nodes() {
                    let el_raw = el.text();
                    if DATE_RE.is_match(js_trim(&el_raw)) {
                        has_date = true;
                        break;
                    }
                }
            }
            if has_date {
                current.remove_from_parent();
                break;
            }
        }

        sibling = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    /// Wraps `inner` in the container the pass is handed and runs it.
    fn run(inner: &str) -> Document {
        let html = format!(r#"<body><article id="main">{inner}</article></body>"#);
        let doc = Document::from(html.as_str());
        let main = doc.select("#main").nodes()[0];
        remove_metadata_block(&main);
        doc
    }

    #[test]
    fn removes_a_dated_byline_after_the_h1() {
        let doc = run(
            r#"<h1>Title</h1><div class="meta">By A. Writer, March 24, 2026</div>
               <p>Body text.</p>"#,
        );
        assert!(doc.select("div.meta").is_empty(), "{}", doc.html());
        assert!(doc.html().contains("Body text."), "content must survive");
    }

    #[test]
    fn matches_all_three_date_shapes() {
        for meta in [
            "March 24, 2026",
            "24th March 2026",
            "2026-04-07",
            "7 Apr 2026",
        ] {
            let doc = run(&format!(r#"<h1>T</h1><p class="meta">{meta}</p>"#));
            assert!(
                doc.select("p.meta").is_empty(),
                "should have matched {meta}"
            );
        }
        let doc = run(r#"<h1>T</h1><p class="meta">Filed under: interviews</p>"#);
        assert!(!doc.select("p.meta").is_empty(), "no date, no removal");
    }

    #[test]
    fn finds_a_date_a_nested_element_hides_from_the_concatenated_text() {
        // The case a port that only tests `sibling.textContent` gets wrong: with no separator in
        // the markup, textContent is "Updated2026-04-07" and the leading \b never matches.
        assert!(
            !DATE_RE.is_match("Updated2026-04-07"),
            "premise of this test"
        );
        let doc = run(r#"<h1>T</h1><div class="meta"><p>Updated</p><time>2026-04-07</time></div>"#);
        assert!(doc.select("div.meta").is_empty(), "{}", doc.html());
    }

    #[test]
    fn the_300_budget_counts_utf16_code_units() {
        // 161 code units but 461 bytes: a `.len()` port keeps this, upstream removes it.
        let cjk = "日".repeat(150);
        let doc = run(&format!(
            r#"<h1>T</h1><p class="meta">2026-04-07 {cjk}</p>"#
        ));
        assert!(doc.select("p.meta").is_empty(), "bytes are not the measure");

        // 156 chars but 301 code units: a `.chars().count()` port removes this, upstream keeps it.
        let emoji = "🙂".repeat(145);
        let doc = run(&format!(
            r#"<h1>T</h1><p class="meta">2026-04-07 {emoji}</p>"#
        ));
        assert!(
            !doc.select("p.meta").is_empty(),
            "codepoints are not the measure"
        );
    }

    #[test]
    fn a_next_line_character_still_counts_toward_the_budget() {
        let pad = "x".repeat(288);
        // "2026-04-07 " + 288 = 299, under the budget and removed.
        let doc = run(&format!(
            r#"<h1>T</h1><p class="meta">2026-04-07 {pad}</p>"#
        ));
        assert!(doc.select("p.meta").is_empty());

        // Same text behind U+0085. `str::trim` would strip it back to 299 and remove the element;
        // JS's trim leaves it, making the string exactly 300 and failing `< 300`.
        let doc = run(&format!(
            "<h1>T</h1><p class=\"meta\">\u{85}2026-04-07 {pad}</p>"
        ));
        assert!(
            !doc.select("p.meta").is_empty(),
            "NEL must survive the trim"
        );
    }

    #[test]
    fn date_classes_follow_javascript_not_unicode() {
        // Arabic-Indic digits are `Nd`, so Rust's `\d` would match them; JS's would not. The NEL
        // between month and day is `White_Space` but not JS `\s`, so it breaks the match there.
        let doc = run("<h1>T</h1><p class=\"meta\">٢٠٢٦-٠١-٠٢ and March\u{85}24, 2026</p>");
        assert!(!doc.select("p.meta").is_empty(), "{}", doc.html());
    }

    #[test]
    fn only_the_first_three_siblings_are_examined() {
        let doc = run(r#"<h1>T</h1><p>a</p><p>b</p><p class="meta">March 24, 2026</p>"#);
        assert!(doc.select("p.meta").is_empty(), "third sibling is in range");

        let doc = run(r#"<h1>T</h1><p>a</p><p>b</p><p>c</p><p class="meta">March 24, 2026</p>"#);
        assert!(
            !doc.select("p.meta").is_empty(),
            "fourth sibling is out of range"
        );
    }

    #[test]
    fn stops_after_the_first_removal() {
        let doc = run(r#"<h1>T</h1><p class="a">March 24, 2026</p><p class="b">7 April 2026</p>"#);
        assert!(doc.select("p.a").is_empty());
        assert!(
            !doc.select("p.b").is_empty(),
            "the loop breaks on the first hit"
        );
    }

    #[test]
    fn empty_siblings_are_skipped_but_still_consume_the_window() {
        // The blank `<p>` fails `text.length > 0`, yet upstream's counter advances anyway, so the
        // date in the fourth position is never reached.
        let doc = run(r#"<h1>T</h1><p></p><p>a</p><p>b</p><p class="meta">2026-04-07</p>"#);
        assert!(!doc.select("p.meta").is_empty());
    }

    #[test]
    fn does_nothing_without_an_h1() {
        let doc = run(r#"<h2>T</h2><p class="meta">March 24, 2026</p>"#);
        assert!(!doc.select("p.meta").is_empty());
    }
}
