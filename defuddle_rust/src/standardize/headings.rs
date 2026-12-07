//! Port of `standardize.ts` -- standardizeHeadings (lines 409-439).
//!
//! One helper the function leans on lives in a file that is not ported yet -- `normalizeText`
//! (`utils.ts`) -- and is reproduced here as a private function; hoist it into the shared module
//! when that lands, rather than leaving two copies to drift. `isPermalinkAnchor` is shared with
//! [`super::permalinks`], which is where `elements/headings.ts` is ported.
//!
//! Both helpers are string code written against JavaScript's idea of whitespace, which is not
//! Rust's -- see [`is_js_whitespace`]. Getting that wrong changes which headings are recognised
//! as duplicates of the title, so it is reproduced exactly rather than approximated with
//! `char::is_whitespace`.

use dom_query::{Matcher, NodeRef, Selection};
use std::sync::LazyLock;

use crate::constants::ALLOWED_ATTRIBUTES;
use crate::dom::compile;

use super::permalinks::is_permalink_anchor;

static H1: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("h1"));
static H2: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("h2"));
static ANCHOR: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("a"));

/// JavaScript's `\s` / `String.prototype.trim` whitespace set.
///
/// It differs from Rust's `char::is_whitespace` at both ends: U+FEFF counts as whitespace in
/// JavaScript but is not Unicode `White_Space`, and U+0085 (NEL) is Unicode `White_Space` but not
/// JavaScript whitespace. Both appear in scraped headings often enough to flip a title match.
fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\u{b}' | '\u{c}' | '\r' | ' ' | '\u{a0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200a}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202f}'
                | '\u{205f}'
                | '\u{3000}'
                | '\u{feff}'
    )
}

/// `String.prototype.trim`: like `str::trim`, but over the JavaScript whitespace set.
pub(super) fn js_trim(s: &str) -> &str {
    s.trim_matches(is_js_whitespace)
}

/// Canonicalize text for title/heading comparison, porting `normalizeText` from `utils.ts`.
///
/// Returns the text with smart quotes, dashes and ellipses folded to ASCII, whitespace runs
/// collapsed to a single space, trimmed and lowercased.
///
/// Upstream runs six successive regex replacements; this is one pass, which is equivalent because
/// no rule's output (`' '`, `'`, `-`, `"`, `.`) is any other rule's input. The `\s+` collapse
/// subsumes upstream's separate NBSP rule, NBSP being JavaScript whitespace already.
fn normalize_text(text: &str) -> String {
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

/// Demote every `h1` inside `element` to `h2`, then drop a leading `h2` that repeats the title.
///
/// The article body should not carry the document's top-level heading, so `h1`s are rewritten as
/// `h2`s keeping only the allowed attributes, and the first `h2` -- which may well be one of those
/// rewrites -- is removed when it is the page title said twice. Edits `element` in place;
/// `element` itself is never examined or removed, matching `getElementsByTagName`.
///
/// Upstream also takes the `Document`, purely to `createElement` the replacement heading. Renaming
/// in place needs no document, so the parameter is dropped.
pub fn standardize_headings(element: &NodeRef<'_>, title: &str) {
    if let Some(matcher) = H1.as_ref() {
        // Upstream builds a fresh `h2`, moves the `h1`'s child nodes across, copies the allowed
        // attributes and swaps the two. Renaming keeps the very same node -- and so the very same
        // children, untouched rather than re-serialized -- and `retain_attrs` leaves exactly the
        // attribute set upstream would have copied over, in the same order. (`class` and `id` are
        // not in ALLOWED_ATTRIBUTES, so headings lose them here; that is upstream's behaviour.)
        //
        // One wrinkle in `rename`: it rebuilds the qualified name with an empty namespace rather
        // than the HTML one. Nothing downstream can see it -- type selectors here match on local
        // name alone, and the namespace only reaches serialization for void elements.
        for h1 in Selection::from(*element).select_matcher(matcher).nodes() {
            h1.rename("h2");
            h1.retain_attrs(ALLOWED_ATTRIBUTES);
        }
    }

    let Some(matcher) = H2.as_ref() else {
        return;
    };
    // Re-queried after the rewrite, as upstream: the first `h2` is frequently the `h1` just
    // demoted, which is the case the title check exists for.
    let h2s = Selection::from(*element).select_matcher(matcher);
    let Some(first_h2) = h2s.nodes().first() else {
        return;
    };

    // Permalink anchors ("¶", "#") are stripped later in the pipeline, so their text is still
    // inside the heading and would defeat a plain string comparison against the title.
    let mut permalink_text = String::new();
    if let Some(anchor) = ANCHOR.as_ref() {
        for a in Selection::from(*first_h2).select_matcher(anchor).nodes() {
            if is_permalink_anchor(a) {
                permalink_text.push_str(&a.text());
            }
        }
    }

    // Faithful to upstream's `String.replace(string, '')`, which removes the FIRST occurrence
    // only -- hence `replacen(.., 1)` rather than `replace`. Note the consequence upstream lives
    // with: several permalink anchors are concatenated into one needle, so unless their texts sit
    // side by side in the heading the needle matches nothing and none of them are subtracted.
    let first_h2_text = normalize_text(&first_h2.text().replacen(&permalink_text, "", 1));
    let normalized_title = normalize_text(title);

    // The emptiness test is upstream's truthiness guard, and it is load-bearing: without it an
    // untitled document would delete any empty leading heading.
    if !normalized_title.is_empty() && normalized_title == first_h2_text {
        first_h2.remove_from_parent();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    /// The content element every case is scoped to, standing in for defuddle's `mainContent`.
    fn main_of(doc: &Document) -> NodeRef<'_> {
        doc.select("article").nodes()[0]
    }

    #[test]
    fn demotes_h1_to_h2_keeping_children_and_only_allowed_attributes() {
        let doc = Document::from(
            r#"<body><article>
               <h1 class="t" id="i" dir="rtl"><em>Hi</em> there</h1>
               </article></body>"#,
        );
        standardize_headings(&main_of(&doc), "");

        let html = doc.html();
        assert!(!html.contains("<h1"), "h1 must be gone: {html}");
        assert!(
            html.contains(r#"<h2 dir="rtl">"#),
            "allowed attrs kept: {html}"
        );
        assert!(!html.contains(r#"class="t""#) && !html.contains(r#"id="i""#));
        assert!(
            html.contains("<em>Hi</em> there"),
            "children must survive: {html}"
        );
    }

    #[test]
    fn removes_the_demoted_h1_when_it_repeats_the_title() {
        // The ordering case: the title check runs *after* the rewrite, so an `h1` page title is
        // demoted and then dropped. Checking the title before demoting would keep it.
        let doc = Document::from("<body><article><h1>My Post</h1><p>body</p></article></body>");
        standardize_headings(&main_of(&doc), "My Post");

        let html = doc.html();
        assert!(
            !html.contains("My Post"),
            "demoted title heading must go: {html}"
        );
        assert!(html.contains("<p>body</p>"));
    }

    #[test]
    fn matches_titles_that_differ_only_in_typography() {
        let doc = Document::from(
            "<body><article><h2>Don\u{2019}t Panic\u{a0}\u{2014} Really</h2></article></body>",
        );
        standardize_headings(&main_of(&doc), "Don't  Panic -   really");

        assert!(
            !doc.html().contains("Panic"),
            "smart quotes and dashes must fold away"
        );
    }

    #[test]
    fn subtracts_permalink_anchor_text_before_comparing() {
        let doc = Document::from(
            r#"<body><article>
               <h2>Introduction<a class="anchor-link" href="/x">¶</a></h2>
               </article></body>"#,
        );
        standardize_headings(&main_of(&doc), "Introduction");

        assert!(
            !doc.html().contains("Introduction"),
            "heading + permalink still matches"
        );
    }

    #[test]
    fn does_not_subtract_permalinks_that_are_not_adjacent() {
        // Upstream concatenates every permalink anchor's text into one needle and hands it to
        // `String.replace`, so two anchors split by the heading text subtract nothing at all.
        // A port that stripped each anchor's text separately would delete this heading.
        let doc = Document::from(
            r##"<body><article><h2><a href="#a">#</a>Intro<a href="#b">¶</a></h2></article></body>"##,
        );
        standardize_headings(&main_of(&doc), "Intro");

        assert!(doc.html().contains("Intro"), "upstream keeps this heading");
    }

    #[test]
    fn link_emoji_is_not_a_permalink_glyph() {
        // Upstream's character class is not `u`-flagged, so 🔗 (a surrogate pair) never matches
        // `^[...]$`. The anchor is therefore ordinary link text and the heading stays.
        let doc =
            Document::from(r#"<body><article><h2>Intro<a href="/x">🔗</a></h2></article></body>"#);
        standardize_headings(&main_of(&doc), "Intro");

        assert!(
            doc.html().contains("Intro"),
            "🔗 must not count as a permalink"
        );
    }

    #[test]
    fn an_empty_title_never_removes_a_heading() {
        let doc = Document::from("<body><article><h2></h2><p>body</p></article></body>");
        standardize_headings(&main_of(&doc), "   ");

        assert!(
            doc.html().contains("<h2></h2>"),
            "falsy title must not match an empty h2"
        );
    }

    #[test]
    fn only_the_first_h2_is_considered() {
        let doc =
            Document::from("<body><article><h2>Intro</h2><h2>Repeat Me</h2></article></body>");
        standardize_headings(&main_of(&doc), "Repeat Me");

        assert!(
            doc.html().contains("Repeat Me"),
            "a later h2 is never removed"
        );
    }

    #[test]
    fn headings_outside_the_content_element_are_untouched() {
        let doc = Document::from("<body><h1>Site</h1><article><p>body</p></article></body>");
        standardize_headings(&main_of(&doc), "Site");

        assert!(
            doc.html().contains("<h1>Site</h1>"),
            "scoped to the content element"
        );
    }

    #[test]
    fn normalize_text_folds_typography_and_whitespace() {
        // NBSP collapses to a space rather than vanishing, as upstream's NBSP rule then `\s+`
        // collapse do -- so the dash stays separated from the "A".
        assert_eq!(normalize_text("  A\u{a0}\u{2014}B\u{2026}  "), "a -b...");
        assert_eq!(normalize_text("\u{feff}Title\u{feff}"), "title");
        assert_eq!(normalize_text("\u{201c}Quoted\u{201d}"), "\"quoted\"");
        assert_eq!(normalize_text("\t\n  "), "");
    }
}
