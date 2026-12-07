//! Port of `elements/headings.ts` -- `removePermalinkAnchors`, `isPermalinkAnchor` and the
//! `headingRules` entry of `ELEMENT_STANDARDIZATION_RULES`.
//!
//! Lives under `standardize/` rather than in an `elements/` module because `standardizeContent`
//! is the only caller of all three.

use dom_query::{Matcher, NodeId, NodeRef, Selection};
use std::sync::LazyLock;

use crate::constants::ALLOWED_ATTRIBUTES;
use crate::dom::{class_name, compile, tag_name};
use crate::elements::math::JS_WS_CHARS;

use super::headings::js_trim;

static HEADING_ANCHORS: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    compile("h1 a, h2 a, h3 a, h4 a, h5 a, h6 a, a.permalink, a.anchor-link, a.heading-anchor")
});
static HEADINGS: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("h1, h2, h3, h4, h5, h6"));
static ANY_ELEMENT: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("*"));
static ANCHOR: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("a"));

/// The single-character permalink markers upstream's `/^[#¶§🔗\u{feff}]$/` can actually match.
///
/// Two members of that class are unreachable and are therefore absent here. The regex has no `u`
/// flag, so 🔗 (U+1F517) sits in it as two UTF-16 code units and `^...$` can only ever match one;
/// and U+FEFF is stripped by the `trim()` that runs first, leaving the empty string, which the
/// class does not match either. Both were verified against the installed upstream build. Keeping
/// them would make this port strictly more eager than the original.
const PERMALINK_SYMBOLS: [&str; 3] = ["#", "¶", "§"];

/// True when `node` is a heading permalink rather than a real link.
pub fn is_permalink_anchor(node: &NodeRef<'_>) -> bool {
    if tag_name(node) != "a" {
        return false;
    }

    if node.attr("href").is_some_and(|h| h.starts_with('#')) {
        return true;
    }
    if node
        .attr("title")
        .is_some_and(|t| t.to_lowercase().contains("permalink"))
    {
        return true;
    }

    let class = class_name(node).to_lowercase();
    if class.contains("permalink")
        || class.contains("heading-anchor")
        || class.contains("anchor-link")
    {
        return true;
    }

    // `js_trim` rather than `str::trim`: U+0085 is Unicode whitespace but not JavaScript
    // whitespace, so upstream leaves it around the glyph and the anchored class fails to match.
    let text = node.text();
    PERMALINK_SYMBOLS.contains(&js_trim(&text))
}

/// Remove permalink anchors from headings and definition terms.
///
/// Returns the number removed.
pub fn remove_permalink_anchors(element: &NodeRef<'_>) -> usize {
    let Some(matcher) = HEADING_ANCHORS.as_ref() else {
        return 0;
    };

    let doomed: Vec<_> = Selection::from(*element)
        .select_matcher(matcher)
        .nodes()
        .iter()
        .filter(|n| is_permalink_anchor(n))
        .copied()
        .collect();

    let count = doomed.len();
    for link in doomed {
        link.remove_from_parent();
    }
    count
}

/// True for the in-heading chrome upstream's `isHeadingNavElement` recognises.
///
/// `classList.contains` is an exact, case-sensitive token test, so `class="anchor-wrap"` is not a
/// match while the substring tests inside [`is_permalink_anchor`] are.
fn is_heading_nav_element(node: &NodeRef<'_>) -> bool {
    let tag = tag_name(node);
    if tag == "button" {
        return true;
    }
    if tag == "a" && is_permalink_anchor(node) {
        return true;
    }
    let class = class_name(node);
    if class
        .split_ascii_whitespace()
        .any(|c| c == "anchor" || c == "permalink-widget")
    {
        return true;
    }
    if tag != "span" && tag != "div" {
        return false;
    }
    ANCHOR.as_ref().is_some_and(|m| {
        Selection::from(*node)
            .select_matcher(m)
            .nodes()
            .iter()
            .any(is_permalink_anchor)
    })
}

/// Flatten every heading under `element` to plain text, dropping its navigation chrome.
///
/// A port of the sole rule in `headingRules`. Upstream rebuilds the heading as a fresh element
/// carrying only [`ALLOWED_ATTRIBUTES`] and a single text node, which is why ordinary links
/// inside a heading lose their `href` -- `<h2>2. <a href="...">Second</a></h2>` becomes
/// `<h2>2. Second</h2>`, not a heading containing a link. That is the visible difference on
/// pages whose headings are link lists, and it is upstream's behaviour, not an accident.
///
/// Rebuilding in place is equivalent to upstream's `createElement` + `replaceWith`: the tag name
/// is unchanged, `retain_attrs` leaves exactly the attributes the copy loop would have kept, in
/// the same order, and the content is replaced wholesale either way.
///
/// Returns the number of headings rewritten, mirroring upstream's `processedCount`.
pub fn apply_heading_rules(element: &NodeRef<'_>) -> usize {
    apply_heading_rules_with(element, false)
}

/// [`apply_heading_rules`], keeping each `<math>` in a heading as markup when `keep_formulas` says so
/// (`Divergences::convert_mathml`). Upstream's rebuild writes the heading as one text node, and the maths rule, which
/// runs before it, has by then made every formula in it a `<math>`: its TeX, or its MathML's tokens, became bare text
/// in the heading (`Solve x^2-5x+6=0` for a question title). Under the switch the heading keeps its text and its
/// formulas, each `<math>` where it stood, which the markdown step writes delimited; the rest is rebuilt as upstream
/// rebuilds it, trimmed at both ends, chrome and links gone.
pub fn apply_heading_rules_with(element: &NodeRef<'_>, keep_formulas: bool) -> usize {
    let (Some(headings), Some(any)) = (HEADINGS.as_ref(), ANY_ELEMENT.as_ref()) else {
        return 0;
    };

    let mut processed = 0usize;
    for heading in Selection::from(*element).select_matcher(headings).nodes() {
        // Upstream's fast path: with no element children there is no chrome to strip, so the
        // heading is just its own trimmed text.
        if heading.element_children().is_empty() {
            let text = heading.text();
            heading.set_text(js_trim(&text));
            heading.retain_attrs(ALLOWED_ATTRIBUTES);
            processed += 1;
            continue;
        }

        // Upstream's `navigationText` is a `Map` keyed by element, so a repeated key keeps its
        // original position and only updates its value -- which is what the fallback below reads
        // when the heading turns out to be nothing but chrome.
        let mut navigation_text: Vec<(NodeId, String)> = Vec::new();
        let mut doomed = Vec::new();

        for child in Selection::from(*heading).select_matcher(any).nodes() {
            if !is_heading_nav_element(child) {
                continue;
            }
            let child_text = js_trim(&child.text()).to_string();
            map_set(&mut navigation_text, child.id, &child_text);

            // A wrapper whose entire text is this child's is chrome too, and its text stands in
            // for the child's if the heading ends up empty.
            if let Some(parent) = child.parent().filter(|p| p.is_element()) {
                let parent_text = parent.text();
                if parent.id != heading.id && js_trim(&parent_text) == child_text {
                    map_set(&mut navigation_text, parent.id, &child_text);
                }
            }

            doomed.push(*child);
        }

        for child in doomed {
            child.remove_from_parent();
        }

        if keep_formulas {
            if let Some(markup) = text_keeping_formulas(heading) {
                heading.set_html(markup);
                heading.retain_attrs(ALLOWED_ATTRIBUTES);
                processed += 1;
                continue;
            }
        }

        let remaining = heading.text();
        let mut text = js_trim(&remaining).to_string();
        if text.is_empty() {
            if let Some((_, first)) = navigation_text.first() {
                text = first.clone();
            }
        }

        heading.set_text(text.as_str());
        heading.retain_attrs(ALLOWED_ATTRIBUTES);
        processed += 1;
    }

    processed
}

/// A heading's content as upstream's rebuild writes it, one text trimmed at both ends, but with each `<math>` kept as
/// markup where it stood; `None` when the heading holds no `<math>`.
fn text_keeping_formulas(heading: &NodeRef<'_>) -> Option<String> {
    enum Piece {
        Text(String),
        Math(String),
    }
    let mut pieces: Vec<Piece> = Vec::new();
    let mut stack: Vec<NodeRef<'_>> = heading.children().into_iter().rev().collect();
    while let Some(node) = stack.pop() {
        if node.is_text() {
            match pieces.last_mut() {
                Some(Piece::Text(text)) => text.push_str(&node.text()),
                _ => pieces.push(Piece::Text(node.text().to_string())),
            }
        } else if node.is_element() {
            if tag_name(&node) == "math" {
                pieces.push(Piece::Math(node.html().to_string()));
            } else {
                stack.extend(node.children().into_iter().rev());
            }
        }
    }
    if !pieces.iter().any(|piece| matches!(piece, Piece::Math(_))) {
        return None;
    }
    let last = pieces.len() - 1;
    let mut markup = String::new();
    for (at, piece) in pieces.iter().enumerate() {
        match piece {
            Piece::Math(math) => markup.push_str(math),
            Piece::Text(text) => {
                let text = match (at == 0, at == last) {
                    (true, true) => js_trim(text),
                    (true, false) => text.trim_start_matches(JS_WS_CHARS),
                    (false, true) => text.trim_end_matches(JS_WS_CHARS),
                    (false, false) => text.as_str(),
                };
                markup.push_str(&escape_text(text));
            }
        }
    }
    Some(markup)
}

/// Text escaped for markup.
fn escape_text(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// `Map.prototype.set`: update in place if the key is present, otherwise append.
fn map_set(map: &mut Vec<(NodeId, String)>, key: NodeId, value: &str) {
    match map.iter_mut().find(|(k, _)| *k == key) {
        Some(entry) => entry.1 = value.to_string(),
        None => map.push((key, value.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    fn anchor(html: &str) -> bool {
        let doc = Document::from(html);
        is_permalink_anchor(&doc.select("a").nodes()[0])
    }

    /// Run the heading rules over a `<body>` fragment and hand back the serialized body.
    fn rules(html: &str) -> String {
        let doc = Document::from(html);
        let body = doc.select("body").nodes()[0];
        apply_heading_rules(&body);
        doc.select("body").inner_html().to_string()
    }

    #[test]
    fn fragment_hrefs_titles_and_classes_are_permalinks() {
        assert!(anchor(r##"<a href="#sec">link</a>"##));
        assert!(anchor(r#"<a title="Permalink to this heading">x</a>"#));
        assert!(anchor(r#"<a class="heading-anchor">x</a>"#));
        assert!(anchor(r#"<a class="anchor-link">x</a>"#));
    }

    #[test]
    fn a_lone_glyph_is_a_permalink_but_a_glyph_plus_text_is_not() {
        assert!(anchor(r#"<a href="/x">¶</a>"#));
        // Upstream anchors the regex, so "## " or "#top" are ordinary links.
        assert!(!anchor(r#"<a href="/x">##</a>"#));
        assert!(!anchor(r#"<a href="/x">§ Section</a>"#));
    }

    #[test]
    fn glyphs_upstreams_regex_cannot_reach_are_not_permalinks() {
        // Verified against the installed upstream build: both return false there. 🔗 is a
        // surrogate pair in a non-`u` character class, and U+FEFF is trimmed away before the
        // test runs.
        assert!(!anchor(r#"<a href="/x">🔗</a>"#));
        assert!(!anchor("<a href=\"/x\">\u{feff}</a>"));
    }

    #[test]
    fn u0085_around_a_glyph_defeats_the_match_as_it_does_upstream() {
        // JavaScript's `trim` does not strip U+0085; Rust's does. Trimming it would make this
        // anchor a permalink here and not upstream.
        assert!(!anchor("<a href=\"/x\">\u{85}#\u{85}</a>"));
    }

    #[test]
    fn ordinary_outbound_links_survive() {
        assert!(!anchor(r#"<a href="https://example.com">Read more</a>"#));
    }

    #[test]
    fn only_anchors_inside_headings_are_swept() {
        let doc = Document::from(
            r##"<div id="c"><h2><a href="#h">¶</a>Title</h2><p><a href="#foot">note</a></p></div>"##,
        );
        let root = doc.select("#c").nodes()[0];
        assert_eq!(remove_permalink_anchors(&root), 1);
        // The paragraph's fragment link is not under a heading and is not selected at all.
        assert!(doc.html().contains("note"));
        assert!(!doc.html().contains('¶'));
    }

    #[test]
    fn a_heading_is_flattened_to_its_trimmed_text() {
        assert_eq!(rules("<h3>  spaced  out  </h3>"), "<h3>spaced  out</h3>");
        assert_eq!(
            rules("<h3><em>Emphasis</em> and <b>bold</b></h3>"),
            "<h3>Emphasis and bold</h3>"
        );
    }

    #[test]
    fn an_ordinary_link_in_a_heading_loses_its_href() {
        // Not a permalink -- the fragment is on the *target*, not the start of the href -- yet
        // upstream still flattens it, because the rule rebuilds the heading from text alone.
        assert_eq!(
            rules(r#"<h2>2. <a href="https://e.com/i/4#n">Second</a></h2>"#),
            "<h2>2. Second</h2>"
        );
    }

    #[test]
    fn a_permalink_anchor_is_dropped_and_the_heading_text_kept() {
        assert_eq!(
            rules(
                r##"<h2 id="s">5. Fifth<a class="headerlink" href="#s" title="Permanent link">#</a></h2>"##
            ),
            "<h2>5. Fifth</h2>"
        );
    }

    #[test]
    fn a_heading_that_is_only_chrome_falls_back_to_the_chrome_text() {
        // Everything is removed, so upstream reinstates the first recorded navigation text --
        // and drops `class`, which is not an allowed attribute, while keeping `dir`.
        assert_eq!(
            rules(r##"<h2 dir="rtl" class="c"><a href="#x">#</a></h2>"##),
            r#"<h2 dir="rtl">#</h2>"#
        );
        assert_eq!(rules("<h2><button>X</button></h2>"), "<h2>X</h2>");
    }

    #[test]
    fn a_span_wrapping_a_permalink_is_chrome_too() {
        assert_eq!(
            rules(r##"<h3><span><a href="#y">jump</a></span>Tail</h3>"##),
            "<h3>Tail</h3>"
        );
    }

    /// Under `keep_formulas` a heading keeps each `<math>` where it stood, its text rebuilt around them and trimmed,
    /// its links and chrome gone as upstream sends them; upstream writes the `<math>`'s text, bare TeX or MathML
    /// tokens, into one text node. A heading without a formula is rebuilt as upstream rebuilds it.
    #[test]
    fn a_heading_keeps_its_formulas_when_asked() {
        let math = r#"<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline" data-latex="x^2 &lt; 4">x^2 &lt; 4</math>"#;
        let html = format!(
            r##"<h2 id="q"> Solve <a href="/t">for {math}</a> &amp; plot<a class="headerlink" href="#q">#</a> </h2>"##
        );
        let keep = |html: &str| {
            let doc = Document::from(html);
            let body = doc.select("body").nodes()[0];
            apply_heading_rules_with(&body, true);
            doc.select("body").inner_html().to_string()
        };
        assert_eq!(keep(&html), format!("<h2>Solve for {math} &amp; plot</h2>"));
        assert_eq!(rules(&html), "<h2>Solve for x^2 &lt; 4 &amp; plot</h2>");
        let display = r#"<math xmlns="http://www.w3.org/1998/Math/MathML" display="block" data-latex="a">a</math>"#;
        assert_eq!(
            keep(&format!("<h3><span>{display}</span></h3>")),
            format!("<h3>{display}</h3>")
        );
        assert_eq!(
            keep(r##"<h2 id="s">5. Fifth<a class="headerlink" href="#s">#</a></h2>"##),
            "<h2>5. Fifth</h2>"
        );
    }
}
