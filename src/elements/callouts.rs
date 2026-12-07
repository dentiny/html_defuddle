//! Port of `src/elements/callouts.ts` -- `createCallout`, `standardizeCallouts` (lines 1-138).
//!
//! Five unrelated conventions for "a titled box" -- Obsidian, GitHub's markdown alerts,
//! `aside.callout-*`, Hugo/Docsy admonitions and Bootstrap alerts -- are rewritten into the one
//! shape the markdown converter looks for: `div.callout[data-callout]` wrapping a
//! `.callout-title > .callout-title-inner` and a `.callout-content`.
//!
//! Three things about the order are load-bearing and are reproduced exactly:
//!
//! * Each group takes its own snapshot at the moment it runs, so a later group sees what an
//!   earlier one produced. The admonition group depends on this -- it skips anything already
//!   carrying `data-callout`.
//! * Within a group the snapshot is static (`Array.from(querySelectorAll(...))`), so an element
//!   is still processed after an earlier iteration moved it. Nested alerts rely on that: the
//!   outer one's children, the inner alert among them, are moved into the new callout rather
//!   than dropped, and the inner element is converted in its new home.
//! * The Obsidian group runs first and only *edits* elements; the other four *replace* them.
//!
//! The surprise worth flagging: the aside and admonition groups keep only the matched content
//! element's children. Anything else inside the aside -- a heading that is not inside
//! `.callout-content`, say -- goes away with the element it was replacing.

use dom_query::{Matcher, NodeRef, Selection};
use regex::Regex;
use std::sync::LazyLock;

use crate::dom::{class_name, compile};

/// Compile a selector literal from this file. A failure is a bug here, not bad input.
fn matcher(selector: &str) -> Matcher {
    compile(selector).expect("selector literal in callouts.rs must compile")
}

static OBSIDIAN_COLLAPSED: LazyLock<Matcher> =
    LazyLock::new(|| matcher(".callout.is-collapsed, .callout.is-collapsible"));
static CALLOUT_FOLD: LazyLock<Matcher> = LazyLock::new(|| matcher(".callout-fold"));
static CALLOUT_CONTENT: LazyLock<Matcher> = LazyLock::new(|| matcher(".callout-content"));
static CALLOUT_TITLE_INNER: LazyLock<Matcher> = LazyLock::new(|| matcher(".callout-title-inner"));
static MARKDOWN_ALERT: LazyLock<Matcher> = LazyLock::new(|| matcher(".markdown-alert"));
static MARKDOWN_ALERT_TITLE: LazyLock<Matcher> = LazyLock::new(|| matcher(".markdown-alert-title"));
static CALLOUT_ASIDE: LazyLock<Matcher> = LazyLock::new(|| matcher(r#"aside[class*="callout"]"#));
static ADMONITION: LazyLock<Matcher> = LazyLock::new(|| matcher(".admonition"));
static ADMONITION_TITLE: LazyLock<Matcher> = LazyLock::new(|| matcher(".admonition-title"));
static ADMONITION_CONTENT: LazyLock<Matcher> = LazyLock::new(|| matcher(".admonition-content"));
static DETAILS_CONTENT: LazyLock<Matcher> = LazyLock::new(|| matcher(".details-content"));
static BOOTSTRAP_ALERT: LazyLock<Matcher> = LazyLock::new(|| matcher(r#".alert[class*="alert-"]"#));
static ALERT_TITLE: LazyLock<Matcher> = LazyLock::new(|| matcher(".alert-heading, .alert-title"));

/// The admonition class names upstream recognises as a type, in upstream's order.
const ADMONITION_TYPES: [&str; 14] = [
    "info",
    "warning",
    "note",
    "tip",
    "danger",
    "caution",
    "important",
    "abstract",
    "success",
    "question",
    "failure",
    "bug",
    "example",
    "quote",
];

/// ECMAScript's `\s`, spelled out.
///
/// Rust's `\s` is the Unicode `White_Space` property, which differs at both ends: it includes
/// U+0085 (NEL), which JS does not, and excludes U+FEFF, which JS treats as whitespace.
const JS_SPACE: &str = concat!(
    r"[\t\n\x0B\x0C\r \u{a0}\u{1680}\u{2000}-\u{200a}",
    r"\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}\u{feff}]"
);

/// `/display\s*:\s*none\s*;?/gi` from line 63.
///
/// Spelled letter by letter rather than with `(?i)`: Rust's case-insensitivity is Unicode simple
/// case folding, so `(?i)s` also matches U+017F (long s) and `(?i)k` the Kelvin sign, where JS's
/// `i` flag without `u` refuses any fold that crosses the ASCII boundary.
static DISPLAY_NONE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        "[dD][iI][sS][pP][lL][aA][yY]{JS_SPACE}*:{JS_SPACE}*[nN][oO][nN][eE]{JS_SPACE}*;?"
    ))
    .unwrap()
});

/// Standardize callout elements from various sources.
///
/// Rewrites Obsidian callouts, GitHub markdown alerts, `aside.callout-*`, Hugo/Docsy admonitions
/// and Bootstrap alerts found *below* `element` into `div.callout[data-callout]`. Runs early in
/// the pipeline, before selector removal, so that `.alert` and friends are not stripped first.
///
/// # Arguments
///
/// * `element` - Subtree root. As with `querySelectorAll`, `element` itself is never matched:
///   calling this on a `.markdown-alert` converts its descendants and leaves it alone.
///
/// Mutates the document in place and returns nothing. Upstream's `if (!doc) return` guard has no
/// counterpart -- a `NodeRef` always carries its tree.
pub fn standardize_callouts(element: &NodeRef<'_>) {
    // Obsidian callouts (lines 43-71). Already in the target shape; collapsed ones just need
    // expanding so that removeHiddenElements does not strip their content later.
    for el in select(element, &OBSIDIAN_COLLAPSED) {
        let is_collapsed = el.has_class("is-collapsed");
        // `classList.remove` re-serializes the token set and so also drops duplicate tokens;
        // `remove_class` normalizes whitespace but keeps duplicates. Only observable for markup
        // like `class="callout callout is-collapsed"`.
        el.remove_class("is-collapsed is-collapsible");

        if !el.has_attr("data-callout-fold") {
            el.set_attr("data-callout-fold", if is_collapsed { "-" } else { "+" });
        }

        if let Some(fold) = select_first(&el, &CALLOUT_FOLD) {
            fold.remove_from_parent();
        }

        // A collapsed callout usually carries an inline display:none on its content, which
        // removeHiddenElements would take at face value.
        if let Some(content) = select_first(&el, &CALLOUT_CONTENT) {
            if let Some(style) = content.attr("style") {
                // `if (style)`: the empty string is falsy in JS, so `style=""` is left in place
                // rather than removed.
                if !style.is_empty() {
                    let stripped = DISPLAY_NONE.replace_all(&style, "");
                    let cleaned = js_trim(&stripped);
                    if cleaned.is_empty() {
                        content.remove_attr("style");
                    } else {
                        content.set_attr("style", cleaned);
                    }
                }
            }
        }
    }

    // GitHub markdown alerts (lines 73-87).
    for el in select(element, &MARKDOWN_ALERT) {
        let classes = class_name(&el);
        // Upstream's `c !== 'markdown-alert'` is dead weight -- a token starting with
        // `markdown-alert-` cannot equal `markdown-alert` -- but it is cheap to keep, and keeping
        // it means the two files line up token for token.
        //
        // `String.replace` with a string pattern replaces the *first* occurrence anywhere; since
        // the token starts with the prefix, that is exactly one strip from the front.
        let callout_type = classes
            .split_ascii_whitespace()
            .find(|c| c.starts_with("markdown-alert-") && *c != "markdown-alert")
            .and_then(|c| c.strip_prefix("markdown-alert-"))
            .unwrap_or("note");
        let title = capitalize_first(callout_type);

        // The icon/title element goes before the transfer, so it does not land in the content.
        if let Some(title_el) = select_first(&el, &MARKDOWN_ALERT_TITLE) {
            title_el.remove_from_parent();
        }

        replace_with_callout(&el, callout_type, &title, &el);
    }

    // Callout asides (lines 89-98). Note the selector matches any class *containing* "callout",
    // while the type comes only from a class starting with "callout-".
    for el in select(element, &CALLOUT_ASIDE) {
        let classes = class_name(&el);
        let callout_type = classes
            .split_ascii_whitespace()
            .find(|c| c.starts_with("callout-"))
            .and_then(|c| c.strip_prefix("callout-"))
            .unwrap_or("note");
        let title = capitalize_first(callout_type);

        let content = select_first(&el, &CALLOUT_CONTENT).unwrap_or(el);
        replace_with_callout(&el, callout_type, &title, &content);
    }

    // Hugo/Docsy admonitions (lines 100-121).
    for el in select(element, &ADMONITION) {
        // "Skip if already processed as a callout". `getAttribute` returns `""` for an empty
        // attribute, which is falsy -- so `data-callout=""` does *not* count as processed.
        if el.attr("data-callout").is_some_and(|v| !v.is_empty()) {
            continue;
        }

        let classes = class_name(&el);
        let callout_type = classes
            .split_ascii_whitespace()
            .find(|c| ADMONITION_TYPES.contains(c))
            .unwrap_or("note");

        // The title text is read before the title element is removed, and the content element is
        // looked up after -- upstream's order, and it matters when one element is both.
        let title_el = select_first(&el, &ADMONITION_TITLE);
        let title = title_el
            .map(|t| js_trim(&t.text()).to_string())
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| capitalize_first(callout_type));
        if let Some(t) = title_el {
            t.remove_from_parent();
        }

        let content = select_first(&el, &ADMONITION_CONTENT)
            .or_else(|| select_first(&el, &DETAILS_CONTENT))
            .unwrap_or(el);

        replace_with_callout(&el, callout_type, &title, &content);
    }

    // Bootstrap alerts (lines 123-137). Unlike the admonition group, this one has no
    // already-a-callout guard.
    for el in select(element, &BOOTSTRAP_ALERT) {
        let classes = class_name(&el);
        let callout_type = classes
            .split_ascii_whitespace()
            .find(|c| c.starts_with("alert-") && *c != "alert-dismissible")
            .and_then(|c| c.strip_prefix("alert-"))
            .unwrap_or("note");

        // A selector list; `querySelector` returns the first match in *document* order, not the
        // first match of the first selector.
        let title_el = select_first(&el, &ALERT_TITLE);
        let title = title_el
            .map(|t| js_trim(&t.text()).to_string())
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| capitalize_first(callout_type));
        if let Some(t) = title_el {
            t.remove_from_parent();
        }

        replace_with_callout(&el, callout_type, &title, &el);
    }
}

/// Build a standardized callout from `content_source` and put it where `el` is.
///
/// # Arguments
///
/// * `el` - The element being standardized. It is removed from the document.
/// * `callout_type` - Value for `data-callout`.
/// * `title` - Text content of `.callout-title-inner`, inserted as text and escaped on output.
/// * `content_source` - Element whose child nodes are *moved* (never cloned) into
///   `.callout-content`. Often `el` itself; when it is a descendant of `el`, everything else
///   under `el` is discarded with `el`.
///
/// This is upstream's `createCallout` plus the caller's `el.replaceWith(...)` in one function.
/// They cannot be separated here: `dom_query` has no detached-element constructor, so new markup
/// must be parsed into a node that is already in the tree. The callout is therefore staged as
/// `el`'s first child, moved into `el`'s own position, filled, and only then is `el` dropped --
/// the reverse of upstream's fill-then-insert. Nothing observes the document in between and the
/// end state is identical, including the parentless case: upstream's `replaceWith` is a no-op for
/// a detached `el`, and `insert_before` on a parentless node likewise leaves the callout
/// detached, content and all.
fn replace_with_callout(
    el: &NodeRef<'_>,
    callout_type: &str,
    title: &str,
    content_source: &NodeRef<'_>,
) {
    // Attribute order follows upstream's statement order -- `data-callout` is set before
    // `className` -- so that the serialized output can be diffed against the Node implementation.
    let skeleton = format!(
        concat!(
            r#"<div data-callout="{}" class="callout">"#,
            r#"<div class="callout-title"><div class="callout-title-inner"></div></div>"#,
            r#"<div class="callout-content"></div></div>"#,
        ),
        escape_attr(callout_type)
    );

    el.prepend_html(skeleton);
    let Some(callout) = el.first_child() else {
        return;
    };
    el.insert_before(&callout.id);

    if let Some(title_inner) = select_first(&callout, &CALLOUT_TITLE_INNER) {
        // `textContent = title`: one text node holding the raw string, escaped on serialization.
        title_inner.set_text(title);
    }

    if let Some(content_div) = select_first(&callout, &CALLOUT_CONTENT) {
        // `transferContent`: the target is already empty, so its `replaceChildren()` is a no-op,
        // and the source's children are *moved* in order. `children()` is a snapshot, which it
        // has to be -- `append_child` unlinks each node from the sibling chain that a live
        // iteration would be walking.
        for child in content_source.children() {
            content_div.append_child(&child.id);
        }
    }

    el.remove_from_parent();
}

/// `element.querySelectorAll(selector)`: descendants of `root` only, as a snapshot.
fn select<'a>(root: &NodeRef<'a>, matcher: &Matcher) -> Vec<NodeRef<'a>> {
    Selection::from(*root)
        .select_matcher(matcher)
        .nodes()
        .to_vec()
}

/// `element.querySelector(selector)`: the first matching descendant in document order.
fn select_first<'a>(root: &NodeRef<'a>, matcher: &Matcher) -> Option<NodeRef<'a>> {
    Selection::from(*root)
        .select_single_matcher(matcher)
        .nodes()
        .first()
        .copied()
}

/// `s.charAt(0).toUpperCase() + s.slice(1)`.
///
/// JS indexes UTF-16 code units: when the first character is outside the BMP, `charAt(0)` is half
/// a surrogate pair, uppercasing a lone surrogate does nothing, and `slice(1)` puts the pair back
/// together -- the string returns unchanged. Rust would uppercase such a character, so that case
/// is short-circuited to keep the two implementations byte-identical.
fn capitalize_first(s: &str) -> String {
    match s.chars().next() {
        None => String::new(),
        Some(first) if first as u32 > 0xffff => s.to_string(),
        Some(first) => {
            let mut out: String = first.to_uppercase().collect();
            out.push_str(&s[first.len_utf8()..]);
            out
        }
    }
}

/// `String.prototype.trim()`.
///
/// Not `str::trim`: that strips U+0085 (NEL), which JS keeps, and keeps U+FEFF, which JS strips.
/// Both turn up in scraped markup, and the difference decides whether a title reads as empty and
/// falls back to the capitalized callout type.
fn js_trim(s: &str) -> &str {
    s.trim_matches(is_js_whitespace)
}

/// The characters covered by ECMAScript's `WhiteSpace` and `LineTerminator` productions.
fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{9}'
            | '\u{a}'
            | '\u{b}'
            | '\u{c}'
            | '\u{d}'
            | '\u{20}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'
            ..='\u{200a}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202f}'
                | '\u{205f}'
                | '\u{3000}'
                | '\u{feff}'
    )
}

/// Escape `value` for use inside a double-quoted attribute in a parsed fragment.
///
/// A class token can hold a quote (`class='alert alert-"x"'`), and the type is taken straight
/// from one, so the skeleton would otherwise be a parse error rather than an attribute.
fn escape_attr(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    /// Runs the pass over `<body>`, as the pipeline does over the main-content element.
    fn run(html: &str) -> Document {
        let doc = Document::from(html);
        let body = doc.body().expect("body");
        standardize_callouts(&body);
        doc
    }

    #[test]
    fn github_alert_becomes_a_callout_in_upstreams_attribute_order() {
        let doc = run(r#"<body><div class="markdown-alert markdown-alert-warning">
               <p class="markdown-alert-title">Warning</p><p>Body</p></div></body>"#);
        let callout = doc.select(".callout").nodes()[0].html().to_string();
        assert!(
            callout.starts_with(r#"<div data-callout="warning" class="callout">"#),
            "data-callout is set before className upstream: {callout}"
        );
        assert!(callout.contains(
            r#"<div class="callout-title"><div class="callout-title-inner">Warning</div></div>"#
        ));
        assert!(callout.contains(r#"<div class="callout-content">"#));
        assert!(callout.contains("<p>Body</p>"));
        // The title element is removed before the transfer, so it must not be in the content.
        assert!(!callout.contains("markdown-alert-title"));
        assert!(!doc.html().contains("markdown-alert markdown-alert-warning"));
    }

    #[test]
    fn obsidian_collapsed_callout_is_expanded_in_place() {
        let doc = run(
            r#"<body><div class="callout is-collapsed" data-callout="note">
               <div class="callout-title">T<div class="callout-fold">v</div></div>
               <div class="callout-content" style="display: none;">Body</div></div></body>"#,
        );
        let el = doc.select("[data-callout]").nodes()[0];
        assert_eq!(el.attr("data-callout-fold").unwrap().to_string(), "-");
        assert_eq!(el.attr("class").unwrap().to_string(), "callout");
        assert!(doc.select(".callout-fold").is_empty(), "fold arrow removed");
        let content = doc.select(".callout-content").nodes()[0];
        assert!(!content.has_attr("style"), "display:none must not survive");
        assert!(content.text().contains("Body"));
    }

    #[test]
    fn collapsible_but_not_collapsed_folds_open() {
        let doc = run(r#"<body><div class="callout is-collapsible">x</div></body>"#);
        let el = doc.select(".callout").nodes()[0];
        assert_eq!(el.attr("data-callout-fold").unwrap().to_string(), "+");
    }

    #[test]
    fn existing_fold_state_is_not_overwritten() {
        let doc =
            run(r#"<body><div class="callout is-collapsed" data-callout-fold="+">x</div></body>"#);
        let el = doc.select(".callout").nodes()[0];
        assert_eq!(el.attr("data-callout-fold").unwrap().to_string(), "+");
    }

    #[test]
    fn only_the_display_none_declaration_is_stripped_from_the_style() {
        let doc = run(r#"<body><div class="callout is-collapsed">
               <div class="callout-content" style="DISPLAY : none ; color: red">x</div>
               </div></body>"#);
        let content = doc.select(".callout-content").nodes()[0];
        assert_eq!(content.attr("style").unwrap().to_string(), "color: red");
    }

    #[test]
    fn aside_keeps_only_its_callout_content() {
        let doc = run(r#"<body><aside class="callout-warning"><h3>Heading</h3>
               <div class="callout-content"><p>Keep</p></div></aside></body>"#);
        let callout = doc.select(".callout").nodes()[0];
        assert_eq!(callout.attr("data-callout").unwrap().to_string(), "warning");
        assert_eq!(
            doc.select(".callout-title-inner").text().to_string(),
            "Warning"
        );
        assert!(doc.html().contains("<p>Keep</p>"));
        // Surprising but upstream: anything outside .callout-content goes with the aside.
        assert!(!doc.html().contains("Heading"));
    }

    #[test]
    fn admonition_takes_its_title_from_the_title_element() {
        let doc = run(
            r#"<body><div class="admonition tip"><p class="admonition-title"> Pro tip </p>
               <div class="admonition-content"><p>Body</p></div></div></body>"#,
        );
        assert_eq!(doc.select(".callout").length(), 1);
        let callout = doc.select(".callout").nodes()[0];
        assert_eq!(callout.attr("data-callout").unwrap().to_string(), "tip");
        assert_eq!(
            doc.select(".callout-title-inner").text().to_string(),
            "Pro tip"
        );
        assert!(doc
            .select(".callout-content")
            .html()
            .contains("<p>Body</p>"));
    }

    #[test]
    fn admonition_falls_back_to_details_content_then_to_itself() {
        let doc = run(
            r#"<body><div class="admonition danger"><div class="details-content">D</div></div>
               <div class="admonition">Bare</div></body>"#,
        );
        let callouts = doc.select(".callout");
        assert_eq!(callouts.length(), 2);
        assert_eq!(
            callouts.nodes()[0]
                .attr("data-callout")
                .unwrap()
                .to_string(),
            "danger"
        );
        assert_eq!(
            doc.select(".callout-content").nodes()[0].text().to_string(),
            "D"
        );
        assert_eq!(
            callouts.nodes()[1]
                .attr("data-callout")
                .unwrap()
                .to_string(),
            "note"
        );
        assert_eq!(
            doc.select(".callout-content").nodes()[1].text().to_string(),
            "Bare"
        );
    }

    #[test]
    fn admonition_skips_a_non_empty_data_callout_but_not_an_empty_one() {
        let doc = run(
            r#"<body><div class="admonition info" data-callout="info">Already</div>
               <div class="admonition info" data-callout="">Falsy</div></body>"#,
        );
        // `getAttribute('data-callout')` is `""` for the second, which is falsy in JS, so only
        // the first is skipped.
        assert_eq!(doc.select(".callout").length(), 1);
        assert_eq!(
            doc.select(".callout-content").text().to_string(),
            "Falsy",
            "the empty attribute must not be read as already-processed"
        );
        assert!(doc.html().contains("Already"));
    }

    #[test]
    fn bootstrap_alert_uses_alert_heading_and_ignores_the_dismissible_class() {
        let doc = run(r#"<body><div class="alert alert-danger alert-dismissible">
               <h4 class="alert-heading">Careful</h4><p>text</p></div></body>"#);
        let callout = doc.select(".callout").nodes()[0];
        assert_eq!(callout.attr("data-callout").unwrap().to_string(), "danger");
        assert_eq!(
            doc.select(".callout-title-inner").text().to_string(),
            "Careful"
        );
        assert!(doc
            .select(".callout-content")
            .html()
            .contains("<p>text</p>"));
        assert!(!doc.html().contains("alert-heading"));
    }

    #[test]
    fn a_whitespace_only_title_falls_back_to_the_type() {
        let doc = run(
            r#"<body><div class="alert alert-info"><span class="alert-title">  </span>x</div>
               </body>"#,
        );
        assert_eq!(
            doc.select(".callout-title-inner").text().to_string(),
            "Info"
        );
    }

    #[test]
    fn a_next_line_only_title_is_kept_because_js_trim_does_not_strip_it() {
        // The naive port fails here: Rust's `str::trim` strips U+0085 (NEL), leaving "", which
        // would fall back to "Note". JS's `trim` leaves NEL alone, so the title is the NEL
        // itself. U+FEFF goes the other way -- JS strips it, Rust does not.
        let doc = run(
            "<body><div class=\"admonition note\"><p class=\"admonition-title\">\u{85}</p>\
             <p>b</p></div><div class=\"admonition tip\"><p class=\"admonition-title\">\u{feff}\
             </p><p>b</p></div></body>",
        );
        let titles = doc.select(".callout-title-inner");
        assert_eq!(titles.nodes()[0].text().to_string(), "\u{85}");
        assert_eq!(titles.nodes()[1].text().to_string(), "Tip");
    }

    #[test]
    fn the_root_element_itself_is_never_converted() {
        // `element.querySelectorAll` does not match `element`. A port that reached for a
        // document-wide select would convert this and change what the caller was handed.
        let doc = Document::from(
            r#"<body><div class="markdown-alert markdown-alert-note">x</div></body>"#,
        );
        let alert = doc.select(".markdown-alert").nodes()[0];
        standardize_callouts(&alert);
        assert!(doc.select(".callout").is_empty());
        assert!(doc.html().contains("markdown-alert-note"));
    }

    #[test]
    fn a_nested_alert_survives_its_parent_being_replaced() {
        // The static-snapshot case: the inner alert is collected up front, then moved into the
        // outer callout's content by the outer iteration, and converted where it now lives.
        let doc = run(r#"<body><div class="markdown-alert markdown-alert-note">
               <div class="markdown-alert markdown-alert-tip"><p>x</p></div></div></body>"#);
        let callouts = doc.select(".callout");
        assert_eq!(callouts.length(), 2);
        assert_eq!(
            callouts.nodes()[0]
                .attr("data-callout")
                .unwrap()
                .to_string(),
            "note"
        );
        assert_eq!(
            callouts.nodes()[1]
                .attr("data-callout")
                .unwrap()
                .to_string(),
            "tip"
        );
        assert_eq!(doc.select(".callout .callout").length(), 1, "still nested");
        assert!(doc.html().contains("<p>x</p>"));
    }

    #[test]
    fn a_bare_type_suffix_yields_an_empty_type_and_title() {
        // `markdown-alert-` matches the `startsWith` test, so the type is "" rather than "note".
        let doc = run(r#"<body><div class="markdown-alert markdown-alert-">x</div></body>"#);
        let callout = doc.select(".callout").nodes()[0];
        assert_eq!(callout.attr("data-callout").unwrap().to_string(), "");
        assert_eq!(doc.select(".callout-title-inner").text().to_string(), "");
    }

    #[test]
    fn markup_in_a_title_is_escaped_not_reparsed() {
        let doc = run(
            r#"<body><div class="admonition note"><p class="admonition-title">A &amp; B &lt;i&gt;
               </p>x</div></body>"#,
        );
        let inner = doc.select(".callout-title-inner");
        assert_eq!(inner.text().to_string(), "A & B <i>");
        assert!(inner.html().contains("A &amp; B &lt;i&gt;"));
        // textContent, not innerHTML: no element may be created from the title text.
        assert!(doc.select(".callout-title-inner i").is_empty());
    }

    #[test]
    fn an_aside_without_a_type_class_defaults_to_note() {
        // The selector matches any class containing "callout"; only a `callout-` prefix names a
        // type, so this one falls through to the default.
        let doc = run(r#"<body><aside class="mycallout">body</aside></body>"#);
        let callout = doc.select(".callout").nodes()[0];
        assert_eq!(callout.attr("data-callout").unwrap().to_string(), "note");
        assert_eq!(
            doc.select(".callout-title-inner").text().to_string(),
            "Note"
        );
        assert_eq!(
            doc.select(".callout-content").text().to_string(),
            "body",
            "with no .callout-content the aside itself is the content source"
        );
    }
}
