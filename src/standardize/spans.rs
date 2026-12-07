//! Port of `standardize.ts` -- convertDataAsSpans, convertBlockSpans (lines 658-697).
//!
//! Two passes that recover block structure encoded in spans. Both must run *before*
//! `stripUnwantedAttributes` and `unwrapBareSpans`, which is where upstream schedules them: the
//! first erases the `data-as`/`class`/`style` evidence these passes read, and the second then
//! dissolves the now-bare spans, taking the paragraph boundaries with them.
//!
//! Upstream builds a fresh element (`doc.createElement`), moves the span's children into it with
//! `transferContent`, and calls `replaceWith`. There is no owning `Document` handle in this
//! module, so [`retag`] renames the node in place and clears its attributes instead. The
//! observable tree is identical -- same tag, same children in the same order, same position, and
//! crucially *no attributes*, since upstream's replacement element is created empty and only the
//! children are transferred. Dropping the attributes is not incidental tidying; see [`retag`].
//!
//! Upstream logs a count via `logDebug`; both functions return it instead, as the other ported
//! passes do.

use dom_query::{Matcher, NodeRef, Selection};
use regex::Regex;
use std::sync::LazyLock;

use crate::dom::{class_name, compile};

static DATA_AS_SPAN: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("span[data-as]"));
static BLOCK_SPAN: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(r#"span[class*="block"], span[style*="block"]"#));

/// Upstream's `TW_BLOCK_RE`, transcribed. The hand-rolled boundaries are the point and are kept
/// verbatim rather than folded into `\b`: `\b` would also match the `block` inside `block-inline`
/// or `inline-block`, which are exactly the class names this pass must *not* act on.
static TW_BLOCK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?:^|\s)block(?:\s|$)").unwrap());

/// Upstream's `DISPLAY_BLOCK_RE`. Substring match, not anchored -- `display:inline-block` does
/// not match (the literal `:` before `block` is required), but `text-align:center;display:block`
/// does, which is the intent.
static DISPLAY_BLOCK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)display\s*:\s*block").unwrap());

/// Upstream's `DATA_AS_ALLOWED`. An allowlist rather than "any tag name", because `data-as` is
/// author-controlled and the value goes straight into a tag name.
const DATA_AS_ALLOWED: [&str; 9] = ["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote"];

/// Turn `span` into a `tag` element, discarding its attributes and keeping its children.
///
/// Stands in for upstream's `createElement` + `transferContent` + `replaceWith`. Renaming keeps
/// the node's identity, which is what makes the snapshot-then-iterate loops below safe for nested
/// spans: an inner span that upstream would carry over into the new parent is simply never moved.
///
/// The attribute clear is load-bearing, not hygiene. Upstream's replacement is a brand-new
/// element, so `class`, `style`, `id` and `data-as` are all gone by the time the later passes run
/// -- and those passes (wrapper flattening, the partial-selector removals) branch on class names.
/// A port that only renamed would leave a `<p class="promo">` where upstream has a bare `<p>`.
fn retag(span: &NodeRef<'_>, tag: &str) {
    span.rename(tag);
    span.remove_all_attrs();
}

/// Convert `<span data-as="<tag>">` elements under `root` into real elements of that tag.
///
/// Mintlify/MDX emits these when a logical paragraph contains block-level components, to sidestep
/// HTML's content model. Only the tags in `DATA_AS_ALLOWED` are honoured; any other value leaves
/// the span untouched. Returns the number of spans converted.
pub fn convert_data_as_spans(root: &NodeRef<'_>) -> usize {
    let Some(matcher) = DATA_AS_SPAN.as_ref() else {
        // A literal selector, so this is unreachable in practice; it keeps the pass inert rather
        // than panicking if the selector engine ever regresses.
        return 0;
    };

    // `Array.from(querySelectorAll(...))` is a snapshot taken before any mutation; `.to_vec()` is
    // the same snapshot. Document order, as upstream.
    let spans = Selection::from(*root)
        .select_matcher(matcher)
        .nodes()
        .to_vec();

    let mut converted = 0;
    for span in spans {
        // Upstream's `!span.parentNode` guard. Renaming never detaches anything, so this cannot
        // fire here -- kept because it is upstream's guard and costs nothing.
        if span.parent().is_none() {
            continue;
        }
        let Some(raw) = span.attr("data-as") else {
            continue;
        };
        // Lowercased but deliberately *not* trimmed, matching upstream: `data-as=" p "` is not
        // in the allowlist and so is left as a span.
        let target = raw.to_lowercase();
        if !DATA_AS_ALLOWED.contains(&target.as_str()) {
            continue;
        }

        // Note `li` in the allowlist: upstream will happily emit an `<li>` with no list around
        // it if the source says so. Ported as-is.
        retag(&span, &target);
        converted += 1;
    }
    converted
}

/// Convert spans styled as block-level paragraphs under `root` into `<p>` elements.
///
/// Some sites (Grokipedia, for one) render paragraphs as `<span class="block ...">` with
/// Tailwind. Those lose all structure once attributes are stripped and bare spans unwrapped, so
/// the block intent is promoted to a real `<p>` first. A span whose text is empty or whitespace
/// is skipped. Returns the number of spans converted.
pub fn convert_block_spans(root: &NodeRef<'_>) -> usize {
    let Some(matcher) = BLOCK_SPAN.as_ref() else {
        return 0;
    };

    // The selector is only a cheap prefilter -- `[class*="block"]` also catches `inline-block`,
    // `blockquote-body`, `block-xl`. The regexes below are what actually decide.
    let spans = Selection::from(*root)
        .select_matcher(matcher)
        .nodes()
        .to_vec();

    let mut converted = 0;
    for span in spans {
        if span.parent().is_none() {
            continue;
        }

        let style = span
            .attr("style")
            .map(|s| s.to_string())
            .unwrap_or_default();
        let is_block = TW_BLOCK.is_match(&class_name(&span)) || DISPLAY_BLOCK.is_match(&style);
        if !is_block {
            continue;
        }
        // Text, not children: upstream tests `textContent`, so a block span holding only an
        // `<img>` or an `<svg>` counts as empty and stays a span. Surprising, but ported as-is.
        if span.text().trim().is_empty() {
            continue;
        }

        retag(&span, "p");
        converted += 1;
    }
    converted
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    fn body(doc: &Document) -> NodeRef<'_> {
        doc.body().expect("parsed document has a body")
    }

    #[test]
    fn converts_allowed_data_as_targets() {
        let doc = Document::from(
            r#"<body><div><span data-as="h2">Title</span><span data-as="p">Text</span>
               <span data-as="blockquote">Quoted</span></div></body>"#,
        );
        assert_eq!(convert_data_as_spans(&body(&doc)), 3);
        assert_eq!(doc.select("h2").nodes()[0].text().to_string(), "Title");
        assert_eq!(doc.select("p").nodes()[0].text().to_string(), "Text");
        assert_eq!(doc.select("blockquote").length(), 1);
        assert!(doc.select("span").is_empty());
    }

    #[test]
    fn leaves_data_as_targets_outside_the_allowlist_alone() {
        let doc = Document::from(
            r#"<body><span data-as="div">a</span><span data-as="script">b</span>
               <span data-as="section">c</span></body>"#,
        );
        assert_eq!(convert_data_as_spans(&body(&doc)), 0);
        assert_eq!(doc.select("span").length(), 3);
    }

    #[test]
    fn lowercases_the_target_but_does_not_trim_it() {
        // `toLowerCase()` with no `trim()` is exactly what upstream does, so the padded value
        // misses the allowlist and survives as a span.
        let doc = Document::from(
            r#"<body><span data-as="H3">shout</span><span data-as=" p ">padded</span></body>"#,
        );
        assert_eq!(convert_data_as_spans(&body(&doc)), 1);
        assert_eq!(doc.select("h3").nodes()[0].text().to_string(), "shout");
        assert_eq!(doc.select("span").length(), 1);
    }

    #[test]
    fn drops_the_spans_attributes_when_converting() {
        // The case a naive port fails: upstream replaces the span with a *newly created* element
        // and moves only the children across, so nothing of `class`/`id`/`style`/`data-as`
        // survives. A rename-only port would hand the later class-driven passes a
        // `<p class="promo sidebar">` that upstream never shows them.
        let doc = Document::from(
            r#"<body><span data-as="p" class="promo sidebar" id="x" style="color:red">
               body text</span></body>"#,
        );
        assert_eq!(convert_data_as_spans(&body(&doc)), 1);
        let p = doc.select("p").nodes()[0];
        assert_eq!(p.text().trim(), "body text");
        assert!(p.attr("class").is_none(), "class must not survive");
        assert!(p.attr("id").is_none(), "id must not survive");
        assert!(p.attr("style").is_none(), "style must not survive");
        assert!(p.attr("data-as").is_none(), "data-as must not survive");
    }

    #[test]
    fn converts_nested_data_as_spans_and_preserves_inner_markup() {
        let doc = Document::from(
            r#"<body><span data-as="blockquote"><span data-as="p">inner <em>em</em></span>
               </span></body>"#,
        );
        assert_eq!(convert_data_as_spans(&body(&doc)), 2);
        assert_eq!(doc.select("blockquote > p > em").length(), 1);
        assert!(doc.select("span").is_empty());
    }

    #[test]
    fn converts_tailwind_block_spans_to_paragraphs() {
        let doc = Document::from(
            r#"<body><span class="block text-lg">First para</span>
               <span class="mt-4 block">Second para</span></body>"#,
        );
        assert_eq!(convert_block_spans(&body(&doc)), 2);
        assert_eq!(doc.select("p").length(), 2);
        assert!(doc.select("span").is_empty());
    }

    #[test]
    fn leaves_class_names_that_merely_contain_block_alone() {
        // The other case a naive port fails: all four match the `[class*="block"]` prefilter, and
        // none of them is a `display: block` utility. Upstream's `(?:^|\s)block(?:\s|$)` is what
        // separates them -- `\b` or a plain `contains("block")` would convert every one.
        let doc = Document::from(
            r#"<body><span class="inline-block">a</span><span class="block-xl">b</span>
               <span class="blockquote-body">c</span><span class="noblock">d</span></body>"#,
        );
        assert_eq!(convert_block_spans(&body(&doc)), 0);
        assert_eq!(doc.select("span").length(), 4);
    }

    #[test]
    fn the_prefilter_is_case_sensitive_even_though_the_regex_is_not() {
        // DISPLAY_BLOCK_RE carries the `i` flag, so it would match "DISPLAY : BLOCK" -- but the
        // span never reaches it. Upstream prefilters with `span[style*="block"]`, and CSS
        // attribute substring matching is case-sensitive without an explicit `i`, so an
        // uppercase style is invisible to the whole pass. Verified against linkedom: for
        // `<span style="DISPLAY : BLOCK">` plus `<span style="display:block">`, upstream's
        // selector returns exactly one node, the lowercase one.
        let doc = Document::from(
            r#"<body><span style="DISPLAY : BLOCK">styled</span>
               <span style="display:inline-block">inline</span></body>"#,
        );
        assert_eq!(convert_block_spans(&body(&doc)), 0);
        assert_eq!(doc.select("span").length(), 2);
    }

    #[test]
    fn skips_block_spans_with_no_text() {
        // Whitespace-only and image-only spans both read as empty to `textContent`, so upstream
        // leaves them as spans even though the class says block.
        let doc = Document::from(
            r#"<body><span class="block">   </span><span class="block"><img src="x"></span>
               <span class="block">real</span></body>"#,
        );
        assert_eq!(convert_block_spans(&body(&doc)), 1);
        assert_eq!(doc.select("p").length(), 1);
        assert_eq!(doc.select("span").length(), 2);
    }

    #[test]
    fn block_conversion_keeps_inner_markup_and_drops_attributes() {
        let doc = Document::from(
            r#"<body><span class="block prose" data-id="7">a <em>b</em> c</span></body>"#,
        );
        assert_eq!(convert_block_spans(&body(&doc)), 1);
        assert_eq!(doc.select("p > em").length(), 1);
        let p = doc.select("p").nodes()[0];
        assert_eq!(p.text().to_string(), "a b c");
        assert!(p.attr("class").is_none() && p.attr("data-id").is_none());
    }

    #[test]
    fn only_descendants_of_the_root_are_converted() {
        // `element.querySelectorAll` never matches the root itself and never escapes it.
        let doc = Document::from(
            r#"<body><span data-as="p" id="outside">out</span>
               <div id="root"><span data-as="p">in</span></div></body>"#,
        );
        let root = doc.select("#root").nodes()[0];
        assert_eq!(convert_data_as_spans(&root), 1);
        assert_eq!(doc.select("#outside").length(), 1);
    }

    #[test]
    fn both_selectors_compile() {
        // The same guard the other passes carry: a selector this engine cannot parse would make
        // the pass silently inert, which is far harder to spot in extraction output than here.
        let bad = crate::dom::unsupported([
            "span[data-as]",
            r#"span[class*="block"], span[style*="block"]"#,
        ]);
        assert!(bad.is_empty(), "selectors that failed to compile: {bad:?}");
    }
}
