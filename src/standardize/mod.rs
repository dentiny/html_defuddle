//! Port of `standardize.ts` -- the stage that rewrites surviving markup into a regular shape.
//!
//! This is the highest-leverage stage in the pipeline and the last one to be ported. Measured
//! over the 191 fixtures where the Rust and Node implementations already agree on the content
//! root, `standardizeContent` runs on **190** of them, rewriting ~193KB of HTML while changing
//! only ~1,846 characters of text -- about 105 bytes of markup per character. It is almost
//! entirely restructuring, which a text-length metric hides completely and which markdown
//! conversion is acutely sensitive to, since markdown *is* structure.
//!
//! One module per upstream function group, named for the function rather than the concept, so
//! `standardize.ts` and this directory can be read side by side.

pub mod attributes;
pub mod bare_spans;
pub mod br_elements;
pub mod comments;
pub mod custom_elements;
pub mod dividers;
pub mod drop_caps;
pub mod elements;
pub mod empty_elements;
pub mod empty_lines;
pub mod headings;
pub mod layout_tables;
pub mod permalinks;
pub mod preformatted;
pub mod spaces;
pub mod spans;
pub mod svg;
pub mod trailing_headings;
pub mod wrappers;

use dom_query::{Matcher, NodeRef, Selection};
use std::sync::LazyLock;

use crate::dom::{compile, tag_name, unwrap_element};
use crate::elements::{code, images, math};

static CODE_LINKS: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("code a"));
static JS_LINKS: LazyLock<Option<Matcher>> = LazyLock::new(|| compile(r#"a[href^="javascript:"]"#));
static ANY_LINK: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("a"));
static FRAGMENT_LINK: LazyLock<Option<Matcher>> = LazyLock::new(|| compile(r##"a[href^="#"]"##));
static HEADING: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("h1, h2, h3, h4, h5, h6"));
static OBSOLETE: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("object, embed, applet"));

/// Every node under `element` matching `matcher`, collected before any mutation.
///
/// Collect-then-mutate throughout: `dom_query` hands out `NodeRef`s into an arena, and removing
/// a node while iterating a live selection is the classic way to skip its neighbour. Upstream
/// does the same thing for the same reason -- its passes are full of `Array.from(...)`.
fn collect<'a>(element: &NodeRef<'a>, matcher: &Option<Matcher>) -> Vec<NodeRef<'a>> {
    match matcher.as_ref() {
        Some(m) => Selection::from(*element).select_matcher(m).nodes().to_vec(),
        None => Vec::new(),
    }
}

/// `unwrapSpecialLinks`, inlined in `standardizeContent` (lines 207-227).
///
/// Three separate sweeps that upstream runs in this order; the middle one is the interesting
/// case -- a link *wrapping* a heading is inverted so the heading wraps the link, because
/// `<a><h2>x</h2></a>` converts to markdown as a link containing a heading, which is not
/// representable, while `<h2><a>x</a></h2>` is.
fn unwrap_special_links(element: &NodeRef<'_>) {
    for link in collect(element, &CODE_LINKS) {
        unwrap_element(&link);
    }
    for link in collect(element, &JS_LINKS) {
        unwrap_element(&link);
    }

    for link in collect(element, &ANY_LINK) {
        let Some(href) = link.attr("href") else {
            continue;
        };
        if href.starts_with('#') {
            continue;
        }
        // `node_name()` is lowercase here, unlike the DOM's uppercase `tagName` that upstream's
        // `/^H[1-6]$/` is written against -- comparing to "H3" silently matches nothing.
        let Some(heading) = link.element_children().into_iter().find(|c| {
            matches!(
                tag_name(c).as_str(),
                "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
            )
        }) else {
            continue;
        };

        // Re-wrap the heading's contents in the link, then drop the outer link. Upstream moves
        // the child nodes; this re-serialises them, which is equivalent for everything that
        // survives to this stage -- attributes have not been stripped yet, and `inner_html`
        // round-trips them.
        heading.set_html(format!(
            r#"<a href="{}">{}</a>"#,
            html_escape_attr(&href),
            heading.inner_html()
        ));
        unwrap_element(&link);
    }

    for link in collect(element, &FRAGMENT_LINK) {
        let holds_heading = HEADING
            .as_ref()
            .is_some_and(|m| !Selection::from(link).select_single_matcher(m).is_empty());
        if holds_heading {
            unwrap_element(&link);
        }
    }
}

/// Minimal attribute-value escaping for an href being put back into markup.
fn html_escape_attr(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
}

/// The ported half of upstream's `ELEMENT_STANDARDIZATION_RULES`.
///
/// Upstream's table is `[...mathRules, ...codeBlockRules, ...headingRules, ...imageRules, ...]`
/// and the sweep walks it rule by rule over the whole subtree, so running each ported group in
/// turn is equivalent to iterating the concatenation -- provided the order holds, which is why
/// maths runs first. The unported groups stay absent rather than faked.
///
/// `CONVERT_MATHML` is `Divergences::convert_mathml`, for the maths rule and the heading rule (which keeps a
/// heading's formulas under it), and `FORMULA_IMAGES` is `Divergences::formula_images`, for the image rules (whose
/// image-wrapper rule leaves a span holding a formula under it): the sweep's hook is a plain `fn`, so the switches pick
/// one of the four instances ([`element_rules`]).
fn apply_element_rules<const CONVERT_MATHML: bool, const FORMULA_IMAGES: bool>(
    element: &NodeRef<'_>,
) -> usize {
    math::apply_math_rules(element, CONVERT_MATHML)
        + code::apply_code_block_rules(element)
        + permalinks::apply_heading_rules_with(element, CONVERT_MATHML)
        + images::apply_image_rules_with(element, FORMULA_IMAGES)
}

/// The instance of [`apply_element_rules`] the switches name.
fn element_rules(convert_mathml: bool, formula_images: bool) -> fn(&NodeRef<'_>) -> usize {
    match (convert_mathml, formula_images) {
        (false, false) => apply_element_rules::<false, false>,
        (false, true) => apply_element_rules::<false, true>,
        (true, false) => apply_element_rules::<true, false>,
        (true, true) => apply_element_rules::<true, true>,
    }
}

/// The departures from upstream `standardize_content` reads, named so two of them cannot trade places at a call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Standardize {
    /// `Divergences::convert_mathml`, for the maths rule, the raw-TeX wrap (display kept display) and the heading rule
    /// (formulas kept).
    pub convert_mathml: bool,
    /// `Divergences::attach_sup_sub`, for the space pass of `remove_empty_lines`.
    pub attach_sup_sub: bool,
    /// `Divergences::formula_images`, for the image step of `standardize_elements` and the image rules.
    pub formula_images: bool,
}

/// Rewrite surviving markup into a regular shape.
///
/// A faithful port of `standardizeContent` (lines 180-261), in upstream's order. The order is
/// load-bearing in several places -- `removePermalinkAnchors` runs before
/// `stripUnwantedAttributes` because it matches on classes the attribute pass would remove, and
/// `flattenWrapperElements` runs twice with divider removal between the two, because flattening
/// exposes newly-orphaned dividers that the first pass could not see.
///
/// Upstream's `debug` branch is not ported: it deliberately skips flattening to preserve
/// structure for inspection, which is the opposite of what this crate is for.
///
/// Args:
///     element: the content root, already selected and pruned by the removal passes.
///     title: the document title, used to drop a heading that merely repeats it.
///     switches: the departures from upstream this pass reads (`Standardize`).
pub fn standardize_content(element: &NodeRef<'_>, title: &str, switches: Standardize) {
    let Standardize {
        convert_mathml,
        attach_sup_sub,
        formula_images,
    } = switches;
    drop_caps::standardize_drop_caps(element);
    spaces::standardize_spaces(element);
    comments::remove_html_comments(element);
    headings::standardize_headings(element, title);
    preformatted::wrap_preformatted_code(element);

    // `ELEMENT_STANDARDIZATION_RULES` is `[...mathRules, ...codeBlockRules, ...headingRules,
    // ...imageRules, ...]`. All four ported groups run in that order, so the sweep sees the
    // same sequence upstream's concatenated table does. Anything after imageRules upstream is
    // still absent rather than faked -- an absent rule degrades the sweep the way an empty
    // table would, which is the honest failure mode.
    elements::standardize_elements(
        element,
        &elements::Externals {
            wrap_raw_latex_delimiters: Some(if convert_mathml {
                math::wrap_raw_latex_delimiters_keeping_display
            } else {
                math::wrap_raw_latex_delimiters
            }),
            extract_latex_from_image_src: Some(math::extract_latex_from_image_src),
            formula_image: formula_images.then_some(math::formula_image as _),
            apply_standardization_rules: Some(element_rules(convert_mathml, formula_images)),
        },
    );

    svg::resolve_svg_colors(element);
    custom_elements::replace_custom_elements(element);
    spans::convert_data_as_spans(element);
    spans::convert_block_spans(element);
    layout_tables::unwrap_layout_tables(element);
    wrappers::flatten_wrapper_elements(element);
    permalinks::remove_permalink_anchors(element);
    attributes::strip_unwanted_attributes(element, false, false);
    bare_spans::unwrap_bare_spans(element);
    unwrap_special_links(element);

    for el in collect(element, &OBSOLETE) {
        el.remove_from_parent();
    }

    empty_elements::remove_empty_elements(element);
    trailing_headings::remove_trailing_headings(element);
    dividers::remove_orphaned_dividers(element);
    wrappers::flatten_wrapper_elements(element);
    dividers::remove_orphaned_dividers(element);
    br_elements::strip_extra_br_elements(element);
    empty_lines::remove_empty_lines(element, attach_sup_sub);
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    #[test]
    fn runs_end_to_end_without_panicking() {
        let doc = Document::from(
            r##"<div id="c"><h1>Title</h1><div><div><p>Body text here.</p></div></div>
                <span class="x">inline</span><p></p><br><br><hr><object></object>
                <h2><a href="#t">¶</a>Section</h2><a href="/p"><h3>Wrapped</h3></a></div>"##,
        );
        let root = doc.select("#c").nodes()[0];
        standardize_content(&root, "Title", Standardize::default());
        let html = doc.html();
        assert!(
            html.contains("Body text here"),
            "content must survive: {html}"
        );
        assert!(!html.contains("<object"), "obsolete elements must go");
    }

    #[test]
    fn a_link_wrapping_a_heading_is_inverted() {
        // <a><h3>x</h3></a> has no markdown representation; <h3><a>x</a></h3> does.
        let doc = Document::from(r#"<div id="c"><a href="/p"><h3>Wrapped</h3></a></div>"#);
        let root = doc.select("#c").nodes()[0];
        unwrap_special_links(&root);
        let html = doc.html();
        assert!(html.contains("<h3>"), "heading must survive: {html}");
        assert!(
            html.find("<h3").unwrap() < html.find("<a").unwrap_or(usize::MAX),
            "heading must now be outside: {html}"
        );
    }

    #[test]
    fn links_inside_code_are_unwrapped_to_plain_text() {
        let doc = Document::from(r#"<div id="c"><code><a href="/x">fn</a>()</code></div>"#);
        let root = doc.select("#c").nodes()[0];
        unwrap_special_links(&root);
        let html = doc.html();
        assert!(html.contains("fn") && !html.contains("<a"), "got: {html}");
    }
}
