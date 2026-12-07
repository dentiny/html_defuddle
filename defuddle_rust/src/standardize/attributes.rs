//! Port of `standardize.ts` -- stripUnwantedAttributes (lines 471-548).
//!
//! Once the page's CSS is gone, `class`, `style`, `onclick` and the analytics `data-*` zoo carry
//! nothing, so everything outside `ALLOWED_ATTRIBUTES` goes. The whitelist is the easy half; the
//! value of the port is in the exceptions -- footnote ids, code-block language classes, callouts,
//! SVG rendering attributes, extractor markup -- which is exactly where a "just keep the
//! whitelist" reimplementation quietly breaks documents.

use dom_query::NodeRef;
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

use crate::constants::ALLOWED_ATTRIBUTES;
use crate::dom::tag_name;

/// `ALLOWED_ATTRIBUTES` as a set, because upstream's is a `Set` and this is consulted once per
/// attribute per element -- a linear scan of the 64-entry slice would be the pass's hot loop.
static ALLOWED: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| ALLOWED_ATTRIBUTES.iter().copied().collect());

/// `ALLOWED_ATTRIBUTES_DEBUG` (constants.ts:1152).
///
/// Inlined rather than taken from `constants.rs`: the generator emits only the tables the ported
/// passes have needed so far, and hand-editing a generated file is how the Rust port and the Node
/// sidecar silently desynchronise. Two entries, so the scan costs nothing.
const ALLOWED_ATTRIBUTES_DEBUG: [&str; 2] = ["class", "id"];

/// `SITE_TOKENS` (utils/comments.ts) -- the site identifier an extractor emits as its wrapper
/// class, alongside `post` / `comments`.
const SITE_TOKENS: [&str; 11] = [
    "bluesky",
    "discourse",
    "github",
    "gmail",
    "hackernews",
    "linkedin",
    "lwn",
    "mastodon",
    "reddit",
    "threads",
    "twitter",
];

/// Upstream: `/^(?:comments?|posts?|quoted-post|x-article)(?:-[\w-]+)?$/` (utils/comments.ts).
///
/// `\w` is spelled out in ASCII because Rust's `\w` is Unicode-aware and JavaScript's is not:
/// left as `\w` this would keep a page-authored class like `post-café` that upstream drops.
static EXTRACTOR_CLASS_TOKEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:comments?|posts?|quoted-post|x-article)(?:-[0-9A-Za-z_-]+)?$").unwrap()
});

/// Is this class token extractor-authored markup rather than something copied off the page?
///
/// Port of `isExtractorClass` (utils/comments.ts:83). It belongs next to the extractors that emit
/// these classes -- upstream says so explicitly, so the two cannot drift -- and must be *moved*
/// there, not duplicated, when `utils::comments` lands. It lives here because this pass is
/// currently its only caller.
fn is_extractor_class(token: &str) -> bool {
    SITE_TOKENS.contains(&token) || EXTRACTOR_CLASS_TOKEN.is_match(token)
}

/// Keep the extractor's own class tokens and drop the page's.
///
/// Returns the new attribute value, or an empty string when nothing survives.
///
/// Upstream splits on `/\s+/`, which yields a leading empty token for a value with leading
/// whitespace; that token fails `isExtractorClass` and is filtered out, so `split_whitespace` is
/// equivalent here and does not need the guard.
fn filter_extractor_classes(value: &str) -> String {
    value
        .split_whitespace()
        .filter(|token| is_extractor_class(token))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Upstream's `/^callout(?:-|$)/`, spelled out.
///
/// The regex has no alternation to lose and this runs against every surviving class attribute in
/// the document, so the two string tests are the same predicate without the engine. Note it is
/// matched against the *whole* attribute value, not a token, which is why `note callout` fails.
fn is_callout_class(value: &str) -> bool {
    value == "callout" || value.starts_with("callout-")
}

/// Port of `isSVGElement` (utils.ts:29).
///
/// Upstream is `el.closest?.('svg') !== null || el.namespaceURI === 'http://www.w3.org/2000/svg'`.
/// The namespace half is a linkedom workaround (its own comment says linkedom may not set
/// `namespaceURI`); html5ever does set it, and in any case every element it would catch already
/// sits under an `<svg>` root, so the ancestor walk alone is equivalent here.
///
/// Walks names rather than calling `dom::closest(el, "svg")` so the answer cannot depend on how
/// the selector engine handles a namespaced type selector, and to avoid the `Vec` that
/// `ancestors()` allocates -- this runs once per element. `has_name` compares the parser's local
/// name, which is already lowercase.
fn is_svg_element(el: &NodeRef<'_>) -> bool {
    let mut current = Some(*el);
    while let Some(node) = current {
        if node.has_name("svg") {
            return true;
        }
        current = node.parent();
    }
    false
}

/// Apply the attribute rules to one element. Returns the number of attributes removed or rewritten.
fn process_element(el: &NodeRef<'_>, debug: bool, extractor_output: bool) -> usize {
    let mut count = 0;

    // SVG elements: preserve all rendering attributes but strip class (CSS is no longer
    // available, so classes serve no purpose). Note the early return skips the whitelist
    // entirely -- `d`, `fill`, `points` and friends are in neither table.
    if is_svg_element(el) {
        if !debug && el.has_attr("class") {
            el.remove_attr("class");
            count += 1;
        }
        return count;
    }

    let tag = tag_name(el);

    // Upstream snapshots with `Array.from(el.attributes)` before mutating; `attrs()` already
    // returns an owned copy, and taking it up front also releases the tree's borrow before the
    // first write.
    for attr in el.attrs() {
        let raw_name = &*attr.name.local;
        let attr_name = raw_name.to_lowercase();
        let attr_value = &*attr.value;

        // Special cases for preserving specific attributes.
        let preserved =
            // Preserve footnote IDs.
            (attr_name == "id"
                && (attr_value.starts_with("fnref:")
                    || attr_value.starts_with("fn:")
                    || attr_value == "footnotes"))
            // Preserve code block language classes, footnote backref class, and callout classes.
            // `footnote-backref` is an equality test on the whole attribute, so a backref that
            // also carries a page class keeps neither -- ported as-is.
            || (attr_name == "class"
                && ((tag == "code" && attr_value.starts_with("language-"))
                    || attr_value == "footnote-backref"
                    || is_callout_class(attr_value)))
            // Marks the extractor output wrapper (emitted by buildContentHtml).
            || (extractor_output && attr_name == "data-defuddle");
        if preserved {
            continue;
        }

        // Extractor markup classes survive. The page-authored classes sitting next to them in
        // the same attribute do not. Skipped in debug mode, which keeps every class so the
        // structure stays inspectable.
        if extractor_output && !debug && attr_name == "class" {
            let kept = filter_extractor_classes(attr_value);
            if !kept.is_empty() {
                if kept != attr_value {
                    el.set_attr("class", &kept);
                    count += 1;
                }
                continue;
            }
            // Nothing extractor-authored survived: upstream's `if (kept)` guards the `return`
            // as well as the write, so this falls through and the whitelist below drops the
            // attribute outright. Returning here instead would leave the page's classes behind.
        }

        let allowed = if debug {
            // In debug mode, allow debug attributes and data- attributes.
            ALLOWED.contains(attr_name.as_str())
                || ALLOWED_ATTRIBUTES_DEBUG.contains(&attr_name.as_str())
                || attr_name.starts_with("data-")
        } else {
            // In normal mode, only allow standard attributes.
            ALLOWED.contains(attr_name.as_str())
        };

        if !allowed {
            // Removed by the attribute's own spelling rather than the lowercased copy, mirroring
            // `el.removeAttribute(attr.name)`. It matters for the camelCase names html5ever's
            // foreign-content adjustment produces (MathML's `definitionURL`, say).
            el.remove_attr(raw_name);
            count += 1;
        }
    }

    count
}

/// Strip attributes that carry no meaning once the page's CSS is gone.
///
/// Processes `element` itself and every descendant element, and returns the number of attributes
/// removed or rewritten (upstream only logs this count).
///
/// # Arguments
///
/// * `element` - Root of the subtree to clean, modified in place.
/// * `debug` - Keep `class`, `id` and every `data-*` attribute, including on SVG, so the
///   structure stays inspectable.
/// * `extractor_output` - Set for HTML built by a site extractor, which keeps only the classes
///   the extractor itself emits (see `is_extractor_class`) plus the `data-defuddle` marker.
pub fn strip_unwanted_attributes(
    element: &NodeRef<'_>,
    debug: bool,
    extractor_output: bool,
) -> usize {
    let mut attribute_count = process_element(element, debug, extractor_output);

    // `querySelectorAll('*')` is descendants only, which is why upstream processes the root
    // separately above. `descendants()` yields text and comment nodes too, hence the filter.
    for node in element.descendants() {
        if node.is_element() {
            attribute_count += process_element(&node, debug, extractor_output);
        }
    }

    attribute_count
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    /// Run the pass over `<body>`, as the pipeline runs it over the content element.
    fn strip(doc: &Document, debug: bool, extractor_output: bool) -> usize {
        let body = doc.select("body").nodes()[0];
        strip_unwanted_attributes(&body, debug, extractor_output)
    }

    #[test]
    fn keeps_the_whitelist_and_drops_everything_else() {
        let doc = Document::from(
            r#"<body><p class="lead" id="x" style="color:red" title="t" dir="ltr"
               onclick="go()">hi</p></body>"#,
        );
        assert_eq!(strip(&doc, false, false), 4);

        let p = doc.select("p").nodes()[0];
        assert_eq!(p.attr("title").map(|v| v.to_string()), Some("t".into()));
        assert!(p.has_attr("dir"));
        assert!(!p.has_attr("class"));
        assert!(!p.has_attr("id"));
        assert!(!p.has_attr("style"));
        assert!(!p.has_attr("onclick"));
    }

    #[test]
    fn preserves_footnote_ids_and_the_backref_class() {
        let doc = Document::from(
            r#"<body><sup id="fnref:1">1</sup><li id="fn:1">note</li><div id="footnotes"></div>
               <p id="intro">x</p><a class="footnote-backref">b</a>
               <a class="footnote-backref extra">c</a></body>"#,
        );
        strip(&doc, false, false);

        assert!(doc.select("sup").nodes()[0].has_attr("id"));
        assert!(doc.select("li").nodes()[0].has_attr("id"));
        assert!(doc.select("div").nodes()[0].has_attr("id"));
        assert!(!doc.select("p").nodes()[0].has_attr("id"), "plain ids go");

        let links = doc.select("a");
        assert!(links.nodes()[0].has_attr("class"));
        // Upstream compares the whole attribute value, not the token list, so a backref carrying
        // any second class loses its class entirely. Ported as-is.
        assert!(!links.nodes()[1].has_attr("class"));
    }

    #[test]
    fn language_classes_survive_only_on_code() {
        let doc = Document::from(
            r#"<body><pre class="language-rust"><code class="language-rust">x</code></pre></body>"#,
        );
        strip(&doc, false, false);

        assert!(
            !doc.select("pre").nodes()[0].has_attr("class"),
            "the tag check is `code`, not `pre`"
        );
        assert_eq!(
            doc.select("code").nodes()[0]
                .attr("class")
                .map(|v| v.to_string()),
            Some("language-rust".into())
        );
    }

    #[test]
    fn callout_classes_match_a_prefix_of_the_value_not_a_token() {
        let doc = Document::from(
            r#"<body><div class="callout">a</div><div class="callout-warning is-collapsed">b</div>
               <div class="note callout">c</div></body>"#,
        );
        strip(&doc, false, false);

        let divs = doc.select("div");
        assert!(divs.nodes()[0].has_attr("class"));
        // The whole attribute survives, page classes included, because the test is on the raw
        // value's prefix rather than on each token.
        assert_eq!(
            divs.nodes()[1].attr("class").map(|v| v.to_string()),
            Some("callout-warning is-collapsed".into())
        );
        assert!(!divs.nodes()[2].has_attr("class"));
    }

    #[test]
    fn svg_keeps_its_rendering_attributes_and_loses_only_class() {
        let doc = Document::from(
            r#"<body><svg class="icon" viewBox="0 0 24 24">
               <path d="M0 0h24" fill="red" class="p"/></svg></body>"#,
        );
        strip(&doc, false, false);

        let svg = doc.select("svg").nodes()[0];
        let path = doc.select("path").nodes()[0];
        assert!(!svg.has_attr("class"));
        assert!(!path.has_attr("class"));
        // Neither `d` nor `fill` is in any whitelist: a port that ran the whitelist over SVG
        // would erase the drawing and leave an empty <svg> behind.
        assert_eq!(
            path.attr("d").map(|v| v.to_string()),
            Some("M0 0h24".into())
        );
        assert!(path.has_attr("fill"));
    }

    #[test]
    fn html_inside_an_svg_counts_as_svg() {
        // Upstream tests `closest('svg')`, not the element's own tag, so a <div> in a
        // <foreignObject> takes the SVG branch and keeps attributes -- an id here -- that the
        // same <div> would lose anywhere else in the document.
        let doc = Document::from(
            r#"<body><svg><foreignObject><div id="keep" class="gone">x</div>
               </foreignObject></svg></body>"#,
        );
        strip(&doc, false, false);

        let div = doc.select("div").nodes()[0];
        assert!(div.has_attr("id"));
        assert!(!div.has_attr("class"));
    }

    #[test]
    fn extractor_output_keeps_only_extractor_classes() {
        let doc = Document::from(
            r#"<body><article data-defuddle><div class="reddit post" id="t1_x">
               <div class="post-content promo-banner">a</div>
               <div class="sidebar-ad tracking">b</div></div></article></body>"#,
        );
        strip(&doc, false, true);

        let divs = doc.select("div");
        assert_eq!(
            divs.nodes()[0].attr("class").map(|v| v.to_string()),
            Some("reddit post".into())
        );
        assert_eq!(
            divs.nodes()[1].attr("class").map(|v| v.to_string()),
            Some("post-content".into())
        );
        // Nothing extractor-authored in the attribute, so upstream falls through to the
        // whitelist and `class` goes. A port that returned early from the extractor branch
        // would leave the page's classes on the element.
        assert!(!divs.nodes()[2].has_attr("class"));
        assert!(doc.select("article").nodes()[0].has_attr("data-defuddle"));
        assert!(!divs.nodes()[0].has_attr("id"), "ids are not exempted");
    }

    #[test]
    fn the_defuddle_marker_survives_only_for_extractor_output() {
        let doc = Document::from(r#"<body><article data-defuddle>x</article></body>"#);
        strip(&doc, false, false);
        assert!(!doc.select("article").nodes()[0].has_attr("data-defuddle"));
    }

    #[test]
    fn debug_mode_keeps_class_id_and_data_attributes() {
        let doc = Document::from(
            r#"<body><p class="lead" id="x" data-track="1" style="color:red">x</p>
               <svg class="icon"></svg></body>"#,
        );
        assert_eq!(strip(&doc, true, false), 1);

        let p = doc.select("p").nodes()[0];
        assert!(p.has_attr("class"));
        assert!(p.has_attr("id"));
        assert!(p.has_attr("data-track"));
        assert!(!p.has_attr("style"), "style is in neither debug table");
        // The SVG class strip is guarded by !debug, so classes stay there too.
        assert!(doc.select("svg").nodes()[0].has_attr("class"));
    }

    #[test]
    fn processes_the_root_element_itself() {
        // `querySelectorAll('*')` excludes the element it is called on, which is why upstream
        // calls processElement(element) first. A port that only walked descendants would leave
        // the content wrapper's own class and id in the output.
        let doc = Document::from(r#"<body><div class="wrap" id="root"><p>x</p></div></body>"#);
        let root = doc.select("#root").nodes()[0];

        assert_eq!(strip_unwanted_attributes(&root, false, false), 2);
        assert!(!root.has_attr("class"));
        assert!(!root.has_attr("id"));
    }

    #[test]
    fn an_unchanged_extractor_class_attribute_is_not_counted_as_work() {
        let doc = Document::from(r#"<body><div class="hackernews comments">x</div></body>"#);
        assert_eq!(strip(&doc, false, true), 0);
    }
}
