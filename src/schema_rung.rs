//! Port of the schema.org rung of the retry ladder (`defuddle.ts` 155-189) and the helpers it
//! needs: `_getSchemaText`, `_findElementBySchemaText`, `_stripUnsafeElements` and
//! `_sanitizeExtractorHtml`.
//!
//! The rung exists for feed and app-shell pages. Substack's note reader, for instance, renders a
//! scrollable column of notes: the scorer picks *a* note, which is a perfectly reasonable
//! content element and the wrong one, and the page's JSON-LD names the note the URL actually
//! addresses. When the schema's own text is half again longer than what scoring produced,
//! upstream re-roots at the element holding that text -- and when no element holds it, returns
//! the schema text itself.
//!
//! One seam differs from the TypeScript: upstream re-runs the pipeline against a sanitized
//! *clone* of the live document, where here every rung re-parses the source HTML anyway, so the
//! clone is a fresh parse and [`strip_unsafe_elements`] runs on that.

use dom_query::{Document, NodeRef};
use regex::Regex;
use serde_json::Value;
use std::sync::LazyLock;

use crate::dom::{compile, tag_name};
use crate::metadata::{extract_schema_org_data, WS};
use crate::text::{is_js_whitespace, js_trim};

/// `/\n\s*\n/` with JavaScript's whitespace class, which is not Rust's -- see
/// [`crate::metadata::WS`].
static PARAGRAPH_BREAK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"\n{WS}*\n")).expect("literal regex"));

/// Elements `_stripUnsafeElements` deletes.
///
/// Iframes are deliberately absent: upstream keeps them for legitimate media embeds and disarms
/// them through the attribute pass instead. `math/*` scripts are kept for LaTeX. The SVG SMIL
/// tags appear twice upstream, once lowercased and once camelCased, because a browser's
/// `querySelectorAll` is case-sensitive for foreign content; html5ever lowercases HTML tag names
/// while parsing, so one spelling covers both here.
const UNSAFE_ELEMENTS: &str = concat!(
    r#"script:not([type^="math/"]), style, noscript, frame, frameset, object, embed, applet, "#,
    "base, animate, set, animatemotion, animatetransform, animatecolor, discard"
);

/// Attributes whose value is a URL, and so can smuggle `javascript:` past the element filter.
const URL_ATTRIBUTES: [&str; 5] = ["href", "src", "action", "formaction", "xlink:href"];

/// The first `text` or `articleBody` string in the page's JSON-LD, as `_getSchemaText`.
///
/// Returns an empty string when the page has no JSON-LD or none of it carries article text.
pub fn schema_text(doc: &Document) -> String {
    walk_schema(&extract_schema_org_data(doc), 0)
}

fn walk_schema(value: &Value, depth: usize) -> String {
    // `!schemaOrgData` upstream: JSON null is the only falsy value reachable here, since
    // `_extractSchemaOrgData` always hands back an array.
    if depth > 10 || value.is_null() {
        return String::new();
    }

    let items: Vec<&Value> = match value {
        Value::Array(a) => a.iter().collect(),
        other => vec![other],
    };

    for item in items {
        if item.is_array() {
            let found = walk_schema(item, depth + 1);
            if !found.is_empty() {
                return found;
            }
            continue;
        }
        // Order is upstream's: `text` wins over `articleBody` on an item carrying both. The
        // emptiness test is upstream's truthiness check, not an addition.
        for key in ["text", "articleBody"] {
            if let Some(Value::String(s)) = item.get(key) {
                if !s.is_empty() {
                    return s.clone();
                }
            }
        }
        // `@graph` is normally spliced to the top level by `_extractSchemaOrgData`; this catches
        // the nested case, where a graph member is itself a container.
        if let Some(graph @ Value::Array(_)) = item.get("@graph") {
            let found = walk_schema(graph, depth + 1);
            if !found.is_empty() {
                return found;
            }
        }
    }

    String::new()
}

/// `String.prototype.substring(0, units)`, measured in UTF-16 code units as JavaScript does.
///
/// A surrogate pair straddling the boundary is kept whole rather than split: JavaScript would
/// emit a lone high surrogate, which can only ever fail the `includes` test that follows.
fn js_substring(s: &str, units: usize) -> &str {
    let mut seen = 0usize;
    for (i, ch) in s.char_indices() {
        if seen >= units {
            return &s[..i];
        }
        seen += ch.len_utf16();
    }
    s
}

/// The smallest element under `root` whose text contains the schema text's opening phrase and
/// keeps at least 80% of its words. Port of `_findElementBySchemaText`.
///
/// The word floor is what rejects the ancestors that merely *contain* the note along with the
/// rest of the feed, and the "smallest" rule is what walks back down to the note itself.
pub fn find_element_by_schema_text<'a>(
    root: &NodeRef<'a>,
    schema_text: &str,
) -> Option<NodeRef<'a>> {
    let first_para = PARAGRAPH_BREAK.split(schema_text).next().unwrap_or("");
    let search_phrase = js_trim(js_substring(js_trim(first_para), 100));
    if search_phrase.is_empty() {
        return None;
    }

    let schema_words = crate::dom::count_words(schema_text) as f64;
    let mut best: Option<NodeRef<'a>> = None;
    let mut best_size = usize::MAX;

    // `descendants()` is preorder and excludes `root`, which is exactly `root.querySelectorAll('*')`
    // plus upstream's `el === root` guard. Order decides ties: `<` keeps the first, outermost one.
    for node in root.descendants() {
        if !node.is_element() {
            continue;
        }
        let text = node.text();
        if !text.contains(search_phrase) {
            continue;
        }
        let words = crate::dom::count_words(&text);
        if words as f64 >= schema_words * 0.8 && words < best_size {
            best_size = words;
            best = Some(node);
        }
    }

    best
}

/// True for URL values a browser would treat as executable or opaque, as `isDangerousUrl`.
///
/// `allow_inline_image` is false only for an iframe `src`: an SVG document in a `data:` iframe
/// can run script, where a `data:image/*` on an `<img>` cannot.
fn is_dangerous_url(url: &str, allow_inline_image: bool) -> bool {
    let normalized: String = url
        .chars()
        .filter(|c| !(c.is_ascii_control() || is_js_whitespace(*c)))
        .flat_map(char::to_lowercase)
        .collect();

    if normalized.starts_with("javascript:") || normalized.starts_with("blob:") {
        return true;
    }
    if normalized.starts_with("data:") {
        return !(allow_inline_image && normalized.starts_with("data:image/"));
    }
    false
}

/// Remove script-bearing elements and attributes from `root` and its subtree, as
/// `_stripUnsafeElements`.
///
/// The root's own attributes are included: on the content path the root is serialized with
/// `outerHTML`, so an `onload` on it would survive into the output.
pub fn strip_unsafe_elements(root: &NodeRef<'_>) {
    if let Some(matcher) = compile(UNSAFE_ELEMENTS) {
        for node in dom_query::Selection::from(*root)
            .select_matcher(&matcher)
            .nodes()
        {
            node.remove_from_parent();
        }
    }

    let mut elements = vec![*root];
    elements.extend(root.descendants().into_iter().filter(NodeRef::is_element));

    for el in elements {
        let tag = tag_name(&el);
        for attr in el.attrs() {
            let raw_name = &*attr.name.local;
            let name = raw_name.to_lowercase();
            let drop = if name.starts_with("on") || name == "srcdoc" {
                true
            } else if URL_ATTRIBUTES.contains(&name.as_str()) {
                is_dangerous_url(&attr.value, !(name == "src" && tag == "iframe"))
            } else {
                false
            };
            if drop {
                el.remove_attr(raw_name);
            }
        }
    }
}

/// Parse `html`, disarm it, and return it wrapped in a `<div>`. Port of `_sanitizeExtractorHtml`.
///
/// Used for the rung's second branch, where the schema text names content no element on the page
/// holds -- a note whose body the app renders only after hydration, say.
///
/// # Arguments
///
/// * `html` - The markup to disarm, here always the schema's own article text.
/// * `page` - The document the text came from, consulted only for its `<base href>`.
/// * `url` - The page URL relative references resolve against.
pub fn sanitize_extractor_html(html: &str, page: &Document, url: &str) -> String {
    if html.is_empty() {
        return String::new();
    }

    // A parsed-then-appended fragment, as upstream, rather than string concatenation: a `</div>`
    // inside the schema text would otherwise close the wrapper.
    let doc = Document::from("<html><body><div></div></body></html>");
    let Some(container) = doc
        .try_select("div")
        .and_then(|s| s.nodes().first().copied())
    else {
        return String::new();
    };
    container.set_html(html);

    strip_unsafe_elements(&container);
    crate::urls::resolve_relative_urls(&container, page, url);
    crate::standardize::attributes::strip_unwanted_attributes(&container, false, true);
    crate::standardize::empty_elements::remove_empty_elements(&container);
    crate::standardize::br_elements::strip_extra_br_elements(&container);

    container.html().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FEED: &str = r#"<html><head>
        <script type="application/ld+json">{"@type":"SocialMediaPosting",
          "text":"Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu."}</script>
        </head><body>
        <div id="feed">
          <div id="other"><p>Unrelated card text that is nowhere near the schema body.</p></div>
          <div id="wanted"><p>Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu.</p></div>
        </div></body></html>"#;

    #[test]
    fn reads_the_first_text_field() {
        let doc = Document::from(FEED);
        assert!(schema_text(&doc).starts_with("Alpha beta gamma"));
    }

    #[test]
    fn article_body_is_the_fallback_field() {
        let doc = Document::from(
            r#"<html><head><script type="application/ld+json">
               {"@type":"Article","articleBody":"Body text."}</script></head><body></body></html>"#,
        );
        assert_eq!(schema_text(&doc), "Body text.");
    }

    #[test]
    fn no_schema_is_an_empty_string() {
        assert_eq!(
            schema_text(&Document::from("<html><body>x</body></html>")),
            ""
        );
    }

    #[test]
    fn finds_the_smallest_element_holding_the_schema_text() {
        let doc = Document::from(FEED);
        let body = doc.body().expect("body");
        let found = find_element_by_schema_text(&body, &schema_text(&doc)).expect("a match");
        // The <p> and its wrapper both qualify; preorder plus a strict `<` keeps the outer one.
        assert_eq!(found.id_attr().as_deref(), Some("wanted"));
    }

    #[test]
    fn ignores_elements_that_lost_most_of_the_words() {
        let doc = Document::from(
            r#"<html><head><script type="application/ld+json">
               {"text":"Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi."}
               </script></head><body><p>Alpha beta gamma</p></body></html>"#,
        );
        let body = doc.body().expect("body");
        assert!(find_element_by_schema_text(&body, &schema_text(&doc)).is_none());
    }

    #[test]
    fn sanitize_drops_scripts_and_javascript_hrefs() {
        let out = sanitize_extractor_html(
            r#"<p onclick="x()">hi <a href="javascript:alert(1)">no</a></p><script>bad()</script>"#,
            &Document::from("<html><body></body></html>"),
            "https://site.example/p",
        );
        assert!(!out.contains("script"), "{out}");
        assert!(!out.contains("javascript:"), "{out}");
        assert!(out.contains("hi"), "{out}");
    }

    #[test]
    fn dangerous_url_allows_inline_images_outside_iframes() {
        assert!(!is_dangerous_url("data:image/png;base64,AA", true));
        assert!(is_dangerous_url("data:image/svg+xml,<svg/>", false));
        // Control characters and whitespace are stripped before the scheme is read.
        assert!(is_dangerous_url("java\nscript:alert(1)", true));
    }
}
