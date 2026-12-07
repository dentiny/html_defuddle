//! Rewrite relative URLs in extracted HTML.

use crate::srcset::candidates as srcset_candidates;
use crate::text::js_trim;
use dom_query::{Document, Matcher, NodeRef, Selection};
use std::sync::LazyLock;

use crate::dom::compile;

pub(crate) use url::Url;

pub(crate) fn parse_url(input: &str) -> Option<Url> {
    Url::parse(input).ok()
}

pub(crate) fn resolve_url(base: &Url, href: &str) -> Option<Url> {
    base.join(href).ok()
}

static HREF: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("[href]"));
static SRC: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("[src]"));
static SRCSET: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("[srcset]"));
static POSTER: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("[poster]"));
static BASE_HREF: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("base[href]"));

/// Rewrite every relative `href`/`src`/`srcset`/`poster` under `element` to an absolute URL.
///
/// `doc_url` is the page URL; a `<base href>` anywhere in `doc` overrides it, as it does for the
/// browser. A blank `doc_url` leaves the tree alone, which is upstream's early return.
pub fn resolve_relative_urls(element: &NodeRef<'_>, doc: &Document, doc_url: &str) {
    if doc_url.is_empty() {
        return;
    }

    let mut base = parse_url(doc_url);
    let base_href = BASE_HREF.as_ref().and_then(|matcher| {
        doc.select_single_matcher(matcher)
            .nodes()
            .first()?
            .attr("href")
    });
    if let Some(href) = base_href {
        // An unparseable <base href> leaves the document URL in effect.
        if let Some(resolved) = base
            .as_ref()
            .and_then(|url| resolve_url(url, &href))
            .or_else(|| parse_url(&href))
        {
            base = Some(resolved);
        }
    }
    let Some(base) = base else {
        return;
    };

    let resolve = |url: &str| resolve_one(&base, url);

    for (matcher, attr) in [
        (HREF.as_ref(), "href"),
        (SRC.as_ref(), "src"),
        (POSTER.as_ref(), "poster"),
    ] {
        let Some(matcher) = matcher else { continue };
        for node in Selection::from(*element).select_matcher(matcher).nodes() {
            let Some(value) = node.attr(attr) else {
                continue;
            };
            if value.is_empty() {
                continue;
            }
            node.set_attr(attr, &resolve(&value));
        }
    }

    let Some(matcher) = SRCSET.as_ref() else {
        return;
    };
    for node in Selection::from(*element).select_matcher(matcher).nodes() {
        let Some(srcset) = node.attr("srcset") else {
            continue;
        };
        if srcset.is_empty() {
            continue;
        }
        let rewritten = resolve_srcset(&srcset, &resolve);
        if rewritten.is_empty() {
            node.remove_attr("srcset");
        } else {
            node.set_attr("srcset", &rewritten);
        }
    }
}

/// `resolve` from `resolveRelativeUrls`: normalize, keep same-document fragments relative, and
/// fall back to the input when the URL will not parse.
fn resolve_one(base: &Url, url: &str) -> String {
    // Server templates sometimes ship escaped quoted hrefs like `\"mailto:...\"`.
    let normalized = js_trim(url)
        .trim_start_matches(['\\', '"', '\''])
        .trim_end_matches(['\\', '"', '\'']);
    if normalized.starts_with('#') {
        return normalized.to_string();
    }
    match resolve_url(base, normalized) {
        Some(resolved) => resolved.into(),
        None if normalized.is_empty() => url.to_string(),
        None => normalized.to_string(),
    }
}

/// Rewrite valid candidates while keeping their parsed descriptors.
fn resolve_srcset(srcset: &str, resolve: &dyn Fn(&str) -> String) -> String {
    let mut result = String::new();
    for candidate in srcset_candidates(srcset) {
        if !result.is_empty() {
            result.push_str(", ");
        }
        result.push_str(&resolve(&candidate.url));
        if let Some(width) = candidate.width {
            result.push_str(&format!(" {width}w"));
        }
        if let Some(height) = candidate.height {
            result.push_str(&format!(" {height}h"));
        }
        if let Some(density) = candidate.density {
            result.push_str(&format!(" {density}x"));
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolved(base: &str, href: &str) -> String {
        resolve_one(&parse_url(base).unwrap(), href)
    }

    #[test]
    fn resolves_a_root_relative_href_against_the_page_url() {
        assert_eq!(
            resolved("https://example.com/a/b", "/c/d"),
            "https://example.com/c/d"
        );
    }

    #[test]
    fn keeps_the_userinfo_a_hostname_like_base_parses_into() {
        // `https://mastodon.social-@user-12345678` splits at the `@`, and `href` puts it back.
        assert_eq!(
            resolved("https://mastodon.social-@user-12345678", "/@alice"),
            "https://mastodon.social-@user-12345678/@alice"
        );
    }

    #[test]
    fn leaves_a_same_document_fragment_relative() {
        assert_eq!(resolved("https://example.com/a", "#note-1"), "#note-1");
    }

    #[test]
    fn strips_the_escaped_quotes_a_server_template_may_wrap_an_href_in() {
        assert_eq!(
            resolved("https://example.com/a", "\\\"mailto:x@y.com\\\""),
            "mailto:x@y.com"
        );
    }

    #[test]
    fn carries_query_and_fragment_through_a_dot_segment_reference() {
        assert_eq!(
            resolved("https://example.com/x/y/z", "../up?q=1#f"),
            "https://example.com/x/up?q=1#f"
        );
    }

    #[test]
    fn drops_a_default_port_and_keeps_a_custom_one() {
        assert_eq!(
            resolved("https://example.com/a", "https://h.com:443/p"),
            "https://h.com/p"
        );
        assert_eq!(
            resolved("https://example.com/a", "http://h.com:8080/p?a#b"),
            "http://h.com:8080/p?a#b"
        );
    }

    #[test]
    fn percent_encodes_per_component_without_touching_an_existing_escape() {
        assert_eq!(
            resolved("https://example.com/", "/p q/%20/π?a b'c#f`g"),
            "https://example.com/p%20q/%20/%CF%80?a%20b%27c#f%60g"
        );
    }

    #[test]
    fn leaves_an_opaque_scheme_alone() {
        assert_eq!(
            resolved("https://example.com/a", "mailto:a b@c"),
            "mailto:a b@c"
        );
        assert_eq!(
            resolved("https://example.com/a", "javascript:void(0)"),
            "javascript:void(0)"
        );
    }

    #[test]
    fn inherits_the_scheme_of_a_protocol_relative_reference() {
        assert_eq!(
            resolved("https://example.com/a", "//cdn.example.net/x.png"),
            "https://cdn.example.net/x.png"
        );
    }

    #[test]
    fn rewrites_every_srcset_candidate_and_keeps_its_descriptor() {
        let resolve = |u: &str| resolve_one(&parse_url("https://example.com/a/").unwrap(), u);
        assert_eq!(
            resolve_srcset("small.png 1x, /big.png 2x", &resolve),
            "https://example.com/a/small.png 1x, https://example.com/big.png 2x"
        );
    }

    #[test]
    fn splits_srcset_on_the_descriptor_so_a_comma_inside_a_url_survives() {
        let resolve = |u: &str| resolve_one(&parse_url("https://example.com/").unwrap(), u);
        assert_eq!(
            resolve_srcset("/i/w_10,h_20/a.png 100w", &resolve),
            "https://example.com/i/w_10,h_20/a.png 100w"
        );
    }

    #[test]
    fn rewrites_candidates_without_descriptors() {
        let resolve = |u: &str| resolve_one(&parse_url("https://example.com/").unwrap(), u);
        assert_eq!(
            resolve_srcset("/a.png, /b.png", &resolve),
            "https://example.com/a.png, https://example.com/b.png"
        );
    }

    #[test]
    fn keeps_candidates_in_mixed_srcsets_and_skips_invalid_descriptors() {
        let absolute = |url: &str| resolved("https://example.com/", url);
        assert_eq!(
            resolve_srcset(
                "/a.png 1x, /bad.png 1x 100w, /overflow.png 1e999x, /b.png",
                &absolute
            ),
            "https://example.com/a.png 1x, https://example.com/b.png"
        );
    }

    #[test]
    fn keeps_embedded_cdn_url_slashes() {
        let url = "https://cdn.test/image/https://example.com/photo.jpg";
        assert_eq!(resolved("https://example.com/", url), url);
    }

    #[test]
    fn a_base_element_overrides_the_document_url() {
        let doc = Document::from(
            r#"<html><head><base href="/assets/"></head><body><div id="m">
               <a href="x.png">x</a></div></body></html>"#,
        );
        let main = doc.select("#m").nodes()[0];
        resolve_relative_urls(&main, &doc, "https://example.com/deep/page.html");
        assert_eq!(
            doc.select("a").nodes()[0].attr("href").unwrap().to_string(),
            "https://example.com/assets/x.png"
        );
    }

    #[test]
    fn a_blank_page_url_leaves_the_tree_untouched() {
        let doc = Document::from(r#"<div id="m"><a href="/x">x</a></div>"#);
        let main = doc.select("#m").nodes()[0];
        resolve_relative_urls(&main, &doc, "");
        assert_eq!(
            doc.select("a").nodes()[0].attr("href").unwrap().to_string(),
            "/x"
        );
    }
}
