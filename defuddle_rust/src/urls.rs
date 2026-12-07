//! Port of `defuddle.ts` -- `resolveRelativeUrls` (line 1386), plus the `new URL(...)` it needs.
//!
//! Upstream runs on a JavaScript engine and gets WHATWG URL parsing for free. There is no `url`
//! crate here, so this module provides the slice of it defuddle actually exercises: parse an
//! absolute URL, resolve a reference against it, and serialize the result as `URL.href`.
//!
//! Known simplifications, none of which changes an answer for a real page URL: no percent-
//! decoding or IDNA of the host, the special-scheme spellings WHATWG tolerates (`https:/host`,
//! backslash separators) are not accepted, and a non-special scheme keeps an opaque path even
//! when it carries an authority (`git+ssh://h/a/../b` is not collapsed).

use dom_query::{Document, Matcher, NodeRef, Selection};
use regex::Regex;
use std::sync::LazyLock;

use crate::dom::compile;

// ---------------------------------------------------------------------------------------------
// new URL(...)
// ---------------------------------------------------------------------------------------------

/// A parsed URL, carrying exactly the components `href` has to put back.
pub(crate) struct Url {
    scheme: String,
    /// Serialized back into `href` but deliberately absent from [`Url::origin`]: WHATWG drops
    /// userinfo from an origin, and the metadata link check compares origins.
    userinfo: Option<String>,
    pub(crate) host: String,
    port: Option<u16>,
    /// True when the input had a `//` authority. It distinguishes `foo://` with an empty host
    /// from `foo:` with none, which serialize differently.
    has_authority: bool,
    pub(crate) path: String,
    query: Option<String>,
    fragment: Option<String>,
}

impl Url {
    /// `URL.origin`. Opaque origins serialize to the string "null", which compares equal to
    /// another opaque origin -- as it does in JavaScript, where `isLinkedToOtherPage` then falls
    /// through to the path comparison.
    pub(crate) fn origin(&self) -> String {
        if !matches!(
            self.scheme.as_str(),
            "http" | "https" | "ws" | "wss" | "ftp"
        ) {
            return "null".to_string();
        }
        match self.port {
            Some(p) => format!("{}://{}:{}", self.scheme, self.host, p),
            None => format!("{}://{}", self.scheme, self.host),
        }
    }

    /// `URL.href`, the serialization `resolveRelativeUrls` writes back into the attribute.
    pub(crate) fn href(&self) -> String {
        let mut out = format!("{}:", self.scheme);
        if self.has_authority {
            out.push_str("//");
            if let Some(userinfo) = &self.userinfo {
                out.push_str(userinfo);
                out.push('@');
            }
            out.push_str(&self.host);
            if let Some(port) = self.port {
                out.push_str(&format!(":{port}"));
            }
        }
        // A hierarchical path is percent-encoded component-wise; an opaque one (`mailto:`,
        // `data:`) only has its C0 controls escaped.
        if self.has_authority || is_special(&self.scheme) {
            out.push_str(&percent_encode(&self.path, PATH_SET));
        } else {
            out.push_str(&percent_encode(&self.path, OPAQUE_SET));
        }
        if let Some(query) = &self.query {
            out.push('?');
            // The apostrophe is escaped in a query only for the special schemes, which is what
            // WHATWG calls the special-query percent-encode set.
            let set = if is_special(&self.scheme) {
                SPECIAL_QUERY_SET
            } else {
                QUERY_SET
            };
            out.push_str(&percent_encode(query, set));
        }
        if let Some(fragment) = &self.fragment {
            out.push('#');
            out.push_str(&percent_encode(fragment, FRAGMENT_SET));
        }
        out
    }
}

/// Characters escaped in a hierarchical path, as observed from the runtime upstream uses.
const PATH_SET: &[char] = &[' ', '"', '<', '>', '^', '`', '{', '}'];
/// Characters escaped in the query of a non-special scheme.
const QUERY_SET: &[char] = &[' ', '"', '<', '>'];
/// WHATWG's special-query set: [`QUERY_SET`] plus the apostrophe.
const SPECIAL_QUERY_SET: &[char] = &[' ', '"', '\'', '<', '>'];
/// Characters escaped in a fragment.
const FRAGMENT_SET: &[char] = &[' ', '"', '<', '>', '`'];
/// An opaque path escapes the C0 controls and nothing else -- notably, a space survives it.
const OPAQUE_SET: &[char] = &[];

/// Percent-encode `s` for one URL component.
///
/// Every set implicitly includes the C0 controls, DEL and everything above ASCII; `extra` is
/// what that component adds. `%` is never in a set, so an already-encoded `%20` survives intact
/// rather than becoming `%2520` -- WHATWG encodes, it does not re-encode.
fn percent_encode(s: &str, extra: &[char]) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch <= '\u{1f}' || ch == '\u{7f}' || !ch.is_ascii() || extra.contains(&ch) {
            let mut buf = [0u8; 4];
            for byte in ch.encode_utf8(&mut buf).as_bytes() {
                out.push_str(&format!("%{byte:02X}"));
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn default_port(scheme: &str) -> Option<u16> {
    match scheme {
        "http" | "ws" => Some(80),
        "https" | "wss" => Some(443),
        "ftp" => Some(21),
        _ => None,
    }
}

fn is_special(scheme: &str) -> bool {
    matches!(scheme, "http" | "https" | "ws" | "wss" | "ftp" | "file")
}

/// `new URL(input)`. `None` is the `TypeError` upstream catches.
pub(crate) fn parse_url(input: &str) -> Option<Url> {
    // WHATWG strips leading/trailing C0 controls and spaces, then removes all tabs and newlines.
    let cleaned = strip_url_whitespace(input);

    let colon = cleaned.find(':')?;
    let scheme = &cleaned[..colon];
    let mut scheme_chars = scheme.chars();
    if !scheme_chars.next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    if !scheme_chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')) {
        return None;
    }
    let scheme = scheme.to_ascii_lowercase();
    let rest = &cleaned[colon + 1..];

    let (authority, tail) = match rest.strip_prefix("//") {
        Some(r) => {
            let end = r.find(['/', '?', '#']).unwrap_or(r.len());
            (Some(&r[..end]), &r[end..])
        }
        // A scheme with no authority ("mailto:a@b") has an empty hostname, not an error.
        None => (None, rest),
    };

    let (userinfo, host, port) = match authority {
        Some(a) => {
            let (userinfo, after_userinfo) = match a.rfind('@') {
                Some(i) => (Some(a[..i].to_string()), &a[i + 1..]),
                None => (None, a),
            };
            let (h, p) = if let Some(close) = after_userinfo.find(']') {
                let (h, r) = after_userinfo.split_at(close + 1);
                (h, r.strip_prefix(':'))
            } else if let Some(i) = after_userinfo.rfind(':') {
                (&after_userinfo[..i], Some(&after_userinfo[i + 1..]))
            } else {
                (after_userinfo, None)
            };
            let port = match p {
                None | Some("") => None,
                Some(digits) => Some(digits.parse::<u16>().ok()?),
            };
            (userinfo, h.to_lowercase(), port)
        }
        None => (None, String::new(), None),
    };

    // `new URL("https://")` throws; `file://` with no host does not.
    if host.is_empty() && is_special(&scheme) && scheme != "file" {
        return None;
    }
    let port = port.filter(|p| Some(*p) != default_port(&scheme));

    let (path, query, fragment) = split_path(tail);
    let mut path = path.to_string();
    if is_special(&scheme) {
        if path.is_empty() {
            path.push('/');
        }
        path = remove_dot_segments(&path);
    }

    Some(Url {
        scheme,
        userinfo,
        host,
        port,
        has_authority: authority.is_some(),
        path,
        query,
        fragment,
    })
}

/// `new URL(href, base)`.
pub(crate) fn resolve_url(base: &Url, href: &str) -> Option<Url> {
    let cleaned = strip_url_whitespace(href);

    if SCHEME_PREFIX.is_match(&cleaned) {
        return parse_url(&cleaned);
    }
    if let Some(rest) = cleaned.strip_prefix("//") {
        return parse_url(&format!("{}://{}", base.scheme, rest));
    }

    let inherit = |path: String, query: Option<String>, fragment: Option<String>| Url {
        scheme: base.scheme.clone(),
        userinfo: base.userinfo.clone(),
        host: base.host.clone(),
        port: base.port,
        has_authority: base.has_authority,
        path,
        query,
        fragment,
    };

    let (relative, query, fragment) = split_path(&cleaned);

    // An empty reference keeps the base's query, and drops its fragment -- `new URL("", base)`
    // is `href` minus the hash. A query-only or fragment-only reference replaces that part.
    if cleaned.is_empty() {
        return Some(inherit(base.path.clone(), base.query.clone(), None));
    }
    if cleaned.starts_with('#') {
        return Some(inherit(base.path.clone(), base.query.clone(), fragment));
    }
    if cleaned.starts_with('?') {
        return Some(inherit(base.path.clone(), query, fragment));
    }

    if relative.starts_with('/') {
        return Some(inherit(remove_dot_segments(relative), query, fragment));
    }

    let dir = match base.path.rfind('/') {
        Some(i) => &base.path[..=i],
        None => "/",
    };
    Some(inherit(
        remove_dot_segments(&format!("{dir}{relative}")),
        query,
        fragment,
    ))
}

/// Split a `path?query#fragment` tail into its three parts, keeping absent from empty apart:
/// `a?` has a query and `a` has none, and the two serialize differently.
fn split_path(tail: &str) -> (&str, Option<String>, Option<String>) {
    let (before_frag, fragment) = match tail.find('#') {
        Some(i) => (&tail[..i], Some(tail[i + 1..].to_string())),
        None => (tail, None),
    };
    match before_frag.find('?') {
        Some(i) => (
            &before_frag[..i],
            Some(before_frag[i + 1..].to_string()),
            fragment,
        ),
        None => (before_frag, None, fragment),
    }
}

/// The URL parser's own whitespace handling: strip leading and trailing C0-and-space, then drop
/// every tab, LF and CR wherever they appear.
fn strip_url_whitespace(input: &str) -> String {
    input
        .trim_matches(|c: char| c <= '\u{20}')
        .chars()
        .filter(|c| !matches!(c, '\t' | '\n' | '\r'))
        .collect()
}

static SCHEME_PREFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:").unwrap());

/// RFC 3986 `remove_dot_segments`, which the URL parser applies to every special-scheme path.
fn remove_dot_segments(path: &str) -> String {
    let leading_slash = path.starts_with('/');
    let trailing_slash = path.ends_with('/')
        || path.ends_with("/.")
        || path.ends_with("/..")
        || path == "."
        || path == "..";

    let mut out: Vec<&str> = Vec::new();
    for segment in path.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            s => out.push(s),
        }
    }

    let mut result = String::new();
    if leading_slash {
        result.push('/');
    }
    result.push_str(&out.join("/"));
    if trailing_slash && !result.ends_with('/') {
        result.push('/');
    }
    result
}

// ---------------------------------------------------------------------------------------------
// resolveRelativeUrls
// ---------------------------------------------------------------------------------------------

static HREF: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("[href]"));
static SRC: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("[src]"));
static SRCSET: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("[srcset]"));
static POSTER: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("[poster]"));
static BASE_HREF: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("base[href]"));

/// `srcset` entries are delimited by their width/density descriptor, not by the comma: a CDN
/// transform URL may itself contain commas.
static SRCSET_ENTRY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)(.+?)\s+(\d+(?:\.\d+)?[wx])").unwrap());

/// The character class JavaScript's `\s` denotes. Not Rust's: JS excludes U+0085 NEL, which is
/// a control rather than a space separator, and includes U+FEFF, which Rust does not.
fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{9}'..='\u{d}'
            | '\u{20}'
            | '\u{a0}'
            | '\u{feff}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

/// `String.prototype.trim()`, which is not `str::trim()` -- see [`is_js_whitespace`].
fn js_trim(s: &str) -> &str {
    s.trim_matches(is_js_whitespace)
}

/// Rewrite every relative `href`/`src`/`srcset`/`poster` under `element` to an absolute URL.
///
/// `doc_url` is the page URL; a `<base href>` anywhere in `doc` overrides it, as it does for the
/// browser. A blank `doc_url` leaves the tree alone, which is upstream's early return.
pub fn resolve_relative_urls(element: &NodeRef<'_>, doc: &Document, doc_url: &str) {
    if doc_url.is_empty() {
        return;
    }

    let mut base_url = doc_url.to_string();
    if let Some(matcher) = BASE_HREF.as_ref() {
        if let Some(base_el) = doc.select_single_matcher(matcher).nodes().first() {
            if let Some(base_href) = base_el.attr("href") {
                // An unparseable `<base href>` falls back to the document URL.
                if let Some(resolved) = parse_url(doc_url)
                    .and_then(|d| resolve_url(&d, &base_href))
                    .or_else(|| parse_url(&base_href))
                {
                    base_url = resolved.href();
                }
            }
        }
    }
    let Some(base) = parse_url(&base_url) else {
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
        node.set_attr("srcset", &resolve_srcset(&srcset, &resolve));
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
        Some(resolved) => resolved.href(),
        None if normalized.is_empty() => url.to_string(),
        None => normalized.to_string(),
    }
}

/// Rewrite each candidate in a `srcset`, preserving its descriptor.
fn resolve_srcset(srcset: &str, resolve: &dyn Fn(&str) -> String) -> String {
    let mut entries: Vec<String> = Vec::new();
    let mut first = true;
    for caps in SRCSET_ENTRY.captures_iter(srcset) {
        let mut url = caps[1].trim();
        if !first {
            url = url.trim_start_matches(',').trim_start();
        }
        first = false;
        entries.push(format!("{} {}", resolve(url), &caps[2]));
    }
    if !entries.is_empty() {
        return entries.join(", ");
    }

    // Fallback for a srcset whose candidates carry no descriptor at all. Splitting on JS
    // whitespace rather than `split_whitespace` keeps `/\s+/`'s character set, which differs
    // from Rust's at U+0085 and U+FEFF.
    srcset
        .split(',')
        .map(|entry| {
            let mut parts: Vec<String> = js_trim(entry)
                .split(is_js_whitespace)
                .filter(|p| !p.is_empty())
                .map(String::from)
                .collect();
            if let Some(first) = parts.first_mut() {
                *first = resolve(first);
            }
            parts.join(" ")
        })
        .collect::<Vec<_>>()
        .join(", ")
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
    fn falls_back_to_a_comma_split_when_no_candidate_has_a_descriptor() {
        let resolve = |u: &str| resolve_one(&parse_url("https://example.com/").unwrap(), u);
        assert_eq!(
            resolve_srcset("/a.png, /b.png", &resolve),
            "https://example.com/a.png, https://example.com/b.png"
        );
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
