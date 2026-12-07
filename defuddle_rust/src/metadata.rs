//! Port of `src/metadata.ts` -- `MetadataExtractor` (lines 1-770).
//!
//! Title, author, publication date, description, site name, image and language, pulled from
//! `<meta>` tags, schema.org JSON-LD and, when those fail, the markup around the `<h1>`.
//!
//! Three seams differ from the TypeScript and are handled here rather than at every call site:
//!
//! * **The inputs are gathered, not passed.** Upstream's `extract(doc, schemaOrgData, metaTags)`
//!   is fed by `Defuddle._collectMetaTags` and `Defuddle._extractSchemaOrgData`
//!   (`defuddle.ts` 1621-1683). Those two are transcribed here ([`collect_meta_tags`],
//!   [`extract_schema_org_data`]) so this module has the single entry point the crate asked for.
//!   `doc.location?.href`, which does not exist off-browser, arrives as the `url` argument.
//! * **JavaScript's string primitives are not Rust's.** `String.trim()` keeps U+0085 (NEL) and
//!   drops U+FEFF; Rust's `str::trim` does the opposite. `String.length` counts UTF-16 code
//!   units, so a 40-character Japanese byline is 40 to `length` and 120 to `str::len`. Every
//!   `trim` and `.length` upstream goes through [`js_trim`] and [`js_len`], and every `\s`/`\S`
//!   in a ported regex through [`WS`]/[`NOT_WS`], so a CJK page and a NEL-terminated meta tag
//!   behave exactly as they do upstream.
//! * **`element.cloneNode(true)` has no dom_query equivalent.** Upstream clones, deletes
//!   `script`/`style`/`noscript` from the clone, then reads `textContent`. Mutating the live
//!   document to read text would be visible to every later pass, so [`visible_text`] prunes
//!   those subtrees during the walk instead -- same nodes, same order, no mutation.

use dom_query::{Document, Matcher, NodeRef, Selection};
use regex::Regex;
use serde_json::Value;
use std::cell::RefCell;
use std::sync::LazyLock;

use crate::dom::{closest, compile, count_words, tag_name, IndexedTable};
use crate::urls::{parse_url, resolve_url};

/// Compile a selector literal from this file. A failure is a bug here, not bad input; the test
/// at the bottom asserts every literal below compiles, so this never fires in production.
fn matcher(selector: &str) -> Matcher {
    compile(selector).expect("selector literal in metadata.rs must compile")
}

static META: LazyLock<Matcher> = LazyLock::new(|| matcher("meta"));
static LD_JSON: LazyLock<Matcher> =
    LazyLock::new(|| matcher(r#"script[type="application/ld+json"]"#));
static CANONICAL: LazyLock<Matcher> = LazyLock::new(|| matcher(r#"link[rel="canonical"]"#));
static TITLE: LazyLock<Matcher> = LazyLock::new(|| matcher("title"));
static H1: LazyLock<Matcher> = LazyLock::new(|| matcher("h1"));
static HTML: LazyLock<Matcher> = LazyLock::new(|| matcher("html"));
static ICON: LazyLock<Matcher> = LazyLock::new(|| matcher("link[rel='icon']"));
static SHORTCUT_ICON: LazyLock<Matcher> = LazyLock::new(|| matcher("link[rel='shortcut icon']"));
static HTTP_EQUIV_LANG: LazyLock<Matcher> =
    LazyLock::new(|| matcher(r#"meta[http-equiv="Content-Language" i]"#));
static ABBR_PUBLISHED: LazyLock<Matcher> =
    LazyLock::new(|| matcher(r#"abbr[itemprop="datePublished"]"#));
static TIME: LazyLock<Matcher> = LazyLock::new(|| matcher("time"));
static P_OR_TIME: LazyLock<Matcher> = LazyLock::new(|| matcher("p, time"));
static ANCHOR: LazyLock<Matcher> = LazyLock::new(|| matcher("a"));
static BYLINE_PARTS: LazyLock<Matcher> = LazyLock::new(|| matcher("p, span, address"));
static TEXTAREA: LazyLock<Matcher> = LazyLock::new(|| matcher("textarea"));

/// `domAuthorSelectors` (line 172): selector plus the match count above which it is too
/// ambiguous to trust. `None` means "any number of matches".
const DOM_AUTHOR_SELECTORS: [(&str, Option<usize>); 4] = [
    (r#"[itemprop="author"]"#, None),
    (".author", Some(3)),
    (r#"[href*="/author/"]"#, Some(3)),
    (".authors a", Some(3)),
];

/// `a[rel~="author"], address[rel~="author"]` member by member, then [`DOM_AUTHOR_SELECTORS`],
/// matched in one walk of the document: `getAuthor` queries the whole document for each, and
/// changes nothing in between.
static AUTHOR_TABLE: LazyLock<IndexedTable> = LazyLock::new(|| {
    let mut selectors = vec![r#"a[rel~="author"]"#, r#"address[rel~="author"]"#];
    selectors.extend(DOM_AUTHOR_SELECTORS.iter().map(|(s, _)| *s));
    IndexedTable::new(&selectors).expect("selector literals in metadata.rs must compile")
});

/// Every selector literal in this file, for the compile test.
// Unused for now: written by one agent, re-implemented locally by another during the
// parallel port. Kept rather than deleted because the remaining passes are likely to want it.
#[allow(dead_code)]
const SELECTOR_LITERALS: [&str; 21] = [
    "textarea",
    "meta",
    r#"script[type="application/ld+json"]"#,
    r#"link[rel="canonical"]"#,
    "title",
    "h1",
    "html",
    "link[rel='icon']",
    "link[rel='shortcut icon']",
    r#"meta[http-equiv="Content-Language" i]"#,
    r#"abbr[itemprop="datePublished"]"#,
    "time",
    r#"a[rel~="author"], address[rel~="author"]"#,
    "p, time",
    "a",
    "p, span, address",
    r#"[itemprop="author"]"#,
    ".author",
    r#"[href*="/author/"]"#,
    ".authors a",
    "a[href]",
];

// ---------------------------------------------------------------------------------------------
// JavaScript string primitives
// ---------------------------------------------------------------------------------------------

/// ECMAScript's `WhiteSpace` + `LineTerminator`, which is what `String.trim()` removes.
///
/// Two characters separate it from Rust's `char::is_whitespace`: U+0085 (NEL) is whitespace to
/// Rust and *not* to JavaScript, and U+FEFF (ZWNBSP) is whitespace to JavaScript and not to Rust.
/// Both turn up in scraped metadata, so the difference is not theoretical.
pub(crate) fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{9}'      // TAB
            | '\u{a}'    // LF
            | '\u{b}'    // VT
            | '\u{c}'    // FF
            | '\u{d}'    // CR
            | '\u{20}'   // SP
            | '\u{a0}'   // NBSP
            | '\u{feff}' // ZWNBSP
            | '\u{2028}' // LS
            | '\u{2029}' // PS
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}'
    )
}

/// `String.prototype.trim()`, which is not `str::trim()` -- see [`is_js_whitespace`].
pub(crate) fn js_trim(s: &str) -> &str {
    s.trim_matches(is_js_whitespace)
}

/// `String.prototype.length`: UTF-16 code units, not bytes and not `char`s.
///
/// Every length threshold in this module is upstream's, and upstream measures in code units. A
/// byte count would reject a 40-character CJK byline from the `< 100` test at line 150; a `char`
/// count would accept a 60-emoji string the browser sees as 120 units.
fn js_len(s: &str) -> usize {
    s.chars().map(char::len_utf16).sum()
}

/// The character class JavaScript's `\s` denotes, for regexes ported verbatim.
pub(crate) const WS: &str = concat!(
    "[\\t\\x0B\\x0C \\u{A0}\\u{FEFF}\\n\\r\\u{2028}\\u{2029}",
    "\\u{1680}\\u{2000}-\\u{200A}\\u{202F}\\u{205F}\\u{3000}]"
);

/// JavaScript's `\S`.
const NOT_WS: &str = concat!(
    "[^\\t\\x0B\\x0C \\u{A0}\\u{FEFF}\\n\\r\\u{2028}\\u{2029}",
    "\\u{1680}\\u{2000}-\\u{200A}\\u{202F}\\u{205F}\\u{3000}]"
);

/// JavaScript's `.` -- which excludes U+2028/U+2029 and CR, where Rust's `.` only excludes LF.
const DOT: &str = "[^\\n\\r\\u{2028}\\u{2029}]";

/// `text.replace(/\s+/g, ' ')` with JavaScript's whitespace set.
fn collapse_js_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_ws = false;
    for ch in text.chars() {
        if is_js_whitespace(ch) {
            in_ws = true;
        } else {
            if in_ws {
                out.push(' ');
                in_ws = false;
            }
            out.push(ch);
        }
    }
    if in_ws {
        out.push(' ');
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Result type
// ---------------------------------------------------------------------------------------------

/// `DefuddleMetadata` (`types.ts` 1-14), minus the fields this module does not own.
///
/// `wordCount` and `parseTime` are returned as literal zeros upstream and filled in by the
/// caller after the content pass, so they are the caller's to carry rather than this struct's.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Metadata {
    pub title: String,
    pub description: String,
    pub domain: String,
    pub favicon: String,
    pub image: String,
    pub language: String,
    pub published: String,
    pub author: String,
    pub site: String,
    /// Every JSON-LD block on the page, flattened out of `@graph` and entity-decoded. Always an
    /// array, as upstream, even when the page carries no JSON-LD at all.
    pub schema_org_data: Value,
}

/// Extracts the page's metadata.
///
/// A transcription of `MetadataExtractor.extract` (line 5): it collects the page's `<meta>` tags
/// and JSON-LD first (which upstream's caller does), then resolves each field through the same
/// ordered candidate lists, in the same order, with the same thresholds.
///
/// Args:
///   doc: The parsed page. Read only -- nothing here mutates the document.
///   url: The URL the page was fetched from, standing in for `doc.location.href`. Pass `""` when
///     it is unknown; the canonical link and `og:url` are then consulted in upstream's order.
///
/// Returns:
///   The extracted [`Metadata`]. Every string field is `""` when nothing usable was found; no
///   field is ever `None`, matching upstream's `''` defaults.
pub fn extract(doc: &Document, url: &str) -> Metadata {
    let meta_tags = collect_meta_tags(doc);
    let schema = extract_schema_org_data(doc);

    let mut domain = String::new();
    let mut url = url.to_string();

    // Upstream wraps this block in a try/catch that falls back to `<base href>` when *reading*
    // `doc.location` throws. Nothing here can throw -- a bad URL is `None`, not an exception --
    // so that catch branch is unreachable and is not reproduced. The inner catch, which only
    // logs and leaves `domain` empty, is the `if let` below.
    if url.is_empty() {
        url = first_truthy(&[
            &|| meta_prop(&meta_tags, "og:url"),
            &|| meta_prop(&meta_tags, "twitter:url"),
            &|| get_schema_property(&schema, "url"),
            &|| get_schema_property(&schema, "mainEntityOfPage.url"),
            &|| get_schema_property(&schema, "mainEntity.url"),
            &|| get_schema_property(&schema, "WebSite.url"),
            &|| {
                select_first(doc, &CANONICAL)
                    .and_then(|n| n.attr("href"))
                    .map(|h| h.to_string())
                    .unwrap_or_default()
            },
        ]);
    }

    if !url.is_empty() {
        if let Some(parsed) = parse_url(&url) {
            domain = parsed
                .host
                .strip_prefix("www.")
                .unwrap_or(&parsed.host)
                .to_string();
        }
    }

    let site_name = get_site_name(&schema, &meta_tags);
    let (title, detected_site_name) = clean_title(
        &get_best_title(doc, &schema, &meta_tags, &domain, &site_name),
        &site_name,
    );
    let author = get_author(doc, &schema, &meta_tags);
    // Only use author as site fallback for short single-entity names (personal blogs);
    // multi-author strings with commas are not suitable as site identifiers.
    let author_as_site = if !author.is_empty() && !author.contains(',') {
        author.clone()
    } else {
        String::new()
    };
    // `siteName || detectedSiteName || authorAsSite || domain || ''`.
    let site = if !site_name.is_empty() {
        site_name.clone()
    } else if !detected_site_name.is_empty() {
        detected_site_name
    } else if !author_as_site.is_empty() {
        author_as_site
    } else {
        domain.clone()
    };

    Metadata {
        title,
        description: get_description(&schema, &meta_tags),
        domain,
        favicon: get_favicon(doc, &url, &meta_tags),
        image: get_image(&schema, &meta_tags),
        language: get_language(doc, &schema, &meta_tags),
        published: get_published(doc, &schema, &meta_tags, &url),
        author,
        site,
        schema_org_data: schema,
    }
}

// ---------------------------------------------------------------------------------------------
// Candidate selection
// ---------------------------------------------------------------------------------------------

/// `isPlaceholderValue` (line 72).
///
/// True for an unresolved template literal (`"#author.fullName}"`, `"{{title}}"`) or a string
/// with no letter and no digit (`". ."`, `"-"`), both of which CMSes emit for empty fields.
fn is_placeholder_value(s: &str) -> bool {
    if s.contains('{') || s.contains('}') {
        return true;
    }
    let mut chars = s.chars();
    if chars.next() == Some('#') && chars.next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return true;
    }
    !HAS_LETTER_OR_DIGIT.is_match(s)
}

/// `\p{L}` and `\p{N}` exactly -- narrower than `char::is_alphanumeric`, which also takes
/// `Other_Alphabetic` marks, so a string of bare combining marks stays a placeholder.
static HAS_LETTER_OR_DIGIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\p{L}\p{N}]").unwrap());

/// `firstValid` (line 81): the first candidate that is truthy and not a placeholder.
///
/// Takes thunks, as upstream does, so a schema tree walk behind a satisfied earlier candidate is
/// never run.
fn first_valid(thunks: &[&dyn Fn() -> String]) -> String {
    for thunk in thunks {
        let v = thunk();
        if !v.is_empty() && !is_placeholder_value(&v) {
            return v;
        }
    }
    String::new()
}

/// A `a || b || c` chain over strings: the first non-empty one.
///
/// Distinct from [`first_valid`] on purpose -- the URL chain at line 15 and `getImage` at line
/// 494 use plain truthiness and do *not* reject placeholders.
fn first_truthy(thunks: &[&dyn Fn() -> String]) -> String {
    for thunk in thunks {
        let v = thunk();
        if !v.is_empty() {
            return v;
        }
    }
    String::new()
}

// ---------------------------------------------------------------------------------------------
// Meta tags -- `defuddle.ts` `_collectMetaTags` (line 1671)
// ---------------------------------------------------------------------------------------------

/// One `<meta>` tag, upstream's `MetaTagItem`.
struct MetaTag {
    name: Option<String>,
    property: Option<String>,
    content: String,
}

/// Collects every `<meta>` with a non-empty `content`, as `_collectMetaTags` does.
fn collect_meta_tags(doc: &Document) -> Vec<MetaTag> {
    let mut tags = Vec::new();
    for meta in doc.select_matcher(&META).nodes() {
        let content = match meta.attr("content") {
            // Upstream's `if (content)` -- an absent *or* empty content attribute is skipped.
            Some(c) if !c.is_empty() => c.to_string(),
            _ => continue,
        };
        tags.push(MetaTag {
            name: meta.attr("name").map(|v| v.to_string()),
            property: meta.attr("property").map(|v| v.to_string()),
            content: decode_html_entities(&content),
        });
    }
    tags
}

/// Upstream's `attr` argument: `attr === 'name' ? tag.name : tag.property` (line 606).
#[derive(Clone, Copy)]
enum MetaAttr {
    Name,
    Property,
}

/// `getMetaContents(metaTags, "name", value)` (line 604).
fn meta_names(tags: &[MetaTag], value: &str) -> Vec<String> {
    meta_contents(tags, MetaAttr::Name, value)
}

/// `getMetaContents(metaTags, "property", value)` (line 604).
fn meta_props(tags: &[MetaTag], value: &str) -> Vec<String> {
    meta_contents(tags, MetaAttr::Property, value)
}

/// `getMetaContent(metaTags, "name", value)` (line 600): the first match, or `""`.
fn meta_name(tags: &[MetaTag], value: &str) -> String {
    meta_names(tags, value)
        .into_iter()
        .next()
        .unwrap_or_default()
}

/// `getMetaContent(metaTags, "property", value)` (line 600).
fn meta_prop(tags: &[MetaTag], value: &str) -> String {
    meta_props(tags, value)
        .into_iter()
        .next()
        .unwrap_or_default()
}

fn meta_contents(tags: &[MetaTag], attr: MetaAttr, value: &str) -> Vec<String> {
    let wanted = value.to_lowercase();
    tags.iter()
        .filter(|t| {
            let attribute_value = match attr {
                MetaAttr::Name => t.name.as_deref(),
                MetaAttr::Property => t.property.as_deref(),
            };
            // `attributeValue?.toLowerCase() === value.toLowerCase()`: an absent attribute is
            // `undefined`, which never equals a string.
            attribute_value.is_some_and(|a| a.to_lowercase() == wanted)
        })
        .map(|t| js_trim(&t.content).to_string())
        .collect()
}

/// `decodeHTMLEntities` (`utils/dom.ts` 29): assign to `textarea.innerHTML`, read `value`.
///
/// The HTML parser has already decoded entities in attribute values, so for meta tags this is
/// upstream's *second* decode and only changes doubly-encoded input (`&amp;amp;` -> `&`) --
/// reproduced rather than dropped, because it is observable. For JSON-LD it is the only decode
/// that happens: `<script>` content is raw text, which the parser leaves alone.
///
/// The leading `\n` in the wrapper is deliberate. The tokenizer drops one newline directly after
/// a `<textarea>` start tag; upstream's fragment parse has no start tag and so drops none, and
/// the extra newline is what makes the two agree on text that itself begins with a newline.
fn decode_html_entities(text: &str) -> String {
    // No ampersand, no character reference -- and this runs per meta tag and per JSON-LD string,
    // so the parse is worth skipping.
    if !text.contains('&') {
        return text.to_string();
    }
    let doc = Document::from(format!("<textarea>\n{text}</textarea>").as_str());
    match doc.select_single_matcher(&TEXTAREA).nodes().first() {
        Some(n) => n.text().to_string(),
        None => text.to_string(),
    }
}

// ---------------------------------------------------------------------------------------------
// schema.org -- `defuddle.ts` `_extractSchemaOrgData` (line 1621) and `getSchemaProperty` (696)
// ---------------------------------------------------------------------------------------------

// `[\s\S]` is "any character at all", which is `(?s:.)` here. The `$` of the line-comment arm is
// JavaScript's multiline `$`, which also ends at CR and U+2028/9 where Rust's ends only at LF --
// on a CRLF file that leaves the CR in the stripped output, which JSON.parse ignores as
// whitespace either way.
static SCHEMA_COMMENTS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"(?m)/\*(?s:.)*?\*/|^{WS}*//{DOT}*$")).unwrap());
/// The pattern of [`SCHEMA_COMMENTS`], the schema.org rung's comment cut, for a caller that must hold its own cut to
/// it: the `schema_comments` function in `lib.rs` gives it to `tests/test_parsers_reparse.py`, which holds
/// `parsers/reparse.py`'s `_COMMENTS` to it.
pub fn schema_comments_pattern() -> &'static str {
    SCHEMA_COMMENTS.as_str()
}
static SCHEMA_CDATA: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^{WS}*<!\[CDATA\[((?s:.)*?)\]\]>{WS}*$")).unwrap());
static SCHEMA_STRAY_MARKERS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(r"^{WS}*(?:\*/|/\*){WS}*|{WS}*(?:\*/|/\*){WS}*$")).unwrap()
});

/// Parses every `<script type="application/ld+json">` on the page, as `_extractSchemaOrgData`.
///
/// Returns an array of items: `@graph` members are spliced in at the top level, everything else
/// is pushed whole. A block that fails to parse is skipped (upstream logs and continues).
pub(crate) fn extract_schema_org_data(doc: &Document) -> Value {
    let mut items: Vec<Value> = Vec::new();

    for script in doc.select_matcher(&LD_JSON).nodes() {
        let raw = script.text().to_string();
        let stripped = SCHEMA_COMMENTS.replace_all(&raw, "");
        let stripped = SCHEMA_CDATA.replace(&stripped, "$1").into_owned();
        let stripped = SCHEMA_STRAY_MARKERS.replace_all(&stripped, "");
        let json = js_trim(&stripped);

        let Ok(parsed) = serde_json::from_str::<Value>(json) else {
            continue;
        };

        // Lifted out of the `match` so the borrow of `parsed` ends before the arm that moves it;
        // `jsonData['@graph']` on a non-object is `undefined`, which `get` reports as `None`.
        let graph: Option<Vec<Value>> = parsed.get("@graph").and_then(|g| g.as_array()).cloned();
        match graph {
            Some(graph) => items.extend(graph),
            None => items.push(parsed),
        }
    }

    let mut value = Value::Array(items);
    decode_strings_in_value(&mut value);
    value
}

/// `decodeStringsInObject` (line 1649): entity-decode every string, keys excepted.
fn decode_strings_in_value(value: &mut Value) {
    match value {
        Value::String(s) => {
            let decoded = decode_html_entities(s);
            *s = decoded;
        }
        Value::Array(a) => a.iter_mut().for_each(decode_strings_in_value),
        Value::Object(m) => m.values_mut().for_each(decode_strings_in_value),
        _ => {}
    }
}

/// JavaScript truthiness for a JSON value.
fn is_falsy(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        // Arrays and objects are truthy in JavaScript however empty they are.
        _ => false,
    }
}

/// `String(value)`, needed because upstream pushes raw values into a `string[]` and joins later.
fn js_string_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        Value::Array(a) => a
            .iter()
            .map(|e| {
                if e.is_null() {
                    String::new()
                } else {
                    js_string_of(e)
                }
            })
            .collect::<Vec<_>>()
            .join(","),
        // `String({})` really is this, and a schema whose `name` is an object reaches it.
        Value::Object(_) => "[object Object]".to_string(),
    }
}

/// `/^\[\d+\]$/` plus `parseInt`. `None` means "not an index step".
fn index_prop(prop: &str) -> Option<usize> {
    let inner = prop.strip_prefix('[')?.strip_suffix(']')?;
    if inner.is_empty() || !inner.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // An index past `usize` is past the end of any array, which is what JavaScript concludes too.
    Some(inner.parse::<usize>().unwrap_or(usize::MAX))
}

/// `getSchemaProperty` (line 696): dotted-path lookup over the JSON-LD items.
///
/// Two passes, as upstream: an exact one that only follows own properties, then -- if that found
/// nothing -- a loose one that also descends into nested objects looking for the path anywhere.
fn get_schema_property(schema: &Value, property: &str) -> String {
    if is_falsy(schema) {
        return String::new();
    }
    let props: Vec<&str> = property.split('.').collect();
    let mut results = search_schema(schema, &props, true);
    if results.is_empty() {
        results = search_schema(schema, &props, false);
    }

    // `[...new Set(results.filter(Boolean))]`: drop empties, keep first-seen order.
    let mut unique: Vec<String> = Vec::new();
    for r in results {
        if !r.is_empty() && !unique.contains(&r) {
            unique.push(r);
        }
    }
    unique.join(", ")
}

fn search_schema(data: &Value, props: &[&str], exact: bool) -> Vec<String> {
    if let Value::String(s) = data {
        return if props.is_empty() {
            vec![s.clone()]
        } else {
            Vec::new()
        };
    }

    match data {
        Value::Array(items) => {
            if let Some(idx) = props.first().copied().and_then(index_prop) {
                // `if (data[index])` -- a falsy element ends the walk, it does not descend.
                return match items.get(idx) {
                    Some(v) if !is_falsy(v) => search_schema(v, &props[1..], exact),
                    _ => Vec::new(),
                };
            }
            if props.is_empty() && items.iter().all(|i| i.is_string() || i.is_number()) {
                return items.iter().map(js_string_of).collect();
            }
            items
                .iter()
                .flat_map(|i| search_schema(i, props, exact))
                .collect()
        }
        Value::Object(map) => {
            let (current, remaining) = match props.split_first() {
                Some((c, r)) => (*c, r),
                None => ("", &[][..]),
            };

            // `if (!currentProp)` -- no path left, or an empty segment from a path like "a..b".
            if current.is_empty() {
                return match map.get("name") {
                    Some(name) if !is_falsy(name) => vec![js_string_of(name)],
                    _ => Vec::new(),
                };
            }

            // `hasOwnProperty`: a key present with a null value still counts, and recursing into
            // null yields nothing -- which is what upstream gets too.
            if let Some(v) = map.get(current) {
                return search_schema(v, remaining, true);
            }

            if !exact {
                let mut nested = Vec::new();
                for v in map.values() {
                    // `typeof data[key] === 'object'` is true for arrays and for null as well.
                    if v.is_object() || v.is_array() || v.is_null() {
                        nested.extend(search_schema(v, props, false));
                    }
                }
                if !nested.is_empty() {
                    return nested;
                }
            }

            Vec::new()
        }
        // Numbers, booleans and null: `!data || typeof data !== 'object'`.
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------------------------------
// DOM helpers
// ---------------------------------------------------------------------------------------------

fn select_all<'a>(doc: &'a Document, m: &Matcher) -> Vec<NodeRef<'a>> {
    doc.select_matcher(m).nodes().to_vec()
}

fn select_first<'a>(doc: &'a Document, m: &Matcher) -> Option<NodeRef<'a>> {
    doc.select_single_matcher(m).nodes().first().copied()
}

/// `element.querySelectorAll(...)`: descendants only, in document order.
fn select_within<'a>(node: &NodeRef<'a>, m: &Matcher) -> Vec<NodeRef<'a>> {
    Selection::from(*node).select_matcher(m).nodes().to_vec()
}

/// `element.textContent`: every descendant text node, `<script>` and `<style>` included.
fn text_content(node: &NodeRef<'_>) -> String {
    node.text().to_string()
}

/// `textContent` of upstream's pruned clone: `script`, `style` and `noscript` subtrees omitted.
///
/// The root itself is never pruned -- upstream's `clone.querySelectorAll` only reaches
/// descendants, so calling this on a `<noscript>` still returns its text.
fn visible_text(node: &NodeRef<'_>) -> String {
    let mut out = String::new();
    if node.is_text() {
        out.push_str(&node.text());
    }
    let mut stack: Vec<NodeRef<'_>> = node.children().into_iter().rev().collect();
    while let Some(n) = stack.pop() {
        if n.is_element() {
            let tag = tag_name(&n);
            if tag == "script" || tag == "style" || tag == "noscript" {
                continue;
            }
        }
        if n.is_text() {
            out.push_str(&n.text());
        }
        // Reversed so that popping yields document order, which decides which child
        // `getAuthorName` returns first.
        stack.extend(n.children().into_iter().rev());
    }
    out
}

/// Descendant elements with one of `tags`, skipping the subtrees upstream's clone deleted.
///
/// A `<span>` inside a `<noscript>` is gone from upstream's clone before `querySelectorAll` runs,
/// so it must not be a candidate here either.
fn visible_descendant_elements<'a>(node: &NodeRef<'a>, tags: &[&str]) -> Vec<NodeRef<'a>> {
    let mut found = Vec::new();
    let mut stack: Vec<NodeRef<'a>> = node.children().into_iter().rev().collect();
    while let Some(n) = stack.pop() {
        if n.is_element() {
            let tag = tag_name(&n);
            if tag == "script" || tag == "style" || tag == "noscript" {
                continue;
            }
            if tags.contains(&tag.as_str()) {
                found.push(n);
            }
        }
        stack.extend(n.children().into_iter().rev());
    }
    found
}

/// `getVisibleText` (line 671).
fn get_visible_text(el: &NodeRef<'_>) -> String {
    js_trim(&collapse_js_whitespace(&visible_text(el))).to_string()
}

/// `getAuthorName` (line 680).
///
/// Author cards wrap name, role and avatar in one element, so a short child beats the
/// concatenated whole.
fn get_author_name(el: &NodeRef<'_>) -> String {
    let text = js_trim(&collapse_js_whitespace(&visible_text(el))).to_string();
    if text.is_empty() {
        return String::new();
    }

    for child in visible_descendant_elements(el, &["span", "a", "p"]) {
        let child_text = js_trim(&collapse_js_whitespace(&visible_text(&child))).to_string();
        let len = js_len(&child_text);
        if (2..=50).contains(&len) && child_text != text {
            return child_text;
        }
    }

    if js_len(&text) <= 100 {
        text
    } else {
        String::new()
    }
}

// ---------------------------------------------------------------------------------------------
// Author -- `getAuthor` (line 89)
// ---------------------------------------------------------------------------------------------

/// `/(.*),\s(.*)/` -- greedy, so it splits at the *last* ", " on the line. `.` is JavaScript's,
/// which stops at CR and U+2028/9 as well as LF.
static SURNAME_FIRST: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"({DOT}*),{WS}({DOT}*)")).unwrap());

/// What `getAuthor` queries the document for, from one walk: the elements matching
/// `a[rel~="author"], address[rel~="author"]` -- an element matching either member matches the list,
/// and is in it once -- and each of [`DOM_AUTHOR_SELECTORS`]' matches, in document order.
#[allow(clippy::type_complexity)]
fn author_queries(doc: &Document) -> (Vec<NodeRef<'_>>, Vec<Vec<NodeRef<'_>>>) {
    let mut rel_author_els = Vec::new();
    let mut dom_matches = vec![Vec::new(); DOM_AUTHOR_SELECTORS.len()];
    let mut test = AUTHOR_TABLE.tester();
    let mut hits = Vec::new();
    for node in doc.root().descendants_it() {
        test(&node, &mut hits);
        if hits.iter().any(|&i| i < 2) {
            rel_author_els.push(node);
        }
        for &i in hits.iter().filter(|&&i| i >= 2) {
            dom_matches[i - 2].push(node);
        }
    }
    (rel_author_els, dom_matches)
}

fn get_author(doc: &Document, schema: &Value, meta: &[MetaTag]) -> String {
    // 1. Meta tags -- a single string, possibly comma-separated.
    let authors_string = first_valid(&[
        &|| meta_name(meta, "sailthru.author"),
        &|| meta_prop(meta, "article:author"),
        &|| meta_prop(meta, "author"),
        &|| meta_name(meta, "author"),
        &|| meta_name(meta, "byl"),
        &|| meta_name(meta, "authorList"),
    ]);
    if !authors_string.is_empty() {
        let cleaned = clean_author_string(&authors_string);
        if !cleaned.is_empty() {
            return cleaned;
        }
    }

    // Research-paper conventions: repeated tags, one author each, often "Surname, Given".
    let mut authors_strings: Vec<String> = meta_names(meta, "citation_author")
        .into_iter()
        .filter(|s| !is_placeholder_value(s))
        .collect();
    if authors_strings.is_empty() {
        authors_strings = meta_props(meta, "dc.creator")
            .into_iter()
            .filter(|s| !is_placeholder_value(s))
            .collect();
    }
    if !authors_strings.is_empty() {
        return authors_strings
            .iter()
            .map(|s| {
                if !s.contains(',') {
                    return js_trim(s).to_string();
                }
                match SURNAME_FIRST.captures(s) {
                    Some(c) => format!("{} {}", &c[2], &c[1]),
                    None => js_trim(s).to_string(),
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
    }

    // 2. Schema.org, deduplicated if it is a list.
    //
    // `author.[].name` is dead weight upstream and is kept only for fidelity: no object has a
    // property literally named "[]", and the array step that would consume it is only reached
    // with `isExactMatch` already forced back to true, so it can never resolve.
    let mut schema_authors = get_schema_property(schema, "author.name");
    if schema_authors.is_empty() {
        schema_authors = get_schema_property(schema, "author.[].name");
    }
    if !schema_authors.is_empty() {
        let parts: Vec<String> = schema_authors
            .split(',')
            .map(|p| js_trim(strip_one_trailing_comma(js_trim(p))).to_string())
            .filter(|p| !p.is_empty() && !is_placeholder_value(p))
            .collect();
        if !parts.is_empty() {
            let mut unique = dedupe(parts);
            if unique.len() > 10 {
                unique.truncate(10);
            }
            return unique.join(", ");
        }
    }

    // 3. DOM elements.

    let (rel_author_els, dom_matches) = author_queries(doc);

    // Short-circuit on rel="author": running before `.author` stops a container that wraps a bio
    // from contributing bio text to the collection below.
    if !rel_author_els.is_empty() && rel_author_els.len() <= 3 {
        let mut rel_names: Vec<String> = Vec::new();
        for el in &rel_author_els {
            let text = get_visible_text(el);
            let lower = text.to_lowercase();
            if !text.is_empty()
                && js_len(&text) < 100
                && lower != "author"
                && lower != "authors"
                && !is_placeholder_value(&text)
            {
                rel_names.push(text);
            }
        }
        let unique_rel_names = dedupe(rel_names);
        if !unique_rel_names.is_empty() {
            return unique_rel_names.join(", ");
        }
    }

    let mut collected: Vec<String> = Vec::new();
    // `addDomAuthor` (line 159).
    let mut add_dom_author = |value: &str| {
        if value.is_empty() {
            return;
        }
        for name_part in value.split(',') {
            let cleaned = collapse_js_whitespace(name_part);
            let cleaned = js_trim(strip_one_trailing_comma(js_trim(&cleaned))).to_string();
            let lower = cleaned.to_lowercase();
            if !cleaned.is_empty()
                && lower != "author"
                && lower != "authors"
                && !is_placeholder_value(&cleaned)
            {
                collected.push(cleaned);
            }
        }
    };

    for ((_, max_matches), matches) in DOM_AUTHOR_SELECTORS.iter().zip(dom_matches) {
        // maxMatches: skip ambiguous selectors with too many matches (testimonials, comments,
        // contributor lists).
        if let Some(max) = *max_matches {
            if matches.len() > max {
                continue;
            }
        }
        for el in &matches {
            add_dom_author(&get_author_name(el));
        }
    }

    if !collected.is_empty() {
        let mut unique = dedupe(
            collected
                .iter()
                .map(|n| js_trim(n).to_string())
                .filter(|n| !n.is_empty())
                .collect(),
        );
        // Remove entries that are superstrings of a shorter entry already present. Computed
        // against the pre-filter list, as upstream's `some` closure is -- filtering in place
        // would let an entry survive because the entry that shadowed it was already gone.
        if unique.len() > 1 {
            let all = unique.clone();
            unique.retain(|a| !all.iter().any(|b| b != a && a.contains(b.as_str())));
        }
        if !unique.is_empty() {
            if unique.len() > 10 {
                unique.truncate(10);
            }
            return unique.join(", ");
        }
    }

    // 4. Author near the article heading.
    let Some(h1) = select_first(doc, &H1) else {
        return String::new();
    };

    // Siblings of the h1, looking for date-adjacent author names.
    let mut sibling = h1.next_element_sibling();
    let mut i = 0;
    while i < 3 {
        let Some(current) = sibling else { break };
        let sibling_text = js_trim(&text_content(&current)).to_string();
        // Check both combined text and individual children -- some DOMs omit whitespace between
        // elements, which breaks word-boundary matching.
        let child_els = select_within(&current, &P_OR_TIME);
        let has_date_child = child_els
            .iter()
            .any(|el| !parse_date_text(js_trim(&text_content(el))).is_empty());
        let has_sibling_date = !parse_date_text(&sibling_text).is_empty() || has_date_child;

        if has_sibling_date {
            let links = select_within(&current, &ANCHOR);
            // Only treat the link as an author if there is exactly one -- multiple links indicate
            // category/tag lists, not a byline.
            if links.len() == 1 {
                let link_text = js_trim(&text_content(&links[0])).replace('\u{a0}', " ");
                if !link_text.is_empty()
                    && js_len(&link_text) < 100
                    && parse_date_text(&link_text).is_empty()
                {
                    return link_text;
                }
            }
            // Plain-text author in a non-date <p> child. Guard: the date must be in a <p>/<time>
            // child (not just anywhere in the combined text), and the sibling must be a short
            // metadata-only block to avoid treating article sections as bylines.
            if has_date_child && js_len(&sibling_text) < 300 {
                for p in &child_els {
                    if tag_name(p) != "p" {
                        continue;
                    }
                    let p_text = js_trim(&text_content(p)).replace('\u{a0}', " ");
                    if !p_text.is_empty()
                        && js_len(&p_text) < 150
                        && parse_date_text(&p_text).is_empty()
                    {
                        return p_text;
                    }
                }
            }
        }

        sibling = current.next_element_sibling();
        i += 1;
    }

    // "By ..." bylines near the h1: its siblings, then its ancestors' siblings, 3 levels up.
    let mut byline_scope = Some(h1);
    let mut depth = 0;
    while depth < 3 {
        let Some(scope) = byline_scope else { break };

        let mut candidate = scope.prev_element_sibling();
        let mut j = 0;
        while j < 3 {
            let Some(c) = candidate else { break };
            if let Some(result) = extract_byline(&c) {
                return result;
            }
            candidate = c.prev_element_sibling();
            j += 1;
        }

        let mut candidate = scope.next_element_sibling();
        let mut j = 0;
        while j < 3 {
            let Some(c) = candidate else { break };
            if let Some(result) = extract_byline(&c) {
                return result;
            }
            candidate = c.next_element_sibling();
            j += 1;
        }

        byline_scope = scope.parent().filter(|p| p.is_element());
        depth += 1;
    }

    String::new()
}

/// `/^By\s+([A-Z].+)$/i` -- the `i` flag also loosens `[A-Z]`, so "by jane" matches too.
static BYLINE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"(?i)^By{WS}+([A-Z]{DOT}+)$")).unwrap());

/// `extractByline` (line 265): the element itself, then its `p`/`span`/`address` descendants.
fn extract_byline(el: &NodeRef<'_>) -> Option<String> {
    let mut candidates = vec![*el];
    candidates.extend(select_within(el, &BYLINE_PARTS));

    for candidate in &candidates {
        let text = js_trim(&text_content(candidate)).replace('\u{a0}', " ");
        if !text.is_empty() && js_len(&text) < 50 {
            if let Some(c) = BYLINE.captures(&text) {
                return Some(js_trim(&c[1]).to_string());
            }
        }
    }
    None
}

static BY_PREFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"(?i)^by{WS}+")).unwrap());
static URL_IN_TEXT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"(?i)\(?{WS}*https?://{NOT_WS}+{WS}*\)?")).unwrap());
static AND_SEPARATOR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"(?i),?{WS}+and{WS}+")).unwrap());
static TRAILING_SEPARATOR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"{WS}*[-–—|]{WS}*$")).unwrap());

/// `cleanAuthorString` (line 280).
fn clean_author_string(s: &str) -> String {
    let s = BY_PREFIX.replace(s, "");
    let s = URL_IN_TEXT.replace_all(&s, "");
    let s = AND_SEPARATOR.replace_all(&s, ", ");
    let s = TRAILING_SEPARATOR.replace_all(&s, "");
    js_trim(&s).to_string()
}

/// `.replace(/,$/, '')`: one trailing comma, not every trailing comma.
fn strip_one_trailing_comma(s: &str) -> &str {
    s.strip_suffix(',').unwrap_or(s)
}

/// `[...new Set(values)]`: first-seen order, duplicates dropped.
fn dedupe(values: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(values.len());
    for v in values {
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Site name and title -- `getSiteName` (292), `getBestTitle` (314), `cleanTitle` (357)
// ---------------------------------------------------------------------------------------------

fn get_site_name(schema: &Value, meta: &[MetaTag]) -> String {
    let candidate = first_valid(&[
        &|| get_schema_property(schema, "publisher.name"),
        &|| meta_prop(meta, "og:site_name"),
        &|| meta_name(meta, "og:site_name"),
        &|| get_schema_property(schema, "WebSite.name"),
        &|| get_schema_property(schema, "sourceOrganization.name"),
        &|| meta_name(meta, "copyright"),
        &|| get_schema_property(schema, "copyrightHolder.name"),
        &|| get_schema_property(schema, "isPartOf.name"),
        &|| meta_name(meta, "application-name"),
    ]);

    // Some pages set og:site_name to the full page title; too long to be a real site name.
    if !candidate.is_empty() && count_words(&candidate) > 6 {
        return String::new();
    }
    candidate
}

fn get_best_title(
    doc: &Document,
    schema: &Value,
    meta: &[MetaTag],
    domain: &str,
    site_name: &str,
) -> String {
    // Upstream builds this array eagerly, so every candidate is evaluated even when the first
    // one wins. Kept eager: `getBestTitle` inspects the whole list, not just its head.
    let candidates: Vec<String> = [
        meta_prop(meta, "og:title"),
        meta_name(meta, "twitter:title"),
        get_schema_property(schema, "headline"),
        meta_name(meta, "title"),
        meta_name(meta, "sailthru.title"),
        select_first(doc, &TITLE)
            .map(|n| js_trim(&text_content(&n)).to_string())
            .unwrap_or_default(),
        select_first(doc, &H1)
            .map(|n| js_trim(&text_content(&n)).to_string())
            .unwrap_or_default(),
    ]
    .into_iter()
    .filter(|c| !c.is_empty() && !is_placeholder_value(c))
    .collect();

    if candidates.is_empty() {
        return String::new();
    }

    let mut author_meta = meta_prop(meta, "author");
    if author_meta.is_empty() {
        author_meta = meta_name(meta, "author");
    }

    // Pre-normalize identifiers once rather than per candidate.
    let author_norm = js_trim(&author_meta).to_lowercase();
    let site_norm = js_trim(site_name).to_lowercase();
    let domain_norm = if domain.is_empty() {
        String::new()
    } else {
        // `/\.[^.]+$/` needs at least one character after the dot, so a trailing dot is kept.
        let base = match domain.rfind('.') {
            Some(i) if i + 1 < domain.len() => &domain[..i],
            _ => domain,
        };
        base.to_lowercase()
            .chars()
            .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
            .collect()
    };

    // First candidate that is not a site identifier; the first candidate if all of them are.
    candidates
        .iter()
        .find(|c| !is_site_identifier(c, &author_norm, &site_norm, &domain_norm))
        .unwrap_or(&candidates[0])
        .clone()
}

/// `isSiteIdentifier` (line 343).
fn is_site_identifier(
    candidate: &str,
    author_norm: &str,
    site_norm: &str,
    domain_norm: &str,
) -> bool {
    let norm = js_trim(candidate).to_lowercase();

    if !author_norm.is_empty() && norm == author_norm {
        return true;
    }
    if !site_norm.is_empty() && norm == site_norm {
        return true;
    }
    if !domain_norm.is_empty() {
        let candidate_norm: String = norm
            .chars()
            .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
            .collect();
        if candidate_norm == domain_norm {
            return true;
        }
    }
    false
}

/// `separators` (line 360), as a regex fragment.
const SEPARATORS: &str = r"[|\-–—/·]";

static ALL_SEPARATORS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"{WS}+{SEPARATORS}{WS}+")).unwrap());
static STRONG_SEPARATORS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"{WS}+[|/·]{WS}+")).unwrap());
static DASH_SEPARATORS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"{WS}+[-–—]{WS}+")).unwrap());

thread_local! {
    /// The last site name's two title patterns, compiled.
    static SITE_PATTERNS: RefCell<Option<(String, [Option<Regex>; 2])>> = const { RefCell::new(None) };
}

/// `cleanTitle` (line 357): strips a trailing or leading site name from the title.
///
/// Returns `(title, detectedSiteName)`; the second element is `""` unless a site name was
/// actually recognised and removed.
fn clean_title(title: &str, site_name: &str) -> (String, String) {
    if title.is_empty() {
        return (title.to_string(), String::new());
    }

    // Site-name-based removal, skipped when the site name *is* the title (broken metadata) or is
    // too long to be one.
    if !site_name.is_empty()
        && site_name.to_lowercase() != title.to_lowercase()
        && count_words(site_name) <= 6
    {
        let site_name_lower = site_name.to_lowercase();
        // `regex::escape` escapes a wider set than upstream's `/[.*+?^${}()|[\]\\]/g` (it also
        // takes `-`, `&`, whitespace); escaping more characters cannot change what matches.
        let escaped = regex::escape(site_name);

        // "Title | Site Name" or "Site Name | Title", exactly. Both need a separator, which no
        // case folding makes of anything else; and the two regexes are compiled once per site
        // name, as the retry ladder cleans the same title on every run.
        if title.contains(['|', '-', '\u{2013}', '\u{2014}', '/', '\u{b7}']) {
            let replaced = SITE_PATTERNS.with_borrow_mut(|cache| {
                if cache.as_ref().is_none_or(|(name, _)| name != site_name) {
                    let patterns = [
                        format!(r"(?i){WS}*{SEPARATORS}{WS}*{escaped}{WS}*$"),
                        format!(r"(?i)^{WS}*{escaped}{WS}*{SEPARATORS}{WS}*"),
                    ];
                    *cache = Some((site_name.to_string(), patterns.map(|p| Regex::new(&p).ok())));
                }
                let (_, regexes) = cache.as_ref().expect("filled above");
                regexes
                    .iter()
                    .flatten()
                    .find(|regex| regex.is_match(title))
                    .map(|regex| {
                        // `String.replace` with a non-global regex replaces the first match only,
                        // which is what `Regex::replace` does.
                        js_trim(&regex.replace(title, "")).to_string()
                    })
            });
            if let Some(cleaned) = replaced {
                return (cleaned, site_name.to_string());
            }
        }

        // Fuzzy match: the title may use an abbreviated site name -- og:site_name="MDN Web Docs"
        // against a title ending "| MDN".
        let positions: Vec<(usize, usize)> = ALL_SEPARATORS
            .find_iter(title)
            .map(|m| (m.start(), m.len()))
            .collect();

        if !positions.is_empty() {
            // Suffix: if the last segment matches the site name, strip adjacent category
            // segments too ("CORS - HTTP | MDN" -> "CORS").
            let (last_index, last_len) = positions[positions.len() - 1];
            let last_segment = js_trim(&title[last_index + last_len..]).to_lowercase();
            if !last_segment.is_empty() && site_name_lower.contains(&last_segment) {
                let mut cut_index = last_index;
                for i in (0..positions.len() - 1).rev() {
                    let (index, len) = positions[i];
                    let segment = js_trim(&title[index + len..cut_index]);
                    if count_words(segment) > 3 {
                        break;
                    }
                    cut_index = index;
                }
                return (
                    js_trim(&title[..cut_index]).to_string(),
                    site_name.to_string(),
                );
            }

            // Prefix: same, in the other direction.
            let (first_index, first_len) = positions[0];
            let prefix_segment = js_trim(&title[..first_index]).to_lowercase();
            if !prefix_segment.is_empty() && site_name_lower.contains(&prefix_segment) {
                let mut cut_index = first_index + first_len;
                for &(index, len) in positions.iter().skip(1) {
                    let segment = js_trim(&title[cut_index..index]);
                    if count_words(segment) > 3 {
                        break;
                    }
                    cut_index = index + len;
                }
                return (
                    js_trim(&title[cut_index..]).to_string(),
                    site_name.to_string(),
                );
            }
        }
    }

    // Heuristic fallback. Strong separators (|, /, ·) are unambiguous, so both ends are tried.
    if let Some(result) = try_separator_split(title, &STRONG_SEPARATORS, false, |t, s| {
        s <= 3 && t >= 2 && t >= s * 2
    }) {
        return result;
    }

    // Dashes are common *within* titles, so only the suffix position, and with stricter guards.
    if let Some(result) = try_separator_split(title, &DASH_SEPARATORS, true, |t, s| {
        s <= 2 && t >= 2 && t > s
    }) {
        return result;
    }

    (js_trim(title).to_string(), String::new())
}

/// `trySeparatorSplit` (line 449).
fn try_separator_split(
    title: &str,
    pattern: &Regex,
    suffix_only: bool,
    guard: impl Fn(usize, usize) -> bool,
) -> Option<(String, String)> {
    let positions: Vec<(usize, usize)> = pattern
        .find_iter(title)
        .map(|m| (m.start(), m.len()))
        .collect();
    if positions.is_empty() {
        return None;
    }

    let (last_index, last_len) = positions[positions.len() - 1];
    let suffix_title = js_trim(&title[..last_index]).to_string();
    let suffix_site = js_trim(&title[last_index + last_len..]).to_string();
    if guard(count_words(&suffix_title), count_words(&suffix_site)) {
        return Some((suffix_title, suffix_site));
    }

    if !suffix_only {
        let (first_index, first_len) = positions[0];
        let prefix_site = js_trim(&title[..first_index]).to_string();
        let prefix_title = js_trim(&title[first_index + first_len..]).to_string();
        if guard(count_words(&prefix_title), count_words(&prefix_site)) {
            return Some((prefix_title, prefix_site));
        }
    }

    None
}

// ---------------------------------------------------------------------------------------------
// Description, image, language, favicon
// ---------------------------------------------------------------------------------------------

/// `getDescription` (line 482).
fn get_description(schema: &Value, meta: &[MetaTag]) -> String {
    first_valid(&[
        &|| meta_name(meta, "description"),
        &|| meta_prop(meta, "description"),
        &|| meta_prop(meta, "og:description"),
        &|| get_schema_property(schema, "description"),
        &|| meta_name(meta, "twitter:description"),
        &|| meta_name(meta, "sailthru.description"),
    ])
}

/// `getImage` (line 493). Plain truthiness -- no placeholder filter here, unlike its neighbours.
fn get_image(schema: &Value, meta: &[MetaTag]) -> String {
    first_truthy(&[
        &|| meta_prop(meta, "og:image"),
        &|| meta_name(meta, "twitter:image"),
        &|| get_schema_property(schema, "image.url"),
        &|| meta_name(meta, "sailthru.image.full"),
    ])
}

/// `getLanguage` (line 503).
fn get_language(doc: &Document, schema: &Value, meta: &[MetaTag]) -> String {
    // 1. <html lang="...">
    let html_lang = select_first(doc, &HTML)
        .and_then(|n| n.attr("lang"))
        .map(|v| js_trim(&v).to_string())
        .unwrap_or_default();
    if !html_lang.is_empty() {
        return normalize_lang_code(&html_lang);
    }

    // 2. Content-Language meta tag
    let mut content_lang = meta_name(meta, "content-language");
    if content_lang.is_empty() {
        content_lang = meta_prop(meta, "og:locale");
    }
    if !content_lang.is_empty() {
        return normalize_lang_code(&content_lang);
    }

    // 3. http-equiv Content-Language, read straight off the DOM: `_collectMetaTags` keys on
    // `name`/`property` only, so an http-equiv tag never reaches the collection above.
    let http_equiv_lang = select_first(doc, &HTTP_EQUIV_LANG)
        .and_then(|n| n.attr("content"))
        .map(|v| js_trim(&v).to_string())
        .unwrap_or_default();
    if !http_equiv_lang.is_empty() {
        return normalize_lang_code(&http_equiv_lang);
    }

    // 4. Schema.org
    let schema_lang = get_schema_property(schema, "inLanguage");
    if !schema_lang.is_empty() {
        return normalize_lang_code(&schema_lang);
    }

    String::new()
}

/// Normalizes a language code to BCP 47 (`en_US` -> `en-US`), as og:locale needs.
fn normalize_lang_code(code: &str) -> String {
    code.replace('_', "-")
}

/// `getFavicon` (line 532).
fn get_favicon(doc: &Document, base_url: &str, meta: &[MetaTag]) -> String {
    let icon_from_meta = meta_prop(meta, "og:image:favicon");
    if !icon_from_meta.is_empty() {
        return icon_from_meta;
    }

    // Attribute selectors match the whole value, so `rel="shortcut icon"` is a separate query --
    // and neither query is case-insensitive, exactly as upstream wrote them.
    if let Some(href) = select_first(doc, &ICON).and_then(|n| n.attr("href")) {
        if !href.is_empty() {
            return href.to_string();
        }
    }
    if let Some(href) = select_first(doc, &SHORTCUT_ICON).and_then(|n| n.attr("href")) {
        if !href.is_empty() {
            return href.to_string();
        }
    }

    // `/^https?:\/\//` with no `i` flag: an uppercase scheme fails this test upstream too.
    if !base_url.is_empty() && (base_url.starts_with("http://") || base_url.starts_with("https://"))
    {
        if let Some(parsed) = parse_url(base_url) {
            return format!("{}/favicon.ico", parsed.origin());
        }
    }

    String::new()
}

// ---------------------------------------------------------------------------------------------
// Published date -- `getPublished` (554), `getTimeElement` (611), `parseDateText` (651)
// ---------------------------------------------------------------------------------------------

fn get_published(doc: &Document, schema: &Value, meta: &[MetaTag], url: &str) -> String {
    let result = first_valid(&[
        &|| get_schema_property(schema, "datePublished"),
        &|| meta_name(meta, "publishDate"),
        &|| meta_prop(meta, "article:published_time"),
        &|| {
            // `(el as HTMLElement).title` reflects the attribute and is `""` when absent.
            select_first(doc, &ABBR_PUBLISHED)
                .and_then(|n| n.attr("title"))
                .map(|v| js_trim(&v).to_string())
                .unwrap_or_default()
        },
        &|| get_time_element(doc, url),
        &|| meta_name(meta, "sailthru.date"),
    ]);
    if !result.is_empty() {
        return result;
    }

    // Date text near the article heading. Both directions: many layouts put the date in a byline
    // below the <h1>, others in a header block immediately above the title.
    let Some(h1) = select_first(doc, &H1) else {
        return String::new();
    };
    let found = first_valid(&[
        &|| scan_for_date(h1.next_element_sibling(), true, false),
        &|| scan_for_date(h1.prev_element_sibling(), false, true),
    ]);
    if !found.is_empty() {
        return found;
    }

    String::new()
}

/// `scan` (line 570): up to three siblings in one direction.
///
/// `children_only` is upstream's `childrenOnly`. Above the title only `<p>`/`<time>` children are
/// trusted: header blocks there mix in breadcrumbs whose loose text ("Blog | March 1, 2026") is
/// navigation, not the article's date.
fn scan_for_date(start: Option<NodeRef<'_>>, forward: bool, children_only: bool) -> String {
    let mut sibling = start;
    let mut i = 0;
    while i < 3 {
        let Some(current) = sibling else { break };

        // Children first -- some DOMs omit whitespace between elements, which breaks
        // word-boundary matching on the combined text.
        for child in select_within(&current, &P_OR_TIME) {
            let parsed = parse_date_text(js_trim(&text_content(&child)));
            if !parsed.is_empty() {
                return parsed;
            }
        }
        if !children_only {
            let parsed = parse_date_text(js_trim(&text_content(&current)));
            if !parsed.is_empty() {
                return parsed;
            }
        }

        sibling = if forward {
            current.next_element_sibling()
        } else {
            current.prev_element_sibling()
        };
        i += 1;
    }
    String::new()
}

/// `getTimeElement` (line 611).
fn get_time_element(doc: &Document, url: &str) -> String {
    for element in select_all(doc, &TIME) {
        // Related/suggested-post cards wrap their own date in an <a>, and that date is not the
        // current article's (upstream #295, openai.com blog).
        if is_linked_to_other_page(&element, url) {
            continue;
        }
        let datetime = element
            .attr("datetime")
            .map(|v| js_trim(&v).to_string())
            .unwrap_or_default();
        let content = if datetime.is_empty() {
            js_trim(&text_content(&element)).to_string()
        } else {
            datetime
        };
        if !content.is_empty() {
            return content;
        }
    }
    String::new()
}

/// `isLinkedToOtherPage` (line 628).
///
/// True only for a link to a *different* page on the *same* site. Self/permalink links and
/// in-page anchors still describe the current article, and so does an external link (a date
/// linking to its social-media thread), so both are kept.
fn is_linked_to_other_page(el: &NodeRef<'_>, page_url: &str) -> bool {
    if page_url.is_empty() {
        return false;
    }
    let Some(anchor) = closest(el, "a[href]") else {
        return false;
    };
    let href = anchor
        .attr("href")
        .map(|h| js_trim(&h).to_string())
        .unwrap_or_default();
    if href.is_empty() || href.starts_with('#') {
        return false;
    }
    // Upstream's `catch { return false }`: an unparseable URL keeps the element.
    let Some(current) = parse_url(page_url) else {
        return false;
    };
    let Some(target) = resolve_url(&current, &href) else {
        return false;
    };
    if target.origin() != current.origin() {
        return false; // external link -- keep
    }
    let norm = |p: &str| p.trim_end_matches('/').to_string();
    norm(&target.path) != norm(&current.path)
}

/// `MONTH_MAP` (line 645).
fn month_number(name: &str) -> &'static str {
    match name.to_lowercase().as_str() {
        "january" => "01",
        "february" => "02",
        "march" => "03",
        "april" => "04",
        "may" => "05",
        "june" => "06",
        "july" => "07",
        "august" => "08",
        "september" => "09",
        "october" => "10",
        "november" => "11",
        "december" => "12",
        _ => "",
    }
}

const MONTHS: &str =
    "January|February|March|April|May|June|July|August|September|October|November|December";

// `(?-u:\b)` is JavaScript's word boundary: `\w` there is `[A-Za-z0-9_]`, so a date followed by a
// CJK character *is* at a boundary. Rust's Unicode `\b` would disagree and refuse the match.
static DAY_MONTH_YEAR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)(?-u:\b)([0-9]{{1,2}}){WS}+({MONTHS}){WS}+([0-9]{{4}})(?-u:\b)"
    ))
    .unwrap()
});
static MONTH_DAY_YEAR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)(?-u:\b)({MONTHS}){WS}+([0-9]{{1,2}}),?{WS}+([0-9]{{4}})(?-u:\b)"
    ))
    .unwrap()
});

/// Parses a long-form English date out of free text.
///
/// A transcription of `parseDateText` (line 651), which recognises exactly two shapes:
/// "26 February 2025" (optionally weekday-prefixed) and "February 26, 2025".
///
/// Args:
///   text: Arbitrary text, typically a byline or a `<time>` element's contents.
///
/// Returns:
///   The date as `YYYY-MM-DDT00:00:00+00:00`, or `""` if neither shape is present. The time and
///   offset are literal: upstream invents midnight UTC rather than parsing one.
pub fn parse_date_text(text: &str) -> String {
    if let Some(c) = DAY_MONTH_YEAR.captures(text) {
        let day = format!("{:0>2}", &c[1]);
        let month = month_number(&c[2]);
        return format!("{}-{}-{}T00:00:00+00:00", &c[3], month, day);
    }

    if let Some(c) = MONTH_DAY_YEAR.captures(text) {
        let month = month_number(&c[1]);
        let day = format!("{:0>2}", &c[2]);
        return format!("{}-{}-{}T00:00:00+00:00", &c[3], month, day);
    }

    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The author queries from one walk are the queries made one at a time, on every fixture and
    /// on `rel` values `~=` must split: tokens, case, other tokens around it.
    #[test]
    fn author_queries_are_the_queries_made_one_at_a_time() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/defuddle");
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .expect("the upstream fixtures")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        let mut pages: Vec<String> = vec![concat!(
            r#"<body><a rel="author nofollow">A</a><a rel="Author">B</a><address rel="author">C</address>"#,
            r#"<a rel="co-author">D</a><span itemprop="author">E</span><p class="author x">F</p>"#,
            r#"<a href="/author/g">G</a><div class="authors"><a>H</a><b><a>I</a></b></div></body>"#
        )
        .to_string()];
        pages.extend(
            paths
                .iter()
                .map(|p| std::fs::read_to_string(p).unwrap_or_default()),
        );
        let ids = |nodes: &[NodeRef<'_>]| nodes.iter().map(|n| n.id).collect::<Vec<_>>();
        let rel = compile(r#"a[rel~="author"], address[rel~="author"]"#).expect("compiles");
        let mut found = 0usize;
        for html in &pages {
            let doc = Document::from(html.as_str());
            let (rel_els, dom) = author_queries(&doc);
            assert_eq!(ids(&rel_els), ids(doc.select_matcher(&rel).nodes()));
            for ((selector, _), matches) in DOM_AUTHOR_SELECTORS.iter().zip(&dom) {
                let m = compile(selector).expect("compiles");
                assert_eq!(
                    ids(matches),
                    ids(doc.select_matcher(&m).nodes()),
                    "{selector}"
                );
                found += matches.len();
            }
            found += rel_els.len();
        }
        assert!(found > 30, "{found}");
    }
    use crate::dom::unsupported;

    fn extract_html(html: &str) -> Metadata {
        extract(&Document::from(html), "")
    }

    #[test]
    fn every_selector_literal_compiles() {
        assert!(unsupported(SELECTOR_LITERALS).is_empty());
    }

    #[test]
    fn reads_the_ordinary_meta_tags() {
        let m = extract_html(
            r#"<html lang="en_GB"><head>
                 <meta property="og:title" content="A Perfectly Good Headline">
                 <meta name="description" content="What the page says.">
                 <meta property="og:image" content="https://ex.com/a.png">
                 <meta property="article:published_time" content="2026-03-01T10:00:00Z">
                 <meta name="author" content="By Jane Doe and John Roe">
                 <meta property="og:site_name" content="Example Times">
               </head><body><h1>A Perfectly Good Headline</h1></body></html>"#,
        );
        assert_eq!(m.title, "A Perfectly Good Headline");
        assert_eq!(m.description, "What the page says.");
        assert_eq!(m.image, "https://ex.com/a.png");
        assert_eq!(m.published, "2026-03-01T10:00:00Z");
        // "By " stripped and " and " normalized to a comma, by `cleanAuthorString`.
        assert_eq!(m.author, "Jane Doe, John Roe");
        assert_eq!(m.site, "Example Times");
        // og:locale-style underscores become BCP 47 hyphens.
        assert_eq!(m.language, "en-GB");
    }

    #[test]
    fn placeholder_values_are_rejected_in_order() {
        let m = extract_html(
            r##"<head><meta property="og:title" content="{{title}}">
               <meta name="twitter:title" content="#author.fullName}">
               <meta name="title" content="The Real Title"></head>"##,
        );
        assert_eq!(m.title, "The Real Title");
    }

    #[test]
    fn pulls_author_and_date_out_of_json_ld_graph() {
        let m = extract_html(
            r#"<head><script type="application/ld+json">
            {"@context":"https://schema.org","@graph":[
              {"@type":"WebSite","name":"Ignored Site"},
              {"@type":"Article","headline":"Graph Headline",
               "datePublished":"2025-06-05T00:00:00Z",
               "author":[{"@type":"Person","name":"Ada Lovelace"},
                         {"@type":"Person","name":"Alan Turing"}]}]}
            </script></head>"#,
        );
        assert_eq!(m.author, "Ada Lovelace, Alan Turing");
        assert_eq!(m.published, "2025-06-05T00:00:00Z");
        assert_eq!(m.title, "Graph Headline");
        // Surprising, and upstream's: the `WebSite.name` candidate looks for a *property* named
        // "WebSite", not for the `@type` of an entity, so a standard JSON-LD `WebSite` node
        // never satisfies it and the site stays empty. Ported as written.
        assert_eq!(m.site, "");
    }

    #[test]
    fn json_ld_comments_and_cdata_are_stripped_before_parsing() {
        let m = extract_html(
            "<head><script type=\"application/ld+json\">\n\
             // leading line comment\n\
             /* block */ {\"description\": \"Tom &amp; Jerry\"}\n\
             </script></head>",
        );
        // Script content is raw text, so the entity survives the parser and only upstream's
        // explicit decode removes it -- a naive port that trusts the DOM leaves "&amp;".
        assert_eq!(m.description, "Tom & Jerry");
    }

    /// `clean_title` as it was before its two exact-match regexes were cached and prefiltered.
    fn clean_title_reference(title: &str, site_name: &str) -> (String, String) {
        if title.is_empty() {
            return (title.to_string(), String::new());
        }

        // Site-name-based removal, skipped when the site name *is* the title (broken metadata) or is
        // too long to be one.
        if !site_name.is_empty()
            && site_name.to_lowercase() != title.to_lowercase()
            && count_words(site_name) <= 6
        {
            let site_name_lower = site_name.to_lowercase();
            // `regex::escape` escapes a wider set than upstream's `/[.*+?^${}()|[\]\\]/g` (it also
            // takes `-`, `&`, whitespace); escaping more characters cannot change what matches.
            let escaped = regex::escape(site_name);

            // "Title | Site Name" or "Site Name | Title", exactly.
            let patterns = [
                format!(r"(?i){WS}*{SEPARATORS}{WS}*{escaped}{WS}*$"),
                format!(r"(?i)^{WS}*{escaped}{WS}*{SEPARATORS}{WS}*"),
            ];
            for pattern in patterns {
                let Ok(regex) = Regex::new(&pattern) else {
                    continue;
                };
                if regex.is_match(title) {
                    // `String.replace` with a non-global regex replaces the first match only, which
                    // is what `Regex::replace` does.
                    return (
                        js_trim(&regex.replace(title, "")).to_string(),
                        site_name.to_string(),
                    );
                }
            }

            // Fuzzy match: the title may use an abbreviated site name -- og:site_name="MDN Web Docs"
            // against a title ending "| MDN".
            let positions: Vec<(usize, usize)> = ALL_SEPARATORS
                .find_iter(title)
                .map(|m| (m.start(), m.len()))
                .collect();

            if !positions.is_empty() {
                // Suffix: if the last segment matches the site name, strip adjacent category
                // segments too ("CORS - HTTP | MDN" -> "CORS").
                let (last_index, last_len) = positions[positions.len() - 1];
                let last_segment = js_trim(&title[last_index + last_len..]).to_lowercase();
                if !last_segment.is_empty() && site_name_lower.contains(&last_segment) {
                    let mut cut_index = last_index;
                    for i in (0..positions.len() - 1).rev() {
                        let (index, len) = positions[i];
                        let segment = js_trim(&title[index + len..cut_index]);
                        if count_words(segment) > 3 {
                            break;
                        }
                        cut_index = index;
                    }
                    return (
                        js_trim(&title[..cut_index]).to_string(),
                        site_name.to_string(),
                    );
                }

                // Prefix: same, in the other direction.
                let (first_index, first_len) = positions[0];
                let prefix_segment = js_trim(&title[..first_index]).to_lowercase();
                if !prefix_segment.is_empty() && site_name_lower.contains(&prefix_segment) {
                    let mut cut_index = first_index + first_len;
                    for &(index, len) in positions.iter().skip(1) {
                        let segment = js_trim(&title[cut_index..index]);
                        if count_words(segment) > 3 {
                            break;
                        }
                        cut_index = index + len;
                    }
                    return (
                        js_trim(&title[cut_index..]).to_string(),
                        site_name.to_string(),
                    );
                }
            }
        }

        // Heuristic fallback. Strong separators (|, /, ·) are unambiguous, so both ends are tried.
        if let Some(result) = try_separator_split(title, &STRONG_SEPARATORS, false, |t, s| {
            s <= 3 && t >= 2 && t >= s * 2
        }) {
            return result;
        }

        // Dashes are common *within* titles, so only the suffix position, and with stricter guards.
        if let Some(result) = try_separator_split(title, &DASH_SEPARATORS, true, |t, s| {
            s <= 2 && t >= 2 && t > s
        }) {
            return result;
        }

        (js_trim(title).to_string(), String::new())
    }

    /// The cached, prefiltered `clean_title` answers as the original on every pairing of a grid of
    /// titles and site names: each separator on each side, case and Unicode folds, whitespace
    /// JavaScript counts and Rust does not, regex metacharacters, and site names that alternate
    /// so the cache is refilled.
    #[test]
    fn clean_title_answers_as_before_its_regexes_were_cached() {
        let sites = [
            "Newsy",
            "MDN Web Docs",
            "MDN",
            "news.example (beta)",
            "C++ Weekly",
            "STRASSE",
            "Stra\u{df}e",
            "\u{212a}elvin",
            "kelvin",
            "",
            "one two three four five six seven",
        ];
        let separators = [
            "|", "-", "\u{2013}", "\u{2014}", "/", "\u{b7}", ":", "\u{2012}",
        ];
        // NO-BREAK SPACE is JavaScript whitespace; NEXT LINE is Rust's and not JavaScript's.
        let spaces = [" ", "\u{a0}\u{85}"];
        let mut titles: Vec<String> = vec![
            "Plain Title".into(),
            "Newsy".into(),
            "Title with no separator and Newsy".into(),
            "CORS - HTTP | MDN".into(),
            "".into(),
        ];
        for site in &sites[..9] {
            for sep in separators {
                for sp in spaces {
                    titles.push(format!("Some Article{sp}{sep}{sp}{site}"));
                    titles.push(format!("{}{sp}{sep}Some Article{sp}", site.to_uppercase()));
                }
            }
        }
        let mut checked = 0usize;
        for title in &titles {
            // Each site after a different one, and the first twice: the cache refilled and reused.
            for site in sites.iter().take(1).chain(sites.iter()) {
                assert_eq!(
                    clean_title(title, site),
                    clean_title_reference(title, site),
                    "{title:?} / {site:?}"
                );
                checked += 1;
            }
        }
        assert!(checked > 3_000, "{checked}");
    }

    #[test]
    fn strips_the_site_name_from_the_title_fuzzily() {
        // "MDN" is a substring of the og:site_name, and "HTTP" is a short breadcrumb segment.
        let m = extract_html(
            r#"<head><meta property="og:site_name" content="MDN Web Docs">
               <meta property="og:title" content="CORS - HTTP | MDN"></head>"#,
        );
        assert_eq!(m.title, "CORS");
        assert_eq!(m.site, "MDN Web Docs");
    }

    #[test]
    fn detects_a_site_name_from_a_strong_separator() {
        let m = extract_html(r#"<head><title>Some Long Article Title | Newsy</title></head>"#);
        assert_eq!(m.title, "Some Long Article Title");
        assert_eq!(m.site, "Newsy");
    }

    #[test]
    fn an_overlong_site_name_is_not_a_site_name() {
        // countWords(candidate) > 6 -- pages that set og:site_name to the whole title.
        let m = extract_html(
            r#"<head><meta property="og:site_name"
                 content="one two three four five six seven">
               <meta property="og:title" content="Actual Title"></head>"#,
        );
        assert_eq!(m.site, "");
        assert_eq!(m.title, "Actual Title");
    }

    #[test]
    fn finds_a_byline_next_to_the_heading() {
        let m = extract_html("<body><h1>Headline</h1><div><p>By Grace Hopper</p></div></body>");
        assert_eq!(m.author, "Grace Hopper");
    }

    #[test]
    fn finds_a_date_below_the_heading_and_an_author_link_beside_it() {
        let m = extract_html(
            r#"<body><h1>Headline</h1>
               <div class="byline"><a href="/people/x">Kim Lee</a>
                 <time>26 February 2025</time></div>
               </body>"#,
        );
        // `getTimeElement` wins the date race and returns the element's raw text -- the ISO
        // normalization in `parseDateText` only applies to the h1 scan further down the ladder.
        assert_eq!(m.published, "26 February 2025");
        assert_eq!(m.author, "Kim Lee");
    }

    #[test]
    fn falls_back_to_date_text_beside_the_heading() {
        // No <time> element, so `getPublished` reaches the sibling scan and normalizes.
        let m = extract_html("<body><h1>Headline</h1><div><p>26 February 2025</p></div></body>");
        assert_eq!(m.published, "2025-02-26T00:00:00+00:00");
    }

    #[test]
    fn parses_both_date_shapes_and_nothing_else() {
        assert_eq!(
            parse_date_text("Wednesday, 26 February 2025"),
            "2025-02-26T00:00:00+00:00"
        );
        assert_eq!(
            parse_date_text("Published June 5, 2023 by us"),
            "2023-06-05T00:00:00+00:00"
        );
        assert_eq!(parse_date_text("2025-02-26"), "");
        assert_eq!(parse_date_text("26 Febuary 2025"), "");
    }

    #[test]
    fn a_date_touching_a_cjk_character_still_parses() {
        // The naive-port trap: Rust's `\b` is Unicode-aware and finds no boundary between "2025"
        // and a Han character, so `\b...\b` would fail here. JavaScript's `\w` is ASCII, so
        // upstream matches -- hence `(?-u:\b)`.
        assert_eq!(
            parse_date_text("公開日: 26 February 2025年"),
            "2025-02-26T00:00:00+00:00"
        );
    }

    #[test]
    fn time_elements_inside_links_to_other_pages_are_skipped() {
        let doc = Document::from(
            r#"<body>
                 <a href="/blog/other-post"><time datetime="2020-01-01">old</time></a>
                 <a href="/blog/this-post"><time datetime="2026-03-01">self</time></a>
               </body>"#,
        );
        let m = extract(&doc, "https://example.com/blog/this-post/");
        // The related-post card's date is skipped; the self-permalink's is kept, trailing slash
        // and all.
        assert_eq!(m.published, "2026-03-01");
        assert_eq!(m.domain, "example.com");
    }

    #[test]
    fn an_external_link_around_a_time_element_does_not_disqualify_it() {
        let doc = Document::from(
            r#"<body><a href="https://social.example.net/status/1">
                 <time datetime="2026-03-01">x</time></a></body>"#,
        );
        assert_eq!(
            extract(&doc, "https://example.com/post").published,
            "2026-03-01"
        );
    }

    #[test]
    fn a_cjk_byline_is_measured_in_utf16_code_units() {
        // 40 Han characters: 40 UTF-16 units (upstream's `< 100`, accepted) but 120 bytes, which
        // a `str::len()` port would reject. The naive port silently loses every long CJK byline.
        let name = "山".repeat(40);
        let doc = Document::from(
            format!(r#"<body><a rel="author" href="/u/1">{name}</a></body>"#).as_str(),
        );
        assert_eq!(extract(&doc, "").author, name);
    }

    #[test]
    fn trailing_nel_survives_trimming_as_it_does_in_javascript() {
        // U+0085 is whitespace to Rust's `str::trim` and *not* to JavaScript's `String.trim`,
        // so a naive port would silently return "hello" here.
        let doc = Document::from("<head><meta name=\"description\" content=\" hello\u{85}\t\">");
        assert_eq!(extract(&doc, "").description, "hello\u{85}");
    }

    #[test]
    fn author_selectors_with_too_many_matches_are_skipped() {
        let doc = Document::from(
            r#"<body>
                 <span class="author">A One</span><span class="author">B Two</span>
                 <span class="author">C Three</span><span class="author">D Four</span>
               </body>"#,
        );
        // maxMatches is 3 for `.author`, and four testimonials are not a byline.
        assert_eq!(extract(&doc, "").author, "");
    }

    #[test]
    fn superstring_author_entries_are_dropped() {
        let doc = Document::from(
            r#"<body><div itemprop="author"><span>Jane Doe</span></div>
               <div itemprop="author">Jane Doe, Senior Reporter</div></body>"#,
        );
        // "Jane Doe, Senior Reporter" splits on the comma, and "Senior Reporter" survives as its
        // own entry -- upstream only drops entries that *contain* a shorter one.
        assert_eq!(extract(&doc, "").author, "Jane Doe, Senior Reporter");
    }

    #[test]
    fn author_names_ignore_script_and_noscript_text() {
        let doc = Document::from(
            r#"<body><address rel="author">Ada<script>var x="Bob";</script></address></body>"#,
        );
        assert_eq!(extract(&doc, "").author, "Ada");
    }

    #[test]
    fn favicon_falls_back_to_the_site_root() {
        let doc = Document::from("<head><title>t</title></head>");
        assert_eq!(
            extract(&doc, "https://www.example.com:8443/a/b?q=1").favicon,
            "https://www.example.com:8443/favicon.ico"
        );
        // The default port is dropped from the origin, as WHATWG serializes it.
        assert_eq!(
            extract(&doc, "https://example.com:443/a").favicon,
            "https://example.com/favicon.ico"
        );
    }

    #[test]
    fn the_url_comes_from_the_canonical_link_when_none_was_passed() {
        let m =
            extract_html(r#"<head><link rel="canonical" href="https://www.ex.co.uk/p"></head>"#);
        assert_eq!(m.domain, "ex.co.uk");
        assert_eq!(m.favicon, "https://www.ex.co.uk/favicon.ico");
    }

    #[test]
    fn a_title_that_is_only_the_brand_name_loses_to_the_next_candidate() {
        let m = extract_html(
            r#"<head><meta property="og:site_name" content="Example">
               <meta property="og:title" content="Example">
               <meta name="twitter:title" content="The Actual Story"></head>"#,
        );
        assert_eq!(m.title, "The Actual Story");
    }

    #[test]
    fn research_paper_authors_are_reordered_to_given_name_first() {
        let m = extract_html(
            r#"<head><meta name="citation_author" content="Lovelace, Ada">
               <meta name="citation_author" content="Turing, Alan Mathison">
               <meta name="citation_author" content="Hopper"></head>"#,
        );
        assert_eq!(m.author, "Ada Lovelace, Alan Mathison Turing, Hopper");
    }

    #[test]
    fn schema_authors_are_capped_at_ten() {
        let names: Vec<String> = (0..15).map(|i| format!(r#"{{"name":"P{i}"}}"#)).collect();
        let m = extract_html(&format!(
            r#"<head><script type="application/ld+json">
               {{"@type":"Article","author":[{}]}}</script></head>"#,
            names.join(",")
        ));
        assert_eq!(m.author.split(", ").count(), 10);
        assert!(m.author.starts_with("P0, P1"));
    }

    #[test]
    fn an_empty_document_yields_empty_strings_not_panics() {
        let m = extract_html("<html><body></body></html>");
        assert_eq!(
            m,
            Metadata {
                schema_org_data: Value::Array(vec![]),
                ..Metadata::default()
            }
        );
    }
}
