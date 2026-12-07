//! Port of `src/elements/images.ts`, plus `_resolveNoscriptImages` from `defuddle.ts`.
//!
//! Lazy-loading sites ship a placeholder in the `<img>` the browser sees and park the real one
//! inside `<noscript>`, where it is only used when script is off. Two things have to happen for
//! the real URL to survive to the output: the noscript image has to be reconciled with its
//! placeholder sibling *before* anything prunes the tree, and the surviving `<img>` has to be
//! folded into a `<figure>`/`<figcaption>` pair so the caption reaches markdown.
//!
//! **The `<noscript>` parsing question, settled.** This is not a repeat of the `<template>`
//! divergence that [`crate::dom::remove_templates`] deals with. html5ever parses noscript
//! content as raw text only when `scripting_enabled` is set, and `dom_query` builds its parser
//! with `scripting_enabled: false` -- so noscript children arrive as ordinary elements here,
//! exactly as they do in linkedom, which is what upstream runs on. Nothing needs hoisting. What
//! was missing was the function itself, never ported.
//!
//! Upstream's `_normalizeAttributes` is deliberately absent for the same kind of reason: it
//! renames `srcSet` to `srcset` because linkedom preserves the camelCase React SSR emits, while
//! html5ever lowercases every attribute name during tokenisation per the HTML spec. Porting it
//! would be a pass that can never match anything.

use dom_query::{Document, Matcher, NodeRef, Selection};
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

use crate::constants::BLOCK_LEVEL_ELEMENTS;
use crate::dom::{class_name, closest, compile, tag_name};

/// Compile a selector literal from this file. A failure is a bug here, not bad input.
fn matcher(selector: &str) -> Matcher {
    compile(selector).expect("selector literal in images.rs must compile")
}

static NOSCRIPT: LazyLock<Matcher> = LazyLock::new(|| matcher("noscript"));
static IMG: LazyLock<Matcher> = LazyLock::new(|| matcher("img"));
static SOURCE: LazyLock<Matcher> = LazyLock::new(|| matcher("source"));
static PICTURE: LazyLock<Matcher> = LazyLock::new(|| matcher("picture"));
static VIDEO: LazyLock<Matcher> = LazyLock::new(|| matcher("video"));
static FIGCAPTION: LazyLock<Matcher> = LazyLock::new(|| matcher("figcaption"));
static IMAGEY: LazyLock<Matcher> = LazyLock::new(|| matcher("img, video, picture, source"));
static TEXTISH: LazyLock<Matcher> =
    LazyLock::new(|| matcher("em, strong, span, i, b, small, cite"));
static IMG_DATA_SRC: LazyLock<Matcher> = LazyLock::new(|| matcher("img[data-src]"));

/// `captionSelectors`, joined as upstream joins them (`images.ts` lines 536-548).
static CAPTION_SELECTORS: LazyLock<Matcher> = LazyLock::new(|| {
    matcher(concat!(
        r#"[class*="caption"], [class*="description"], [class*="alt"], [class*="title"], "#,
        r#"[class*="credit"], [class*="text"], [class*="post-thumbnail-text"], "#,
        r#"[class*="image-caption"], [class*="photo-caption"], [aria-label], [title]"#
    ))
});

static B64_DATA_URL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^data:image/([^;]+);base64,").unwrap());
static SRCSET_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\.(jpg|jpeg|png|webp)\s+\d").unwrap());
static SRC_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*\S+\.(jpg|jpeg|png|webp)\S*\s*$").unwrap());
static IMAGE_URL_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\.(jpg|jpeg|png|webp|gif|avif)(\?.*)?$").unwrap());
static WIDTH_PATTERN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s(\d+)w").unwrap());
static DPR_PATTERN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"dpr=(\d+(?:\.\d+)?)").unwrap());
static ABSOLUTE_URL_PATTERN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^https?://").unwrap());
static FILENAME_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^[\w\-./\\]+\.(jpg|jpeg|png|gif|webp|svg)$").unwrap());
static DATE_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\d{4}-\d{2}-\d{2}$").unwrap());
static DIGITS_ONLY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d+$").unwrap());
/// `(.+?)\s+(\d+(?:\.\d+)?[wx])` -- one srcset entry, URL then descriptor.
static SRCSET_ENTRY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)(.+?)\s+(\d+(?:\.\d+)?[wx])").unwrap());
/// `\.(jpg|jpeg|png|webp|gif)(\?.*)?$` -- an image extension anywhere an attribute might hide one.
static IMAGE_EXT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\.(jpg|jpeg|png|webp|gif)(\?.*)?$").unwrap());

/// Every descendant of `element` matching `m`, snapshotted before any mutation.
fn select<'a>(element: &NodeRef<'a>, m: &Matcher) -> Vec<NodeRef<'a>> {
    Selection::from(*element).select_matcher(m).nodes().to_vec()
}

/// `querySelector`: the first descendant in document order, or `None`.
fn query_first<'a>(element: &NodeRef<'a>, m: &Matcher) -> Option<NodeRef<'a>> {
    Selection::from(*element)
        .select_single_matcher(m)
        .nodes()
        .first()
        .copied()
}

/// An attribute's value, or `""` -- upstream's ubiquitous `getAttribute(x) || ''`.
fn attr(node: &NodeRef<'_>, name: &str) -> String {
    node.attr(name).map(|v| v.to_string()).unwrap_or_default()
}

/// JS `String.prototype.trim`, which leaves U+0085 alone where Rust's `trim` strips it.
fn js_trim(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() && c != '\u{85}')
}

/// Minimal escaping for a text value being written back into markup.
fn escape_text(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Minimal escaping for an attribute value being written back into markup.
fn escape_attr(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
}

// ---------------------------------------------------------------------------------------------
// _resolveNoscriptImages (defuddle.ts lines 494-558)
// ---------------------------------------------------------------------------------------------

/// The `<img>` found inside a `<noscript>`, read out as owned data.
///
/// Owned rather than a `NodeRef` because the entity-encoded fallback parses a throwaway
/// `Document` whose nodes cannot share a lifetime with the page being edited.
struct NoscriptImage {
    src: String,
    srcset: String,
    /// `getAttribute('alt')`: `None` for absent, which upstream distinguishes from `""`.
    alt: Option<String>,
    /// Serialised form, for the promotion path's `cloneNode(true)`.
    html: String,
}

fn read_noscript_image(img: &NodeRef<'_>) -> NoscriptImage {
    NoscriptImage {
        src: attr(img, "src"),
        srcset: attr(img, "srcset"),
        alt: img.attr("alt").map(|a| a.to_string()),
        html: img.html().to_string(),
    }
}

/// Move the real image out of every `<noscript>` and onto the placeholder the page shows.
///
/// A faithful port of `Defuddle._resolveNoscriptImages`. Two outcomes per noscript: either a
/// sibling `<img>` carrying a `data:` placeholder and the same `alt` text is repointed at the
/// real URL, or -- when the surrounding markup looks like a lazy-loading image wrapper and no
/// real image is there already -- the noscript's image is promoted into the tree beside it.
///
/// Runs before any pruning: the placeholder `<img>`s it repairs are exactly the ones
/// `removeSmallImages` deletes as unresolvable base64 stubs a moment later.
///
/// Args:
///     body: the document body, as upstream passes `this.doc.body`.
pub fn resolve_noscript_images(body: &NodeRef<'_>) {
    for noscript in select(body, &NOSCRIPT) {
        let Some(found) = find_noscript_image(&noscript) else {
            continue;
        };

        // A `data:` URL is the placeholder, not the real image -- nothing to resolve from.
        if found.src.is_empty() || found.src.starts_with("data:") {
            continue;
        }
        let Some(parent) = noscript.parent() else {
            continue;
        };

        let mut matched = false;
        for img in parent.children() {
            if tag_name(&img) != "img" {
                continue;
            }
            if !attr(&img, "src").starts_with("data:") {
                continue;
            }
            // Alt text is the only reliable pairing between placeholder and real image, so a
            // missing or empty alt on either side is not enough to match on.
            match (&found.alt, img.attr("alt")) {
                (Some(alt), Some(sibling)) if !alt.is_empty() && sibling.as_ref() == alt => {}
                _ => continue,
            }

            img.set_attr("src", &found.src);
            if !found.srcset.is_empty() {
                img.set_attr("srcset", &found.srcset);
            }
            matched = true;
            break;
        }

        if matched || !is_lazy_image_context(&noscript) {
            continue;
        }

        // No placeholder to repair: promote the image itself, but only where the page is
        // clearly lazy-loading one and has not already got a usable image in the same figure.
        // A bare tracking-pixel `<noscript>` must not turn into content.
        let container = closest(&noscript, "figure").unwrap_or(parent);
        let has_real_image = select(&container, &IMG).into_iter().any(|img| {
            // noscript children are real elements here, so they would otherwise count
            // themselves as the "existing" image and block every promotion.
            if closest(&img, "noscript").is_some() {
                return false;
            }
            let src = attr(&img, "src");
            !src.is_empty() && !src.starts_with("data:")
        });
        if !has_real_image {
            noscript.before_html(found.html);
        }
    }
}

/// `querySelector('img')` on the noscript, falling back to parsing its text as markup.
///
/// The fallback is not dead code even though `dom_query` parses noscript children as elements:
/// a page that entity-encodes its noscript payload (`&lt;img ...&gt;`) yields a text node in
/// every parser, and upstream recovers the image from `textContent` in exactly that case.
fn find_noscript_image(noscript: &NodeRef<'_>) -> Option<NoscriptImage> {
    if let Some(img) = query_first(noscript, &IMG) {
        return Some(read_noscript_image(&img));
    }

    let mut html = noscript.inner_html().to_string();
    if !html.contains("<img") {
        html = noscript.text().to_string();
    }
    if !html.contains("<img") {
        return None;
    }

    let fragment = Document::fragment(html);
    let img = fragment
        .select_single_matcher(&IMG)
        .nodes()
        .first()
        .copied()?;
    Some(read_noscript_image(&img))
}

/// True when the `<noscript>` sits in a lazy-loading image wrapper rather than on its own.
///
/// Mirrors `Defuddle._isLazyImageContext`. The point is to tell a deferred article image from a
/// standalone tracking pixel, which is the other thing `<noscript>` is routinely used for.
fn is_lazy_image_context(noscript: &NodeRef<'_>) -> bool {
    if closest(noscript, "figure").is_some() {
        return true;
    }

    let Some(parent) = noscript.parent() else {
        return false;
    };
    for sibling in parent.element_children() {
        if sibling.id == noscript.id {
            continue;
        }
        if class_name(&sibling).to_lowercase().contains("lazy") {
            return true;
        }
    }

    let parent_class = class_name(&parent).to_lowercase();
    ["image", "img", "picture", "photo", "media"]
        .iter()
        .any(|needle| parent_class.contains(needle))
}

// ---------------------------------------------------------------------------------------------
// imageRules (images.ts lines 22-305)
// ---------------------------------------------------------------------------------------------

/// Run `imageRules` over `element`, returning upstream's `processedCount`.
///
/// The rules run in upstream's table order and each is snapshotted before it mutates, matching
/// the `querySelectorAll` semantics `standardize.ts`'s sweep relies on. A rule whose transform
/// returns the element unchanged is `el.replaceWith(el)` upstream -- a no-op that still counts,
/// so the count is kept even where no markup is written.
///
/// Args:
///     element: the content root being standardized.
pub fn apply_image_rules(element: &NodeRef<'_>) -> usize {
    apply_image_rules_with(element, false)
}

/// [`apply_image_rules`], leaving under `formula_images` (`Divergences::formula_images`) a `span:has(img)` that also
/// holds a formula -- a `<math>` or a MathJax script -- where upstream replaces the span with its one image, the
/// formula beside it gone: a MathJax 2 script whose preview, drawn by WordPress's LaTeX plugin, sits with it in a
/// styling `<span>` (infoescola.com).
pub fn apply_image_rules_with(element: &NodeRef<'_>, formula_images: bool) -> usize {
    let mut processed = 0usize;

    for el in select(element, &PICTURE) {
        transform_picture(&el);
        processed += 1;
    }

    for el in select(element, &UNI_IMAGE) {
        replace(&el, Some(transform_uni_image(&el)));
        processed += 1;
    }

    for el in select(element, &LAZY_IMAGE) {
        transform_lazy_image(&el);
        processed += 1;
    }

    for el in select(element, &SPAN_WITH_IMAGE) {
        if !(formula_images && query_first(&el, &FORMULA).is_some()) {
            replace(&el, transform_span_with_image(&el));
        }
        processed += 1;
    }

    for el in select(element, &FIGURE_OR_CAPTIONED_P) {
        replace(&el, transform_figure(&el));
        processed += 1;
    }

    processed
}

/// `el.replaceWith(transformed)`, with `None` for the transforms that returned `el` itself.
///
/// The parent check is `replaceWith`'s own: the snapshot a rule iterates can contain a node an
/// earlier replacement in that same rule has already detached (a `<figure>` inside a `<span>`
/// wrapper, say), and replacing a detached node is defined as doing nothing.
fn replace(el: &NodeRef<'_>, replacement: Option<String>) {
    if let Some(html) = replacement {
        if el.parent().is_some() {
            el.replace_with_html(html);
        }
    }
}

static UNI_IMAGE: LazyLock<Matcher> = LazyLock::new(|| matcher("uni-image-full-width"));
static LAZY_IMAGE: LazyLock<Matcher> = LazyLock::new(|| {
    matcher(concat!(
        r#"img[data-src], img[data-srcset], img[loading="lazy"], img.lazy, img.lazyload, "#,
        r#"img[src^="data:image/svg+xml"]"#
    ))
});
static SPAN_WITH_IMAGE: LazyLock<Matcher> = LazyLock::new(|| matcher("span:has(img)"));
/// What a span the image wrapper rule leaves under `formula_images` holds beside its image.
static FORMULA: LazyLock<Matcher> = LazyLock::new(|| matcher(r#"math, script[type^="math/"]"#));
static FIGURE_OR_CAPTIONED_P: LazyLock<Matcher> =
    LazyLock::new(|| matcher(r#"figure, p:has([class*="caption"])"#));

/// The `picture` rule (lines 23-70): hoist the best `<source>` onto the `<img>`, drop the sources.
///
/// Mutates in place and returns the element upstream, so there is nothing to write back.
fn transform_picture(el: &NodeRef<'_>) {
    let sources = select(el, &SOURCE);
    let Some(img) = query_first(el, &IMG) else {
        // No img at all: build one from the best source's srcset, if there is one.
        if let Some(best) = select_best_source(&sources) {
            let srcset = attr(&best, "srcset");
            if !srcset.is_empty() {
                el.remove_children();
                el.append_html(img_html_from_srcset(&srcset));
            }
        }
        return;
    };

    let mut best_srcset: Option<String> = None;
    let mut best_src: Option<String> = None;
    if !sources.is_empty() {
        if let Some(best) = select_best_source(&sources) {
            let srcset = attr(&best, "srcset");
            if !srcset.is_empty() {
                best_src = extract_first_url_from_srcset(&srcset);
                best_srcset = Some(srcset);
            }
        }
    }

    if let Some(srcset) = best_srcset.as_deref() {
        img.set_attr("srcset", srcset);
    }
    match best_src.as_deref() {
        Some(src) if is_valid_image_url(src) => img.set_attr("src", src),
        _ => {
            let current = attr(&img, "src");
            if !img.has_attr("src") || !is_valid_image_url(&current) {
                let own = attr(&img, "srcset");
                // JS `a || b` on strings: an empty own srcset falls through to the source's.
                let pool = if own.is_empty() {
                    best_srcset.unwrap_or_default()
                } else {
                    own
                };
                if let Some(first) = extract_first_url_from_srcset(&pool) {
                    if is_valid_image_url(&first) {
                        img.set_attr("src", &first);
                    }
                }
            }
        }
    }

    for source in sources {
        source.remove_from_parent();
    }
}

/// `<img>` markup with `srcset`, and `src` taken from its first URL (`applySrcsetToImage`).
fn img_html_from_srcset(srcset: &str) -> String {
    let mut html = format!(r#"<img srcset="{}""#, escape_attr(srcset));
    if let Some(first) = extract_first_url_from_srcset(srcset) {
        if is_valid_image_url(&first) {
            html.push_str(&format!(r#" src="{}""#, escape_attr(&first)));
        }
    }
    html.push('>');
    html
}

/// The `uni-image-full-width` rule (lines 74-143): a custom element flattened to a `<figure>`.
fn transform_uni_image(el: &NodeRef<'_>) -> String {
    let Some(original) = query_first(el, &IMG) else {
        return "<figure></figure>".to_string();
    };

    let mut best_src = attr(&original, "src");
    let data_loading = attr(&original, "data-loading");
    if !data_loading.is_empty() {
        // Upstream's JSON.parse in a try/catch; only `.desktop` is read, so a targeted lookup
        // is equivalent and avoids pulling a JSON parser in for one attribute.
        if let Some(desktop) = json_string_field(&data_loading, "desktop") {
            if is_valid_image_url(&desktop) {
                best_src = desktop;
            }
        }
    }
    if best_src.is_empty() || !is_valid_image_url(&best_src) {
        return "<figure></figure>".to_string();
    }

    let mut img = format!(r#"<img src="{}""#, escape_attr(&best_src));
    let mut alt = attr(&original, "alt");
    if alt.is_empty() {
        alt = attr(el, "alt-text");
    }
    if !alt.is_empty() {
        img.push_str(&format!(r#" alt="{}""#, escape_attr(&alt)));
    }
    img.push('>');

    let mut caption = String::new();
    if let Some(figcaption) = query_first(el, &FIGCAPTION) {
        let text = js_trim(&figcaption.text()).to_string();
        if text.chars().count() > 5 {
            // A `.rich-text p` inside keeps its markup; anything else is flattened to text.
            caption = match query_first(&figcaption, &RICH_TEXT_P) {
                Some(p) => format!("<figcaption>{}</figcaption>", p.inner_html()),
                None => format!("<figcaption>{}</figcaption>", escape_text(&text)),
            };
        }
    }

    format!("<figure>{img}{caption}</figure>")
}

static RICH_TEXT_P: LazyLock<Matcher> = LazyLock::new(|| matcher(".rich-text p"));

/// The value of a top-level string field in a flat JSON object, without a JSON dependency.
fn json_string_field(json: &str, field: &str) -> Option<String> {
    let key = format!("\"{field}\"");
    let rest = json.get(json.find(&key)? + key.len()..)?;
    let rest = rest.trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

/// The lazy-image rule (lines 145-205): recover the real URL from wherever the page hid it.
fn transform_lazy_image(el: &NodeRef<'_>) {
    let src = attr(el, "src");
    if (is_base64_placeholder(&src) || is_svg_data_url(&src)) && has_better_image_source(el) {
        el.remove_attr("src");
    }

    let data_src = attr(el, "data-src");
    if !data_src.is_empty() && attr(el, "src").is_empty() {
        el.set_attr("src", &data_src);
    }
    let data_srcset = attr(el, "data-srcset");
    if !data_srcset.is_empty() && attr(el, "srcset").is_empty() {
        el.set_attr("srcset", &data_srcset);
    }

    for attribute in el.attrs() {
        let name = attribute.name.local.to_string();
        if name == "src" || name == "srcset" || name == "alt" {
            continue;
        }
        let value = attribute.value.to_string();
        // Substack and friends stash JSON image metadata in data-attributes; a JSON blob that
        // happens to mention a .jpg is not a srcset.
        if value.starts_with('{') || value.starts_with('[') {
            continue;
        }

        if SRCSET_PATTERN.is_match(&value) {
            el.set_attr("srcset", &value);
        } else if SRC_PATTERN.is_match(&value) {
            let current = attr(el, "src");
            let has_absolute_src = ABSOLUTE_URL_PATTERN.is_match(&current);
            let is_absolute_new = ABSOLUTE_URL_PATTERN.is_match(&value);
            if !has_absolute_src || is_absolute_new {
                el.set_attr("src", &value);
            }
        }
    }

    el.remove_class("lazy");
    el.remove_class("lazyload");
    el.remove_attrs(&["data-ll-status", "data-src", "data-srcset", "loading"]);
}

/// The `span:has(img)` rule (lines 207-258): an image wrapper span becomes a figure or an img.
///
/// `None` means upstream returned the element itself -- a no-op replacement.
fn transform_span_with_image(el: &NodeRef<'_>) -> Option<String> {
    if !contains_image(el) {
        return None;
    }

    // A span holding block-level children is a content container that happens to have images
    // in it, not an image wrapper; replacing it with one image would delete the rest.
    for child in el.element_children() {
        if BLOCK_LEVEL_ELEMENTS.contains(&tag_name(&child).as_str()) {
            return None;
        }
    }

    let img = find_main_image(el)?;
    let caption = find_caption(el);
    let processed = process_image_element(&img);

    match caption {
        Some(caption) if has_meaningful_caption(&caption) => {
            let figure = figure_with_caption(&processed, &caption);
            // The span itself may survive the replacement, so the caption is removed from the
            // live tree to stop it being emitted twice. A synthesised alt-text caption was
            // never in the tree -- upstream's `if (caption.parentNode)` guard skips it too.
            if let Caption::Element(el) = caption {
                el.remove_from_parent();
            }
            Some(figure)
        }
        _ => Some(processed),
    }
}

/// The `figure, p:has([class*="caption"])` rule (lines 260-304).
fn transform_figure(el: &NodeRef<'_>) -> Option<String> {
    if !contains_image(el) {
        return None;
    }
    let img = find_main_image(el)?;

    let caption = find_caption(el)?;
    if !has_meaningful_caption(&caption) {
        return None;
    }

    // Re-find: an earlier rule may have rewritten the picture this started from into an img.
    let to_add = match find_main_image(el) {
        Some(current) => current.html().to_string(),
        None => process_image_element(&img),
    };
    Some(figure_with_caption(&to_add, &caption))
}

/// `createFigureWithCaption` (lines 309-321).
fn figure_with_caption(image_html: &str, caption: &Caption<'_>) -> String {
    format!(
        "<figure>{image_html}<figcaption>{}</figcaption></figure>",
        extract_unique_caption_content(caption)
    )
}

// ---------------------------------------------------------------------------------------------
// helpers (images.ts lines 307-1004)
// ---------------------------------------------------------------------------------------------

/// True when `src` is a base64 data URL too short to be anything but a placeholder.
///
/// Exported because upstream's `removals/small-images.ts` imports it from here.
pub fn is_base64_placeholder(src: &str) -> bool {
    let Some(m) = B64_DATA_URL.captures(src) else {
        return false;
    };
    // An SVG data URL can be a real picture at any size, so length says nothing about it.
    if &m[1] == "svg+xml" {
        return false;
    }
    // The threshold is on the encoded length: 133 base64 characters is about 100 bytes.
    src.len() - m[0].len() < 133
}

fn is_svg_data_url(src: &str) -> bool {
    src.starts_with("data:image/svg+xml")
}

fn is_valid_image_url(src: &str) -> bool {
    if src.starts_with("data:") {
        return false;
    }
    if src.is_empty() || js_trim(src).is_empty() {
        return false;
    }
    IMAGE_URL_PATTERN.is_match(src)
        || src.contains("image")
        || src.contains("img")
        || src.contains("photo")
}

/// `hasBetterImageSource` (lines 410-433): is there a real URL hiding in another attribute?
fn has_better_image_source(element: &NodeRef<'_>) -> bool {
    if element.has_attr("data-src") || element.has_attr("data-srcset") {
        return true;
    }
    element
        .attrs()
        .iter()
        .any(|a| a.name.local.as_str() != "src" && IMAGE_EXT.is_match(a.value.as_ref()))
}

fn is_image_element(element: &NodeRef<'_>) -> bool {
    matches!(
        tag_name(element).as_str(),
        "img" | "video" | "picture" | "source"
    )
}

fn contains_image(element: &NodeRef<'_>) -> bool {
    is_image_element(element) || !select(element, &IMAGEY).is_empty()
}

/// `findMainImage` (lines 458-524): the image a container is really about.
fn find_main_image<'a>(element: &NodeRef<'a>) -> Option<NodeRef<'a>> {
    if is_image_element(element) {
        return Some(*element);
    }
    // A <picture> is returned whole so the picture rule's source handling still applies.
    if let Some(picture) = query_first(element, &PICTURE) {
        return Some(picture);
    }

    let imgs = select(element, &IMG);
    let candidate = imgs.iter().find(|img| {
        let src = attr(img, "src");
        if is_svg_data_url(&src) || is_base64_placeholder(&src) {
            return false;
        }
        // An empty alt marks a decorative image -- but only worth skipping when there is
        // another image that might not be.
        !(js_trim(&attr(img, "alt")).is_empty() && imgs.len() > 1)
    });
    if let Some(img) = candidate {
        return Some(*img);
    }

    if let Some(video) = query_first(element, &VIDEO) {
        return Some(video);
    }
    if let Some(source) = query_first(element, &SOURCE) {
        return Some(source);
    }
    // Deeply nested wrappers (Medium) defeat every filter above; take anything image-shaped.
    query_first(element, &IMAGEY)
}

/// A caption, which upstream models as an `Element` even when it had to invent one.
///
/// The invented case is alt text: upstream materialises a detached `<div>` whose `textContent`
/// is the alt string, purely so the three call sites can keep treating captions as elements.
/// A detached node cannot borrow the page's arena here, and it is never re-attached, so the
/// string itself is carried instead.
enum Caption<'a> {
    Element(NodeRef<'a>),
    AltText(String),
}

impl Caption<'_> {
    /// `caption.textContent`.
    fn text(&self) -> String {
        match self {
            Caption::Element(el) => el.text().to_string(),
            Caption::AltText(text) => text.clone(),
        }
    }
}

/// `findCaption` (lines 529-641): the text belonging to an image, from wherever it is kept.
fn find_caption<'a>(element: &NodeRef<'a>) -> Option<Caption<'a>> {
    if let Some(figcaption) = query_first(element, &FIGCAPTION) {
        return Some(Caption::Element(figcaption));
    }

    // `foundCaptions` is upstream's; with an unconditional return on the first hit it can only
    // ever hold one entry, so it changes nothing -- left out rather than transcribed as dead.
    for caption_el in select(element, &CAPTION_SELECTORS) {
        if is_image_element(&caption_el) {
            continue;
        }
        if !js_trim(&caption_el.text()).is_empty() {
            return Some(Caption::Element(caption_el));
        }
    }

    if let Some(img) = query_first(element, &IMG) {
        if img.has_attr("alt") {
            let alt = attr(&img, "alt");
            if !js_trim(&alt).is_empty() {
                return Some(Caption::AltText(alt));
            }
        }
    }

    // A caption kept in a sibling of the wrapper rather than inside it.
    if let Some(parent) = element.parent() {
        for sibling in parent.element_children() {
            if sibling.id == element.id {
                continue;
            }
            // `classList` is per-class, so a class named `context` does not count as `text`.
            let captiony = class_name(&sibling).split_whitespace().any(|c| {
                c.contains("caption")
                    || c.contains("credit")
                    || c.contains("text")
                    || c.contains("description")
            });
            if captiony && !js_trim(&sibling.text()).is_empty() {
                return Some(Caption::Element(sibling));
            }
        }
    }

    // `<p><img><em>caption</em></p>`: a text element following the image.
    let imgs = select(element, &IMG);
    for img in &imgs {
        let mut next = img.next_element_sibling();
        while let Some(el) = next {
            if matches!(
                tag_name(&el).as_str(),
                "em" | "strong" | "span" | "i" | "b" | "small" | "cite"
            ) && !js_trim(&el.text()).is_empty()
            {
                return Some(Caption::Element(el));
            }
            next = el.next_element_sibling();
        }
    }

    // `<span><img><em>caption</em></span>`: a text element sharing the image's parent.
    for img in &imgs {
        let Some(parent) = img.parent() else { continue };
        for text_el in select(&parent, &TEXTISH) {
            if text_el.id == img.id {
                continue;
            }
            if !js_trim(&text_el.text()).is_empty() {
                return Some(Caption::Element(text_el));
            }
        }
    }

    None
}

/// `extractUniqueCaptionContent` (lines 646-706): the caption's text nodes, deduplicated.
///
/// Note this keeps *text* and drops markup -- a `<a href>` inside a caption becomes its label,
/// which is why upstream's captions carry no links.
fn extract_unique_caption_content(caption: &Caption<'_>) -> String {
    let mut texts: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    fn walk(node: &NodeRef<'_>, texts: &mut Vec<String>, seen: &mut HashSet<String>) {
        if node.is_text() {
            let text = js_trim(&node.text()).to_string();
            if !text.is_empty() && seen.insert(text.clone()) {
                texts.push(text);
            }
        } else if node.is_element() {
            for child in node.children() {
                walk(&child, texts, seen);
            }
        }
    }

    match caption {
        Caption::AltText(text) => {
            // One text node: `processNode` yields exactly the trimmed alt string.
            let trimmed = js_trim(text);
            if trimmed.is_empty() {
                return String::new();
            }
            return escape_text(trimmed);
        }
        Caption::Element(el) => {
            for child in el.children() {
                walk(&child, &mut texts, &mut seen);
            }
        }
    }

    if !texts.is_empty() {
        // Upstream re-parses the joined text as HTML (`parseHTML`); escaping instead differs
        // only for text that already looks like markup, and keeps the replacement well-formed.
        return escape_text(&texts.join(" "));
    }
    match caption {
        Caption::Element(el) => el.inner_html().to_string(),
        Caption::AltText(_) => String::new(),
    }
}

/// `hasMeaningfulCaption` (lines 711-732).
fn has_meaningful_caption(caption: &Caption<'_>) -> bool {
    let text = js_trim(&caption.text()).to_string();
    // `length` is UTF-16 code units in JS; `chars()` differs only above the BMP, where the
    // 10-character floor is not a distinction anyone relies on.
    if text.chars().count() < 10 || text.starts_with("http://") || text.starts_with("https://") {
        return false;
    }
    if FILENAME_PATTERN.is_match(&text) {
        return false;
    }
    !(DIGITS_ONLY.is_match(&text) || DATE_PATTERN.is_match(&text))
}

/// `processImageElement` (lines 736-754), returning markup rather than a detached element.
fn process_image_element(element: &NodeRef<'_>) -> String {
    match tag_name(element).as_str() {
        "img" => process_img_element(element),
        "picture" => match query_first(element, &IMG) {
            Some(inside) => process_img_element(&inside),
            None => element.html().to_string(),
        },
        "source" => process_source_element(element),
        _ => element.html().to_string(),
    }
}

/// `processImgElement` (lines 759-794).
fn process_img_element(element: &NodeRef<'_>) -> String {
    let src = attr(element, "src");
    if is_base64_placeholder(&src) || is_svg_data_url(&src) {
        if let Some(parent) = element.parent() {
            let has_data_srcset = select(&parent, &SOURCE)
                .iter()
                .any(|s| !attr(s, "data-srcset").is_empty());
            if has_data_srcset {
                let mut img = String::from("<img");
                let data_src = attr(element, "data-src");
                if !data_src.is_empty() && !is_svg_data_url(&data_src) {
                    img.push_str(&format!(r#" src="{}""#, escape_attr(&data_src)));
                }
                for a in element.attrs() {
                    if a.name.local.as_str() == "src" {
                        continue;
                    }
                    img.push_str(&format!(
                        r#" {}="{}""#,
                        a.name.local,
                        escape_attr(a.value.as_ref())
                    ));
                }
                img.push('>');
                return img;
            }
        }
    }
    element.html().to_string()
}

/// `processSourceElement` (lines 838-887).
fn process_source_element(element: &NodeRef<'_>) -> String {
    let mut src: Option<String> = None;
    let mut srcset: Option<String> = None;
    let mut extra: Vec<(String, String)> = Vec::new();

    let own_srcset = attr(element, "srcset");
    if !own_srcset.is_empty() {
        srcset = Some(own_srcset.clone());
        if let Some(first) = extract_first_url_from_srcset(&own_srcset) {
            if is_valid_image_url(&first) {
                src = Some(first);
            }
        }
    }

    if let Some(parent) = element.parent() {
        let imgs = select(&parent, &IMG);
        let usable = imgs.iter().find(|img| {
            let s = attr(img, "src");
            !s.is_empty() && !is_base64_placeholder(&s) && !is_svg_data_url(&s)
        });

        if let Some(img) = usable {
            for a in img.attrs() {
                let name = a.name.local.to_string();
                if name == "src" || name == "srcset" {
                    continue;
                }
                extra.push((name, a.value.to_string()));
            }
            if !src.as_deref().is_some_and(is_valid_image_url) {
                let img_src = attr(img, "src");
                if is_valid_image_url(&img_src) {
                    src = Some(img_src);
                }
            }
        } else if let Some(img) = query_first(&parent, &IMG_DATA_SRC) {
            for a in img.attrs() {
                let name = a.name.local.to_string();
                if name == "src" || name == "srcset" {
                    continue;
                }
                extra.push((name, a.value.to_string()));
            }
            if !src.as_deref().is_some_and(is_valid_image_url) {
                let data_src = attr(&img, "data-src");
                if is_valid_image_url(&data_src) {
                    src = Some(data_src);
                }
            }
        }
    }

    let mut html = String::from("<img");
    if let Some(srcset) = srcset {
        html.push_str(&format!(r#" srcset="{}""#, escape_attr(&srcset)));
    }
    if let Some(src) = src {
        html.push_str(&format!(r#" src="{}""#, escape_attr(&src)));
    }
    for (name, value) in extra {
        html.push_str(&format!(r#" {}="{}""#, name, escape_attr(&value)));
    }
    html.push('>');
    html
}

/// `extractFirstUrlFromSrcset` (lines 891-928).
///
/// Parses by descriptor rather than splitting on commas, because CDN URLs contain commas.
fn extract_first_url_from_srcset(srcset: &str) -> Option<String> {
    let trimmed = js_trim(srcset);
    if trimmed.is_empty() {
        return None;
    }

    let mut first_entry = true;
    for m in SRCSET_ENTRY.captures_iter(trimmed) {
        let mut url = js_trim(m.get(1).unwrap().as_str()).to_string();
        if !first_entry {
            url = url
                .strip_prefix(',')
                .map(|rest| js_trim(rest).to_string())
                .unwrap_or(url);
        }
        first_entry = false;

        if url.is_empty() || is_svg_data_url(&url) {
            continue;
        }
        return Some(url);
    }

    // A single entry with no descriptor at all: everything up to the first space.
    let first = trimmed.split_whitespace().next()?;
    (!is_svg_data_url(first)).then(|| first.to_string())
}

/// `selectBestSource` (lines 934-1003).
fn select_best_source<'a>(sources: &[NodeRef<'a>]) -> Option<NodeRef<'a>> {
    if sources.len() <= 1 {
        return sources.first().copied();
    }
    // A source with no media query is the default and beats any conditional one.
    if let Some(default) = sources.iter().find(|s| !s.has_attr("media")) {
        return Some(*default);
    }

    let mut best: Option<NodeRef<'a>> = None;
    let mut max_resolution = 0f64;
    for source in sources {
        let srcset = attr(source, "srcset");
        if srcset.is_empty() {
            continue;
        }
        let Some(width) = WIDTH_PATTERN
            .captures(&srcset)
            .and_then(|c| c[1].parse::<f64>().ok())
        else {
            continue;
        };
        let dpr = DPR_PATTERN
            .captures(&srcset)
            .and_then(|c| c[1].parse::<f64>().ok())
            .unwrap_or(1.0);
        if width * dpr > max_resolution {
            max_resolution = width * dpr;
            best = Some(*source);
        }
    }

    best.or_else(|| sources.first().copied())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(html: &str) -> Document {
        Document::from(html)
    }

    #[test]
    fn noscript_children_are_elements_not_text() {
        // The premise the whole module rests on: dom_query parses with scripting disabled, so
        // noscript children are ordinary elements, unlike a <template>'s.
        let doc = body(r#"<body><noscript><img src="/a.png"></noscript></body>"#);
        assert_eq!(doc.select("noscript img").length(), 1);
    }

    #[test]
    fn camelcase_srcset_is_lowercased_by_the_parser() {
        // Why `_normalizeAttributes` is not ported.
        let doc = body(r#"<body><img srcSet="/a.png 1x"></body>"#);
        assert_eq!(doc.select("img[srcset]").length(), 1);
    }

    #[test]
    fn a_placeholder_sibling_is_repointed_at_the_noscript_url() {
        let doc = body(
            r#"<body><span><img alt="A diagram." src="data:image/gif;base64,R0lGODlhAQ==">
               <noscript><img alt="A diagram." srcset="/a.png 1x" src="/a.png"></noscript>
               </span></body>"#,
        );
        let root = doc.select("body").nodes()[0];
        resolve_noscript_images(&root);
        let img = doc.select("span > img").nodes()[0];
        assert_eq!(attr(&img, "src"), "/a.png");
        assert_eq!(attr(&img, "srcset"), "/a.png 1x");
    }

    #[test]
    fn a_mismatched_alt_blocks_the_repoint() {
        let doc = body(
            r#"<body><span><img alt="Other." src="data:image/gif;base64,R0lGODlhAQ==">
               <noscript><img alt="A diagram." src="/a.png"></noscript></span></body>"#,
        );
        let root = doc.select("body").nodes()[0];
        resolve_noscript_images(&root);
        assert!(attr(&doc.select("span > img").nodes()[0], "src").starts_with("data:"));
    }

    #[test]
    fn a_lazy_wrapper_gets_the_noscript_image_promoted() {
        let doc = body(
            r#"<body><figure><div class="Image-wrapper"><div class="Lazy-root"></div>
               <noscript><img src="/g.jpg" alt="Gallery."></noscript></div></figure></body>"#,
        );
        let root = doc.select("body").nodes()[0];
        resolve_noscript_images(&root);
        let promoted = doc.select(".Image-wrapper > img").nodes().len();
        assert_eq!(promoted, 1, "{}", doc.html());
    }

    #[test]
    fn a_bare_tracking_pixel_is_left_alone() {
        let doc = body(r#"<body><div><noscript><img src="/px.gif"></noscript></div></body>"#);
        let root = doc.select("body").nodes()[0];
        resolve_noscript_images(&root);
        assert_eq!(doc.select("div > img").length(), 0);
    }

    #[test]
    fn an_existing_real_image_blocks_promotion() {
        let doc = body(
            r#"<body><figure><img src="/small.png"><noscript><img src="/big.png"></noscript>
               </figure></body>"#,
        );
        let root = doc.select("body").nodes()[0];
        resolve_noscript_images(&root);
        assert_eq!(doc.select("figure > img").length(), 1);
    }

    #[test]
    fn an_entity_encoded_noscript_payload_is_recovered_from_text() {
        let doc = body(
            r#"<body><figure><div class="Lazy-root"></div>
               <noscript>&lt;img src="/e.jpg" alt="Encoded."&gt;</noscript></figure></body>"#,
        );
        let root = doc.select("body").nodes()[0];
        resolve_noscript_images(&root);
        assert_eq!(doc.select("figure > img").length(), 1, "{}", doc.html());
    }

    #[test]
    fn resolving_twice_changes_nothing_the_second_time() {
        // parse_internal runs per pass over a freshly parsed tree, but the retry passes must
        // not compound if that ever changes.
        let html = r#"<body><figure><div class="Lazy-root"></div>
            <noscript><img src="/g.jpg" alt="G."></noscript></figure></body>"#;
        let doc = body(html);
        let root = doc.select("body").nodes()[0];
        resolve_noscript_images(&root);
        let once = doc.html().to_string();
        resolve_noscript_images(&root);
        assert_eq!(once, doc.html().to_string());
    }

    /// Under `formula_images` an image wrapper span that also holds a formula, a `<math>` or a math script, is left;
    /// upstream replaces it with its one image, the formula gone.
    #[test]
    fn a_span_holding_a_formula_beside_its_image_is_left_when_asked() {
        for formula in [
            r#"<math display="inline" data-latex="n=1">n=1</math>"#,
            r#"<script type="math/tex">n=1</script>"#,
        ] {
            let html = format!(
                r#"<body><p><span style="font-size: 18pt;"><span class="MathJax_Preview"><img src="/tex_1.gif"></span>{formula}</span></p></body>"#
            );
            let doc = body(&html);
            apply_image_rules(&doc.select("body").nodes()[0]);
            assert!(!doc.html().contains("n=1"), "the control: {}", doc.html());
            let doc = body(&html);
            apply_image_rules_with(&doc.select("body").nodes()[0], true);
            assert!(doc.html().contains("n=1"), "{}", doc.html());
        }
    }

    #[test]
    fn a_picture_hoists_its_best_source_onto_the_img() {
        let doc = body(
            r#"<div id="c"><picture>
               <source type="image/webp" media="(min-width: 1000px)"
                       srcset="/h.webp 2x, /s.webp 1x">
               <img src="data:image/gif;base64,R0lGODlhAQ==" alt="Hero."></picture></div>"#,
        );
        let root = doc.select("#c").nodes()[0];
        apply_image_rules(&root);
        let img = doc.select("img").nodes()[0];
        assert_eq!(attr(&img, "src"), "/h.webp");
        assert_eq!(doc.select("source").length(), 0);
    }

    #[test]
    fn a_figure_caption_keeps_text_and_drops_its_links() {
        let doc = body(
            r#"<div id="c"><figure><img src="/g.jpg" alt="Gallery image.">
               <figcaption>First gallery image. <a href="/s">Source One</a></figcaption>
               </figure></div>"#,
        );
        let root = doc.select("#c").nodes()[0];
        apply_image_rules(&root);
        let html = doc.html().to_string();
        assert!(html.contains("First gallery image. Source One"), "{html}");
        assert!(!html.contains("<a href"), "{html}");
    }

    #[test]
    fn a_span_wrapping_an_image_becomes_a_figure_captioned_by_its_alt() {
        let doc = body(
            r#"<div id="c"><span><img src="/a.png" alt="Architecture diagram."></span></div>"#,
        );
        let root = doc.select("#c").nodes()[0];
        apply_image_rules(&root);
        let html = doc.html().to_string();
        assert!(
            html.contains("<figcaption>Architecture diagram.</figcaption>"),
            "{html}"
        );
    }

    #[test]
    fn a_span_of_block_content_is_not_treated_as_an_image_wrapper() {
        let doc = body(
            r#"<div id="c"><span><p>Long body text here.</p>
               <img src="/a.png" alt="Alt text here."></span></div>"#,
        );
        let root = doc.select("#c").nodes()[0];
        apply_image_rules(&root);
        assert!(
            doc.html().contains("<p>Long body text here."),
            "{}",
            doc.html()
        );
    }

    #[test]
    fn a_short_caption_does_not_earn_a_figure() {
        let doc = body(r#"<div id="c"><span><img src="/a.png" alt="Logo"></span></div>"#);
        let root = doc.select("#c").nodes()[0];
        apply_image_rules(&root);
        assert!(!doc.html().contains("<figcaption>"), "{}", doc.html());
    }

    #[test]
    fn the_first_srcset_url_survives_commas_in_the_url() {
        let got = extract_first_url_from_srcset(
            "https://cdn/$s_!x!,w_424,c_limit/a.png 424w, /b.png 800w",
        );
        assert_eq!(
            got.as_deref(),
            Some("https://cdn/$s_!x!,w_424,c_limit/a.png")
        );
    }

    #[test]
    fn a_tiny_base64_gif_is_a_placeholder_and_an_svg_data_url_is_not() {
        assert!(is_base64_placeholder(
            "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
        ));
        assert!(!is_base64_placeholder(&format!(
            "data:image/png;base64,{}",
            "A".repeat(200)
        )));
        assert!(!is_base64_placeholder(&format!(
            "data:image/svg+xml;base64,{}",
            "A".repeat(20)
        )));
    }
}
