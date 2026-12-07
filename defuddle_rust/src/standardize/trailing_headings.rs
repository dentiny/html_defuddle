//! Port of `standardize.ts` -- removeTrailingHeadings (lines 309-360).
//!
//! Drops headings that end the article with nothing under them -- "Related articles", "Share
//! this", "Comments". Upstream runs this straight after `removeEmptyElements`, which is what
//! turns those sections into bare headings in the first place.

use dom_query::{Matcher, NodeRef, Selection};
use std::sync::LazyLock;

use crate::dom::compile;

static HEADINGS: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("h1, h2, h3, h4, h5, h6"));

/// True for the characters JavaScript's `String.prototype.trim` strips.
///
/// Fidelity rather than pedantry: upstream's whole test is `nextContent.trim()`, and JS's
/// whitespace set is not Rust's. JS trims U+FEFF -- a stray BOM mid-document is common in crawl
/// data -- and does *not* trim U+0085, which `char::is_whitespace` reports as whitespace.
fn is_js_whitespace(c: char) -> bool {
    (c.is_whitespace() && c != '\u{85}') || c == '\u{feff}'
}

/// True when any meaningful text follows `el`, searching outward as far as `root`.
///
/// Mirrors upstream's `hasContentAfter`: gather the text of every following sibling, and when
/// that is blank ask the same question of the parent -- so a heading at the end of a `<section>`
/// still counts as having content after it if something follows the `<section>`. The climb stops
/// at `root` (upstream's captured `element`), so text after the content root is ignored.
///
/// Two shape changes, both behaviour-preserving: upstream's tail recursion is a loop, and the
/// string concatenation is a short-circuit -- a concatenation is non-blank exactly when one of
/// its parts is, so accumulating the whole tail only to trim it is wasted allocation.
fn has_content_after(el: &NodeRef<'_>, root: &NodeRef<'_>) -> bool {
    let mut current = *el;
    loop {
        let mut sibling = current.next_sibling();
        while let Some(node) = sibling {
            // Upstream splits text nodes and elements into two branches that do the same thing
            // with `textContent`. Everything else -- comments, in practice -- contributes
            // nothing, which is why a trailing ad-slot comment does not save a heading.
            if node.is_text() || node.is_element() {
                let text = node.text();
                if text.chars().any(|c| !is_js_whitespace(c)) {
                    return true;
                }
            }
            sibling = node.next_sibling();
        }

        // `parentElement`, not `parentNode`: a non-element parent ends the climb, as does `root`.
        match current.parent() {
            Some(parent) if parent.is_element() && parent.id != root.id => current = parent,
            _ => return false,
        }
    }
}

/// Remove the headings at the end of `element` that have no content after them.
///
/// Walks the headings bottom-to-top and stops at the first one followed by text, so only a
/// trailing run is removed. Returns how many headings were removed; upstream keeps the same
/// count purely to log it, and the crate reports counts rather than logging.
pub fn remove_trailing_headings(element: &NodeRef<'_>) -> usize {
    let Some(matcher) = HEADINGS.as_ref() else {
        return 0;
    };

    let headings = Selection::from(*element).select_matcher(matcher);
    let mut removed = 0;

    // Removal interleaves with the checks, exactly as upstream: `.reverse()` over a static
    // NodeList means each heading is tested against a tree the previous removal has already
    // changed, which is what lets a stack of headings ("Related", then "Tags") cascade.
    // Collecting the doomed set first and deleting afterwards -- the usual shape in this crate --
    // would remove only the last one, so it is deliberately not used here.
    for heading in headings.nodes().iter().rev() {
        if has_content_after(heading, element) {
            // Upstream breaks rather than continues. The two coincide in practice (if a heading
            // has content after it, so does every heading before it), but the break is ported
            // as written.
            break;
        }
        heading.remove_from_parent();
        removed += 1;
    }

    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    fn root_of(doc: &Document) -> NodeRef<'_> {
        doc.select("#root").nodes()[0]
    }

    #[test]
    fn removes_a_run_of_headings_at_the_end() {
        let doc = Document::from(
            r#"<body><div id="root"><p>body</p><h2>Related</h2><h3>More</h3></div></body>"#,
        );
        assert_eq!(remove_trailing_headings(&root_of(&doc)), 2);
        let html = doc.html();
        assert!(
            html.contains("<p>body</p>"),
            "article text must survive: {html}"
        );
        assert!(!html.contains("Related") && !html.contains("More"));
    }

    #[test]
    fn stops_at_the_first_heading_with_content_after_it() {
        let doc = Document::from(
            r#"<body><div id="root"><h2>Intro</h2><p>text</p><h2>Related</h2></div></body>"#,
        );
        assert_eq!(remove_trailing_headings(&root_of(&doc)), 1);
        assert!(doc.html().contains("Intro"));
    }

    #[test]
    fn keeps_a_heading_whose_content_follows_its_parent() {
        // The parent climb is the point: a naive port that looked only at direct siblings would
        // see nothing after the heading and delete a live section title.
        let doc = Document::from(
            r#"<body><div id="root"><section><h2>Section title</h2></section><p>text</p>
               </div></body>"#,
        );
        assert_eq!(remove_trailing_headings(&root_of(&doc)), 0);
        assert!(doc.html().contains("Section title"));
    }

    #[test]
    fn cascades_because_each_check_sees_the_previous_removal() {
        // Evaluating every heading against the original tree and deleting in a second pass would
        // keep the <h2>: at that point <h3>Tags</h3> still follows its <section>. Upstream
        // removes both, because the <h3> is gone by the time the <h2> is tested.
        let doc = Document::from(
            r#"<body><div id="root"><p>text</p><section><h2>Related</h2></section>
               <h3>Tags</h3></div></body>"#,
        );
        assert_eq!(remove_trailing_headings(&root_of(&doc)), 2);
        let html = doc.html();
        assert!(!html.contains("Related") && !html.contains("Tags"));
    }

    #[test]
    fn whitespace_and_comments_do_not_count_as_content() {
        let doc = Document::from(
            r#"<body><div id="root"><p>text</p><h2>Related</h2>
               <!-- ad slot --></div></body>"#,
        );
        assert_eq!(remove_trailing_headings(&root_of(&doc)), 1);
    }

    #[test]
    fn a_trailing_image_does_not_save_the_heading() {
        // Surprising but upstream: the test is `textContent`, so a heading followed only by
        // media -- an <img>, an <hr>, an empty <figure> -- is treated as trailing and removed.
        let doc = Document::from(
            r#"<body><div id="root"><p>text</p><h2>Gallery</h2><img src="a.jpg"></div></body>"#,
        );
        assert_eq!(remove_trailing_headings(&root_of(&doc)), 1);
        assert!(doc.html().contains("a.jpg"), "only the heading is removed");
    }

    #[test]
    fn content_after_the_root_is_ignored() {
        // The climb stops at `element`, so the page's footer text outside the content root does
        // not protect the last heading inside it.
        let doc = Document::from(
            r#"<body><div id="root"><p>text</p><h2>Related</h2></div><p>footer</p></body>"#,
        );
        assert_eq!(remove_trailing_headings(&root_of(&doc)), 1);
        assert!(doc.html().contains("footer"));
    }

    #[test]
    fn keeps_an_empty_heading_that_has_content_after_it() {
        // The heading's own text is never examined -- only what follows it.
        let doc = Document::from(r#"<body><div id="root"><h2></h2><p>text</p></div></body>"#);
        assert_eq!(remove_trailing_headings(&root_of(&doc)), 0);
    }

    #[test]
    fn js_whitespace_matches_the_trim_upstream_relies_on() {
        assert!(is_js_whitespace(' ') && is_js_whitespace('\n') && is_js_whitespace('\u{a0}'));
        assert!(
            is_js_whitespace('\u{feff}'),
            "JS trims ZWNBSP; Rust's is_whitespace does not"
        );
        assert!(
            !is_js_whitespace('\u{85}'),
            "JS does not trim NEL; Rust's is_whitespace does"
        );
        assert!(!is_js_whitespace('x'));
    }
}
