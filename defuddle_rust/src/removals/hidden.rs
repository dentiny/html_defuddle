//! Port of `src/removals/hidden.ts`.
//!
//! Upstream branches on whether it is running in a real browser and only consults
//! `getComputedStyle` when it is -- under JSDOM or linkedom, without stylesheets, it calls that
//! path "extremely slow and unreliable" and skips it. There is no CSS engine here either, so the
//! non-browser branch *is* the reference semantics and this port is complete rather than
//! degraded: inline `style` attributes plus CSS-framework hidden utilities.

use dom_query::{Document, NodeId};
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

use crate::dom::{class_name, has_responsive_show_class};

static HIDDEN_STYLE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:^|;\s*)(?:display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0)(?:\s*;|\s*$)").unwrap()
});

/// Selector for maths that must survive hiding, as upstream.
const MATH_SELECTOR: &str = "math, [data-mathml], .katex-mathml";

/// Ids of every node that is, or contains, maths.
///
/// Upstream asks `element.querySelector(MATH_SELECTOR)` per element, which is a subtree scan
/// inside a loop over every element -- quadratic in the worst case. Collecting the hits once and
/// walking each one's ancestors is the same predicate computed the other way round, and linear.
fn math_protected(doc: &Document) -> HashSet<NodeId> {
    let mut protected = HashSet::new();
    for hit in doc.select(MATH_SELECTOR).nodes() {
        protected.insert(hit.id);
        for ancestor in hit.ancestors(None) {
            protected.insert(ancestor.id);
        }
    }
    protected
}

/// Remove elements hidden by an inline style or a framework utility class.
///
/// Returns the number of elements removed.
pub fn remove_hidden_elements(doc: &Document) -> usize {
    // Sites wrap MathML in display:none spans for accessibility, showing an image or SVG
    // instead. Removing those would take the only machine-readable copy of the maths with it.
    let protected = math_protected(doc);
    let mut doomed = Vec::new();

    for element in doc.select("*").nodes() {
        if protected.contains(&element.id) {
            continue;
        }

        if let Some(style) = element.attr("style") {
            if HIDDEN_STYLE.is_match(&style) {
                doomed.push(*element);
                continue;
            }
        }

        let class_attr = class_name(element);
        if class_attr.is_empty() || has_responsive_show_class(&class_attr) {
            continue;
        }

        // Exact `hidden`/`invisible`, plus variant prefixes like `sm:hidden`. Tailwind arbitrary
        // variants containing `[` (e.g. `group-[.state]:hidden`) are conditional on runtime state
        // rather than unconditional hiding, so they are left alone.
        let hidden_by_class = class_attr.split_whitespace().any(|token| {
            token == "hidden"
                || token == "invisible"
                || (!token.contains('[')
                    && (token.ends_with(":hidden") || token.ends_with(":invisible")))
        });
        if hidden_by_class {
            doomed.push(*element);
        }
    }

    let count = doomed.len();
    for element in doomed {
        element.remove_from_parent();
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_inline_hidden_styles() {
        let doc = Document::from(
            r#"<body><p style="display: none">gone</p><p style="visibility:hidden">gone</p>
               <p style="opacity: 0">gone</p><p style="color: red">kept</p></body>"#,
        );
        assert_eq!(remove_hidden_elements(&doc), 3);
        assert!(doc.html().contains("kept"));
        assert!(!doc.html().contains("gone"));
    }

    #[test]
    fn removes_framework_hidden_classes() {
        let doc = Document::from(
            r#"<body><p class="hidden">a</p><p class="sm:hidden">b</p><p class="invisible">c</p>
               <p class="prose">d</p></body>"#,
        );
        assert_eq!(remove_hidden_elements(&doc), 3);
        assert!(doc.html().contains(">d<"));
    }

    #[test]
    fn keeps_elements_visible_at_some_breakpoint() {
        let doc = Document::from(r#"<body><p class="hidden sm:flex">kept</p></body>"#);
        assert_eq!(remove_hidden_elements(&doc), 0);
    }

    #[test]
    fn keeps_tailwind_arbitrary_variants() {
        let doc = Document::from(r#"<body><p class="group-[.state]:hidden">kept</p></body>"#);
        assert_eq!(remove_hidden_elements(&doc), 0);
    }

    #[test]
    fn never_removes_hidden_mathml_or_its_wrappers() {
        let doc = Document::from(
            r#"<body><span class="katex-mathml" style="display:none"><math><mi>x</mi></math></span>
               <div style="display:none"><p>gone</p></div></body>"#,
        );
        remove_hidden_elements(&doc);
        assert!(doc.html().contains("<math"), "hidden MathML must survive");
        assert!(!doc.html().contains("gone"));
    }
}
