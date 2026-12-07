//! Port of `standardize.ts` — unwrapLayoutTables (lines 550-599).
//!
//! Sites still use tables for page layout, and defuddle's own removal passes manufacture more of
//! them: emptying a table-of-contents cell leaves a table whose only surviving content is the
//! article. Such a table is a wrapper rather than data, so it is replaced by what it wraps.
//!
//! Upstream ends with `logDebug(_debug, 'Unwrapped layout tables:', count)`; there is no debug
//! channel here, so the count is returned instead, as the other ported passes do.

use dom_query::{Matcher, NodeRef, Selection};
use std::sync::LazyLock;

use crate::constants::BLOCK_LEVEL_ELEMENTS;
use crate::dom::{compile, tag_name};

static TABLE: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("table"));

/// Structure only a genuine data table carries. Any hit vetoes the unwrap.
static DATA_TABLE_HINTS: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile("thead, tfoot, th, caption"));

/// The table's own data cells -- upstream's `:scope > tbody > tr > td, :scope > tr > td`.
///
/// Walked by hand rather than selected. `:scope` is the load-bearing part of that selector: it is
/// what keeps a *nested* table's cells out of the count, and a descendant match cannot express it.
/// The bare `tr` branch is unreachable for parsed HTML, where the tree builder inserts the implied
/// `tbody`, but is kept because upstream's selector covers both and DOM-assembled trees hit it.
///
/// Returns the cells in document order, which is the order `querySelectorAll` yields for a
/// comma-separated selector (selector order does not enter into it).
fn direct_cells<'a>(table: &NodeRef<'a>) -> Vec<NodeRef<'a>> {
    let mut cells = Vec::new();
    for child in table.element_children() {
        let rows = match tag_name(&child).as_str() {
            "tbody" => child
                .element_children()
                .into_iter()
                .filter(|r| tag_name(r) == "tr")
                .collect(),
            "tr" => vec![child],
            _ => continue,
        };
        for row in rows {
            cells.extend(
                row.element_children()
                    .into_iter()
                    .filter(|c| tag_name(c) == "td"),
            );
        }
    }
    cells
}

/// Replace layout-only tables beneath `element` with the single block element each one wraps.
///
/// A table qualifies when it carries no data-table structure (`thead`, `tfoot`, `th`, `caption`),
/// exactly one of its *own* cells has text, and that cell holds exactly one non-empty element
/// child whose tag is block level. The table is then replaced in place by that child.
///
/// Returns the number of tables unwrapped.
pub fn unwrap_layout_tables(element: &NodeRef<'_>) -> usize {
    let (Some(table_sel), Some(hints)) = (TABLE.as_ref(), DATA_TABLE_HINTS.as_ref()) else {
        return 0;
    };

    // Collected up front, exactly as upstream's `Array.from(...)`: the loop mutates the tree it
    // just queried. No further restructuring is needed -- `dom_query` mutates through `&self`, so
    // the two-phase collect-then-mutate shape the other passes use does not apply here.
    let tables = Selection::from(*element)
        .select_matcher(table_sel)
        .nodes()
        .to_vec();
    let mut count = 0;

    for table in tables {
        // Defensive, as upstream: an earlier iteration can detach a whole subtree, and a table
        // that went with it should not be rewritten.
        if table.parent().is_none() {
            continue;
        }

        // The hint query is *not* scoped upstream, so a nested data table's `th` also protects the
        // layout table wrapping it. Surprising, but ported as-is -- it errs towards keeping tables.
        if !Selection::from(table)
            .select_single_matcher(hints)
            .is_empty()
        {
            continue;
        }

        let non_empty_cells: Vec<_> = direct_cells(&table)
            .into_iter()
            .filter(|td| !td.text().trim().is_empty())
            .collect();
        if non_empty_cells.len() != 1 {
            continue;
        }

        // `Element.children` skips text nodes, and so does this. A cell holding one block element
        // plus loose text therefore still unwraps, and the loose text is discarded along with the
        // table. Upstream's behaviour; kept.
        let children: Vec<_> = non_empty_cells[0]
            .element_children()
            .into_iter()
            .filter(|c| !c.text().trim().is_empty())
            .collect();

        if children.len() == 1 && BLOCK_LEVEL_ELEMENTS.contains(&tag_name(&children[0]).as_str()) {
            // `table.replaceWith(child)`, in the order the tree requires: move the child into the
            // table's slot first, because after the table is unlinked there is nothing to insert
            // against. `insert_before_of` detaches the child from the cell as part of the move.
            table.insert_before(&children[0].id);
            table.remove_from_parent();
            count += 1;
        }
    }

    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    fn unwrap_body(html: &str) -> (Document, usize) {
        let doc = Document::from(html);
        let body = doc.body().expect("body");
        let n = unwrap_layout_tables(&body);
        (doc, n)
    }

    #[test]
    fn unwraps_a_single_cell_layout_table_in_place() {
        let (doc, n) = unwrap_body(
            r#"<body><p>before</p>
               <table><tbody><tr><td><p>content</p></td></tr></tbody></table>
               <p>after</p></body>"#,
        );
        assert_eq!(n, 1);
        let html = doc.html();
        assert!(!html.contains("<table"), "wrapper must be gone: {html}");
        let (b, c) = (html.find("before").unwrap(), html.find("content").unwrap());
        let a = html.find("after").unwrap();
        assert!(
            b < c && c < a,
            "the child must keep the table's slot: {html}"
        );
    }

    #[test]
    fn keeps_tables_carrying_data_structure() {
        for hint in [
            "<thead><tr><td>h</td></tr></thead>",
            "<tfoot><tr><td>f</td></tr></tfoot>",
            "<caption>c</caption>",
        ] {
            let (doc, n) = unwrap_body(&format!(
                "<body><table>{hint}<tbody><tr><td><p>content</p></td></tr></tbody></table></body>"
            ));
            assert_eq!(n, 0, "{hint} must veto the unwrap");
            assert!(doc.html().contains("<table"), "{hint}: table must survive");
        }
    }

    #[test]
    fn keeps_tables_with_more_than_one_filled_cell() {
        let (_, n) = unwrap_body(
            r#"<body><table><tbody><tr>
                 <td><p>a</p></td><td><p>b</p></td>
               </tr></tbody></table></body>"#,
        );
        assert_eq!(n, 0);
    }

    #[test]
    fn ignores_cells_emptied_by_earlier_passes() {
        // The case the pass exists for: a two-cell layout table whose nav cell was emptied.
        let (doc, n) = unwrap_body(
            r#"<body><table><tbody><tr>
                 <td>   </td><td><p>article</p></td>
               </tr></tbody></table></body>"#,
        );
        assert_eq!(n, 1);
        assert!(doc.html().contains("<p>article</p>"));
    }

    #[test]
    fn counts_only_the_tables_own_cells() {
        // Naive port trap: `table.select("td")` finds three non-empty cells here and gives up,
        // whereas upstream's `:scope > tbody > tr > td` finds the one cell of the outer table and
        // unwraps it. The inner table is then examined on its own and correctly left alone.
        let (doc, n) = unwrap_body(
            r#"<body><table><tbody><tr><td>
                 <table><tbody><tr><td>a</td></tr><tr><td>b</td></tr></tbody></table>
               </td></tr></tbody></table></body>"#,
        );
        assert_eq!(n, 1);
        let html = doc.html();
        assert_eq!(
            html.matches("<table").count(),
            1,
            "inner table stays: {html}"
        );
        assert!(html.contains(">a<") && html.contains(">b<"), "{html}");
    }

    #[test]
    fn a_nested_data_table_protects_the_layout_table_around_it() {
        // Upstream's structure-hint query is unscoped, so the inner `th` saves the outer table
        // even though the outer one is pure layout. Documented here because it looks like a bug.
        let (doc, n) = unwrap_body(
            r#"<body><table><tbody><tr><td><div>
                 <table><tbody><tr><th>h</th><td>v</td></tr></tbody></table>
               </div></td></tr></tbody></table></body>"#,
        );
        assert_eq!(n, 0);
        assert_eq!(doc.html().matches("<table").count(), 2);
    }

    #[test]
    fn keeps_a_cell_whose_only_child_is_inline() {
        let (_, n) = unwrap_body(
            r#"<body><table><tbody><tr><td><span>x</span></td></tr></tbody></table></body>"#,
        );
        assert_eq!(n, 0);
    }

    #[test]
    fn drops_loose_cell_text_alongside_the_single_block_child() {
        // Upstream filters `cell.children`, which excludes text nodes -- so this unwraps and the
        // bare text is lost with the table. Ported quirk, asserted so a "fix" shows up as a diff.
        let (doc, n) = unwrap_body(
            r#"<body><table><tbody><tr><td>loose<p>kept</p></td></tr></tbody></table></body>"#,
        );
        assert_eq!(n, 1);
        let html = doc.html();
        assert!(html.contains("kept") && !html.contains("loose"), "{html}");
    }
}
