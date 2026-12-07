# Vendored crates

## html5ever 0.39.0, with upstream's fix for a meta charset cut short

`html5ever/` is html5ever 0.39.0 as published on crates.io, with one file replaced: `src/encoding.rs` is 0.40.0's,
which is 0.39.0's plus [servo/html5ever#764](https://github.com/servo/html5ever/pull/764) (`a7588d1a94c7`), the fix
and its two tests. The `.crate` it was unpacked from has SHA-256
`46a1761807faccc9a19e86944bbf40610014066306f96edcdedc2fb714bcb7b8`, the checksum `Cargo.lock` pinned for html5ever
0.39.0 before this directory existed. `[patch.crates-io]` in `../Cargo.toml` builds dom_query against it. html5ever is
MIT OR Apache-2.0; both licences are in the directory.

**The bug.** For a `<meta http-equiv=content-type>`, the tree builder runs the spec's "extract a character encoding
from a meta element" over the `content` attribute. 0.39.0's step 4 reads the byte after `charset` and any whitespace
without checking that there is one, so a value that ends there panics: `index out of bounds: the len is 17 but the
index is 17` for `text/html;charset`. The fix reads it with `get`, so such a value yields no encoding, as the spec
says. Nothing else moves: dom_query parses through html5ever's driver, which ignores the encodings the tree builder
reports (`html5ever/src/driver.rs`, `loop_until_done`), so the panic was the only effect the sniffer ever had on a
parse.

Found in the v5 extraction on 2026-10-05, on trakyabirlik.com.tr pages that write
`<meta http-equiv=content-type content=text/html;charset =iso-8859-9 />`: unquoted, the value ends at the space,
and `=iso-8859-9` becomes an attribute of its own. HarkParser kept readability's answer and counted a backend
failure. A check in `src/` could not cover it: html5ever reads the tag by the same rule in `<head>`, in `<body>` and
in every fragment the passes parse again (the schema rung parses a JSON-LD `articleBody` that way), and a character
reference (`charse&#116;`) spells the value as well as the letters do. The tests in `src/core.rs`, `src/dom.rs` and
`tests/test_meta_charset.py` fail without the fix.

**Why not upgrade.** dom_query 0.28.0, its newest release, requires html5ever ^0.39. And 0.40 is not a patch
release: it reworks the tokenizer, the tree builder and the serializer. 0.40.0's serializer drops the lead byte of
every character from U+0080 to U+00BF but the no-break space, so dom_query's `html()` panics (`Failed to serialize
HTML`) on text holding ©, «, » or °; 0.40.1 fixes that.

**Check it.** From anywhere in the repo. It exits 0 and says so only for a correct copy, and otherwise stops at the
first step that fails:

```bash
(v="$(git rev-parse --show-toplevel)/defuddle_rust/vendor/html5ever" && cd "$(mktemp -d)" &&
  curl -fsSLO https://static.crates.io/crates/html5ever/html5ever-0.39.0.crate &&
  curl -fsSLO https://static.crates.io/crates/html5ever/html5ever-0.40.0.crate &&
  printf '%s  %s\n' \
    46a1761807faccc9a19e86944bbf40610014066306f96edcdedc2fb714bcb7b8 html5ever-0.39.0.crate \
    a1fb45cc6b576ff3c8053c7a1a4c14b2b24ae166ab6a3e5bc5856aa45d39de70 html5ever-0.40.0.crate | shasum -a 256 -c &&
  tar xzf html5ever-0.39.0.crate && tar xzf html5ever-0.40.0.crate &&
  cmp html5ever-0.40.0/src/encoding.rs "$v/src/encoding.rs" &&
  diff -r -x encoding.rs html5ever-0.39.0 "$v" &&
  echo "vendor/html5ever is html5ever 0.39.0 with 0.40.0's src/encoding.rs")
```

**Pinned.** The patch drops html5ever's checksum from `Cargo.lock`, so `tests/test_meta_charset.py` pins the git tree
of `html5ever/` (`VENDORED_TREE`): an edit, a reformat or a second local fix there fails it. Move the pin only after the
check above passes.

**Remove it** once dom_query moves to html5ever 0.40 and `Cargo.lock` resolves 0.40.1 or later without the patch, not
0.40.0 (`cargo tree -i html5ever` says which); `tests/test_meta_charset.py` fails when the patch goes unused. Delete
`vendor/` and the `[patch.crates-io]` table, update dom_query, delete `VENDORED_TREE` and the two
`test_the_vendored_html5ever_*` tests (ruff then flags the imports they leave), and fix what
`git grep -nE 'vendor/(html5ever|README)|defuddle_rust/vendor|vendored 0\.39|VENDORED_TREE'` still finds, the
`.gitignore` rule for a vendored crate's `target/` among them. Keep the other tests.
