from scripts.fi_rust_book_quarantine import visible_markdown


def test_visible_markdown_preserves_visible_rust_and_cli_code():
    markdown = """# Heading

```rust,ignore
# hidden code
    # also hidden
#![allow(unused)]
#[cfg(target_os = "linux")]
## quoted-leading-hash
let string = "foo


bar";
```

```console
# this shell comment is visible
$ cargo test
```
"""
    actual = visible_markdown(markdown)
    assert "hidden code" not in actual
    assert "also hidden" not in actual
    assert "#![allow(unused)]\n#[cfg" in actual
    assert "\n# quoted-leading-hash\n" in actual
    assert '"foo\n\n\nbar";' in actual
    assert "# this shell comment is visible" in actual
