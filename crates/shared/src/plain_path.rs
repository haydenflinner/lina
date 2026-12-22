//! Canonical paths in the form a script sees them.

/// A canonical path as text a script can compare and split on `/`. On
/// Windows, `std::fs::canonicalize` gives the verbatim form (`\\?\D:\x`,
/// `\\?\UNC\host\share`); this strips the prefix and uses `/` separators
/// (`D:/x`, `//host/share`). Other platforms keep the path as it is.
pub fn plain_path(p: &std::path::Path) -> String {
    let text = p.to_string_lossy().into_owned();
    if cfg!(windows) { plain_windows(&text) } else { text }
}

fn plain_windows(text: &str) -> String {
    let text = if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = text.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        text.to_string()
    };
    text.replace('\\', "/")
}

#[cfg(test)]
mod tests {
    use super::plain_windows;

    #[test]
    fn verbatim_windows_paths_become_plain() {
        assert_eq!(plain_windows(r"\\?\D:\dsa\tools\lib"), "D:/dsa/tools/lib");
        assert_eq!(plain_windows(r"\\?\UNC\host\share\x"), "//host/share/x");
        assert_eq!(plain_windows(r"D:\a\b"), "D:/a/b");
    }
}
