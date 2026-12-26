use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Token<'a> {
    Word(&'a str),
    Number(f64),
    Punct(char),
}

impl<'a> fmt::Display for Token<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Token::Word(w) => write!(f, "{w}"),
            Token::Number(n) => write!(f, "{n:.3}"),
            Token::Punct(c) => write!(f, "{c}"),
        }
    }
}

pub fn count_words(src: &str) -> HashMap<&str, usize> {
    let mut counts = HashMap::new();
    for w in src.split_whitespace() {
        *counts.entry(w).or_insert(0) += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counts() {
        let c = count_words("a b a");
        assert_eq!(c["a"], 2);
    }
}
