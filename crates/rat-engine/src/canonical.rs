use crate::{check, syntax};

#[test]
fn canonical_text_is_a_fixed_point() -> Result<(), syntax::Diagnostic> {
    let attachments = check::Attachments::from([(
        "cases.csv".to_owned(),
        b"size,survey\n40,\"A, first site\"\n55,\"B \"\"pilot\"\"\"\n".to_vec(),
    )]);
    for source in [
        include_str!("../fixtures/hamden.rat"),
        include_str!("../fixtures/families.rat"),
        include_str!("../fixtures/plates.rat"),
    ] {
        let tree = read(source)?;
        assert_eq!(syntax::print(&tree), source);
        assert_eq!(read(&syntax::print(&tree))?, tree);
        check::check(&tree, &attachments).map_err(first)?;
    }
    let base = read(include_str!("../fixtures/hamden.rat"))?;
    let operations = syntax::parse_operations("set regime = takeover set value[2] = 250_000 * usd")
        .map_err(first)?;
    let adopted = syntax::adopt(&base, &operations, "State takeover and market slump", None)
        .map_err(first)?;
    let adopted_text = syntax::print(&adopted);
    let adopted_again = read(&adopted_text)?;
    assert_eq!(adopted, adopted_again);
    check::check(&adopted_again, &attachments).map_err(first)?;
    let plates = read(include_str!("../fixtures/plates.rat"))?;
    let operations = syntax::parse_operations("set step[-2] = 0 * sqm observe drift[0] = 1 * sqm")
        .map_err(first)?;
    assert!(syntax::apply(&plates, &operations).is_err());
    let patched = syntax::apply(&plates, &operations[..1]).map_err(first)?;
    let patched_again = read(&syntax::print(&patched))?;
    assert_eq!(patched, patched_again);
    check::check(&patched_again, &attachments).map_err(first)?;
    let mut seed = 1;
    for _ in 0..256 {
        let expression = generate(&mut seed, 5);
        let source =
            format!("target trial\ntrial = {expression}\nquestion \"Check the fixed point\"");
        let tree = read(&source)?;
        let canonical = syntax::print(&tree);
        let reparsed = read(&canonical)?;
        assert_eq!(tree, reparsed, "{canonical}");
        assert_eq!(syntax::print(&reparsed), canonical);
    }
    Ok(())
}

fn read(source: &str) -> Result<syntax::Model, syntax::Diagnostic> {
    syntax::parse(source).map_err(first)
}

fn first(diagnostics: syntax::Diagnostics) -> syntax::Diagnostic {
    diagnostics.into_iter().next().unwrap_or_else(|| {
        syntax::Diagnostic::new(
            syntax::Span::default(),
            syntax::Code::Missing,
            "no diagnostic",
        )
    })
}

fn generate(seed: &mut u64, depth: u8) -> String {
    const ATOMS: &[&str] = &[
        "0",
        "-1",
        "00001234.500",
        "1.25E-9",
        "1000000000000000",
        "a",
        "a[-1, p - 1]",
        "false",
    ];
    const OPERATORS: &[&str] = &["+", "-", "*", "/", "^", "<", "==", ">=", "&&", "||"];
    if depth == 0 {
        return ATOMS[choice(seed, ATOMS.len())].to_owned();
    }
    let pattern = choice(seed, 10);
    let left = generate(seed, depth - 1);
    match pattern {
        0 => format!("-({left})"),
        1 => format!("!({left})"),
        2 => format!("sum(p: {left})"),
        3 => format!("sqrt({left})"),
        4 => format!(
            "if {left} {{ {} }} else {{ {} }}",
            generate(seed, depth - 1),
            generate(seed, depth - 1)
        ),
        5 => format!(
            "match {left} {{ a => {}, b => {} }}",
            generate(seed, depth - 1),
            generate(seed, depth - 1)
        ),
        _ => {
            let op = OPERATORS[choice(seed, OPERATORS.len())];
            let right = generate(seed, depth - 1);
            format!("({left}) {op} ({right})")
        }
    }
}

fn choice(seed: &mut u64, variants: usize) -> usize {
    *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    usize::from(seed.to_le_bytes()[5]) % variants
}
