//! Shared display conventions for Rat's numerical readouts.

/// Format a figure to four significant digits, without grouping.
///
/// Use fixed notation for rounded exponents from −6 through 9. Nonfinite
/// figures are unavailable; either signed zero prints as zero.
pub fn figure(value: f64) -> String {
    if !value.is_finite() {
        return "–".into();
    }
    if value == 0.0 {
        return "0".into();
    }

    // Round once, before locating the decimal point, so carries change the exponent.
    let scientific = format!("{value:.3e}");
    let Some((mantissa, exponent)) = scientific.split_once('e') else {
        return scientific;
    };
    let Ok(exponent) = exponent.parse::<i32>() else {
        return scientific;
    };
    if !(-6..=9).contains(&exponent) {
        return scientific;
    }

    let (sign, mantissa) = mantissa
        .strip_prefix('-')
        .map_or(("", mantissa), |m| ("-", m));
    let digits = mantissa.replace('.', "");
    let point = exponent + 1;
    if let Ok(point) = usize::try_from(point)
        && point > 0
    {
        if point < digits.len() {
            let (whole, fraction) = digits.split_at(point);
            return format!("{sign}{whole}.{fraction}");
        }
        return format!("{sign}{digits}{}", "0".repeat(point - digits.len()));
    }
    let zeros = usize::try_from(point.unsigned_abs()).unwrap_or_default();
    format!("{sign}0.{}{digits}", "0".repeat(zeros))
}

#[cfg(test)]
mod tests {
    use super::figure;

    #[test]
    fn rounding_places_the_decimal_after_the_carry() {
        for (value, text) in [
            (290_552.527_918_306_5, "290600"),
            (0.443_021, "0.4430"),
            (0.009_999_7, "0.01000"),
            (-9.999_7, "-10.00"),
            (9.999_7e9, "1.000e10"),
            (f64::from_bits(1), "4.941e-324"),
        ] {
            assert_eq!(figure(value), text);
        }
    }
}
