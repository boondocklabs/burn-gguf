use std::env;
use std::fmt;
use std::num::ParseIntError;
use std::str::FromStr;

/// Represents a parsing error for command-line arguments.
#[derive(Debug)]
enum ParseError {
    InvalidFormat,
    ParseIntError(ParseIntError),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            ParseError::InvalidFormat => write!(f, "Invalid argument format"),
            ParseError::ParseIntError(e) => write!(f, "Parse error: {}", e),
        }
    }
}

impl From<ParseIntError> for ParseError {
    fn from(e: ParseIntError) -> Self {
        ParseError::ParseIntError(e)
    }
}

/// Parses a string into a u32, supporting decimal, hex (0x), binary (0b), and underscores.
fn parse_operand(s: &str) -> Result<u32, ParseError> {
    let s = s.replace("_", "");
    if s.starts_with("0x") {
        u32::from_str_radix(&s[2..], 16).map_err(ParseError::from)
    } else if s.starts_with("0b") {
        u32::from_str_radix(&s[2..], 2).map_err(ParseError::from)
    } else {
        u32::from_str(&s).map_err(ParseError::from)
    }
}

/// Prints a row of the table.
fn print_row(op: &str, value: u32) {
    println!(
        "{:<20} | {:<10} | {:<10} | {:<30}",
        op,
        value,
        format!("0x{:X}", value),
        format!("{:b}", value)
    );
}

/// Performs various bitwise and arithmetic operations on two u32 values.
fn compute_operations(a: u32, b: u32) -> Vec<(&'static str, u32)> {
    let mut results = Vec::new();

    results.push(("a", a));
    results.push(("b", b));

    results.push(("AND", a & b));
    results.push(("OR", a | b));
    results.push(("XOR", a ^ b));
    results.push(("NAND", !(a & b)));
    results.push(("NOR", !(a | b)));
    results.push(("XNOR", !(a ^ b)));

    results.push(("!a", !a));
    results.push(("!b", !b));

    results.push(("a << 1", a.rotate_left(1)));
    results.push(("a >> 1", a.rotate_right(1)));
    results.push(("b << 1", b.rotate_left(1)));
    results.push(("b >> 1", b.rotate_right(1)));

    results.push(("a + b (wrapping)", a.wrapping_add(b)));
    results.push(("a + b (saturating)", a.saturating_add(b)));
    results.push(("a - b (wrapping)", a.wrapping_sub(b)));
    results.push(("a - b (saturating)", a.saturating_sub(b)));

    results.push(("min(a,b)", a.min(b)));
    results.push(("max(a,b)", a.max(b)));
    results.push(("abs_diff", a.abs_diff(b)));

    results.push(("leading_zeros(a)", a.leading_zeros()));
    results.push(("trailing_zeros(a)", a.trailing_zeros()));
    results.push(("count_ones(a)", a.count_ones()));
    results.push(("reverse_bits(a)", a.reverse_bits()));

    results
}

/// Main entry point of the command-line tool.
fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() != 3 {
        eprintln!("Usage: wordlab <operand1> <operand2>");
        return;
    }

    let a = match parse_operand(&args[1]) {
        Ok(val) => val,
        Err(e) => {
            eprintln!("Error parsing first operand: {}", e);
            return;
        }
    };
    let b = match parse_operand(&args[2]) {
        Ok(val) => val,
        Err(e) => {
            eprintln!("Error parsing second operand: {}", e);
            return;
        }
    };

    println!("{:<20} | {:<10} | {:<10} | {:<30}", "Operation", "Decimal", "Hex", "Binary");
    println!("{:-<20} | {:-<10} | {:-<10} | {:-<30}", "", "", "", "");
    for (op, val) in compute_operations(a, b) {
        print_row(op, val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_operand_decimal() {
        assert_eq!(parse_operand("42"), Ok(42));
    }

    #[test]
    fn test_parse_operand_hex() {
        assert_eq!(parse_operand("0x2A"), Ok(42));
    }

    #[test]
    fn test_parse_operand_binary() {
        assert_eq!(parse_operand("0b101010"), Ok(42));
    }

    #[test]
    fn test_parse_operand_with_underscores() {
        assert_eq!(parse_operand("4_2"), Ok(42));
    }

    #[test]
    fn test_parse_operand_invalid() {
        assert!(parse_operand("xyz").is_err());
    }

    #[test]
    fn test_compute_operations() {
        let ops = compute_operations(0b1010, 0b1100);
        assert_eq!(ops[2].1, 0b1000); // AND
        assert_eq!(ops[3].1, 0b1110); // OR
        assert_eq!(ops[4].1, 0b0110); // XOR
        assert_eq!(ops[5].1, !0b1000); // NAND
        assert_eq!(ops[6].1, !0b1110); // NOR
        assert_eq!(ops[7].1, !0b0110); // XNOR
        assert_eq!(ops[8].1, !0b1010); // !a
        assert_eq!(ops[9].1, !0b1100); // !b
        assert_eq!(ops[10].1, 0b0101); // a << 1
        assert_eq!(ops[11].1, 0b0101); // a >> 1 (rotate)
        assert_eq!(ops[12].1, 0b1100); // b << 1
        assert_eq!(ops[13].1, 0b0110); // b >> 1 (rotate)
        assert_eq!(ops[14].1, 0b1010.wrapping_add(0b1100)); // a + b (wrapping)
        assert_eq!(ops[15].1, 0b1010.saturating_add(0b1100)); // a + b (saturating)
        assert_eq!(ops[16].1, 0b1010.wrapping_sub(0b1100)); // a - b (wrapping)
        assert_eq!(ops[17].1, 0b1010.saturating_sub(0b1100)); // a - b (saturating)
        assert_eq!(ops[18].1, 0b1010.min(0b1100)); // min
        assert_eq!(ops[19].1, 0b1010.max(0b1100)); // max
        assert_eq!(ops[20].1, 0b1010.abs_diff(0b1100)); // abs_diff
        assert_eq!(ops[21].1, 0b1010.leading_zeros()); // leading_zeros
        assert_eq!(ops[22].1, 0b1010.trailing_zeros()); // trailing_zeros
        assert_eq!(ops[23].1, 0b1010.count_ones()); // count_ones
        assert_eq!(ops[24].1, 0b1010.reverse_bits()); // reverse_bits
    }
}
