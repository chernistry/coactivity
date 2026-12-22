//! Event kernels on canonical identifiers and integer UTC microseconds.
//! All inputs are borrowed or owned Rust values. No interpreter is required.
#![forbid(unsafe_code)]

use std::fmt;
pub mod events;
pub mod overlap;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Invalid(&'static str),
    Overflow(&'static str),
    Capacity,
    Worker,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) | Self::Overflow(message) => f.write_str(message),
            Self::Capacity => f.write_str("insufficient capacity for kernel output"),
            Self::Worker => f.write_str("unable to run kernel worker"),
        }
    }
}

impl std::error::Error for Error {}

/// Count (left first, tie, right first) on aligned observations. The tie
/// interval includes both endpoints, even across the signed timestamp range.
pub fn order_counts(
    left: &[i64],
    right: &[i64],
    tolerance: u64,
) -> Result<(usize, usize, usize), Error> {
    if left.len() != right.len() {
        return Err(Error::Invalid("timestamp vectors must be aligned"));
    }
    let mut counts = (0, 0, 0);
    for (&a, &b) in left.iter().zip(right) {
        if a.abs_diff(b) <= tolerance {
            counts.1 += 1;
        } else if a < b {
            counts.0 += 1;
        } else {
            counts.2 += 1;
        }
    }
    Ok(counts)
}

/// Maximum one-to-one matching on sorted event times. An event that already
/// precedes the other stream by more than tolerance cannot match any suffix.
pub fn coincidence_counts(left: &[i64], right: &[i64], tolerance: u64) -> Result<usize, Error> {
    if !left.is_sorted() || !right.is_sorted() {
        return Err(Error::Invalid("timestamp vectors must be sorted"));
    }
    let (mut i, mut j, mut count) = (0, 0, 0);
    while i < left.len() && j < right.len() {
        if left[i].abs_diff(right[j]) <= tolerance {
            count += 1;
            i += 1;
            j += 1;
        } else if left[i] < right[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    Ok(count)
}

/// Return the exact numerator and denominator of P(X >= successes) for
/// X ~ Binomial(trials, 1/2). A limit of 63 keeps both totals in u64.
pub fn sign_tail(successes: u32, trials: u32) -> Result<(u64, u64), Error> {
    if successes > trials || trials > 63 {
        return Err(Error::Invalid("require 0 <= successes <= trials <= 63"));
    }
    let (mut term, mut tail) = (1_u128, 0_u128);
    for k in 0..=trials - successes {
        if k > 0 {
            term = term * u128::from(trials - k + 1) / u128::from(k);
        }
        tail += term;
    }
    Ok((tail as u64, 1_u64 << trials))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extremes_and_ties() {
        assert_eq!(
            order_counts(&[i64::MIN, 1, 7], &[i64::MAX, 2, 5], 1),
            Ok((1, 1, 1))
        );
        assert!(order_counts(&[], &[0], 0).is_err());
        assert_eq!(coincidence_counts(&[0, 0, 1, 2], &[0, 3], 1), Ok(2));
        assert!(coincidence_counts(&[1, 0], &[], 1).is_err());
    }

    #[test]
    fn finite_coin_tail() {
        assert_eq!(sign_tail(3, 4), Ok((5, 16)));
        assert_eq!(sign_tail(0, 63), Ok((1 << 63, 1 << 63)));
        assert_eq!(sign_tail(63, 63), Ok((1, 1 << 63)));
        assert!(sign_tail(0, 64).is_err());
        assert!(sign_tail(2, 1).is_err());
    }
}
