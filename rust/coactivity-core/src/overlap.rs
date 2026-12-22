//! Packed binary overlap and deterministic weighted circular-shift counts.
//! Inputs are column-major bits, little-endian, byte padded per series.
use crate::Error;
use std::thread;

struct Series {
    active: Vec<u64>,
    usable: Vec<u64>,
    complete: bool,
    has_activity: bool,
}

pub struct BinaryPanel {
    length: usize,
    columns: Vec<Series>,
}

pub struct BinaryCounts {
    pub intersection: Vec<u64>,
    pub active_row: Vec<u64>,
    pub support: Vec<u64>,
}

pub struct PermutationCounts {
    pub counts: Vec<i64>,
    pub eligible: Vec<bool>,
}

fn zeros<T: Default + Clone>(count: usize) -> Result<Vec<T>, Error> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::Capacity)?;
    values.resize(count, T::default());
    Ok(values)
}

fn words(input: &[u8], length: usize) -> Result<Vec<u64>, Error> {
    if length % 8 != 0 && input.last().is_some_and(|x| x >> (length % 8) != 0) {
        return Err(Error::Invalid("nonzero padding bits"));
    }
    Ok(input
        .chunks(8)
        .map(|part| {
            let mut buffer = [0; 8];
            buffer[..part.len()].copy_from_slice(part);
            u64::from_le_bytes(buffer)
        })
        .collect())
}

fn intersection(a: &[u64], b: &[u64]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| u64::from((x & y).count_ones()))
        .sum()
}

impl BinaryPanel {
    pub fn from_bits(
        active: &[u8],
        usable: &[u8],
        length: usize,
        width: usize,
    ) -> Result<Self, Error> {
        if width > 2048 || length.saturating_mul(width) > 67_108_864 {
            return Err(Error::Invalid("panel exceeds the bounded kernel shape"));
        }
        let stride = length.div_ceil(8);
        let required = stride.checked_mul(width).ok_or(Error::Capacity)?;
        if required != active.len() || required != usable.len() {
            return Err(Error::Invalid("packed data do not match panel dimensions"));
        }
        let mut columns = Vec::new();
        columns
            .try_reserve_exact(width)
            .map_err(|_| Error::Capacity)?;
        for i in 0..width {
            let range = i * stride..(i + 1) * stride;
            let a = words(&active[range.clone()], length)?;
            let u = words(&usable[range], length)?;
            if a.iter().zip(&u).any(|(x, mask)| x & !mask != 0) {
                return Err(Error::Invalid("activity in an unavailable bin"));
            }
            columns.push(Series {
                complete: intersection(&u, &u) == length as u64,
                has_activity: a.iter().any(|&v| v != 0),
                active: a,
                usable: u,
            });
        }
        Ok(Self { length, columns })
    }

    /// Row-major square counts. The column margins are the transposed row margins.
    pub fn binary_counts(&self) -> Result<BinaryCounts, Error> {
        let n = self.columns.len();
        let mut result = BinaryCounts {
            intersection: zeros(n * n)?,
            active_row: zeros(n * n)?,
            support: zeros(n * n)?,
        };
        for (i, a) in self.columns.iter().enumerate() {
            for (j, b) in self.columns.iter().enumerate().skip(i) {
                let ab = i * n + j;
                let ba = j * n + i;
                result.intersection[ab] = intersection(&a.active, &b.active);
                result.intersection[ba] = result.intersection[ab];
                result.support[ab] = intersection(&a.usable, &b.usable);
                result.support[ba] = result.support[ab];
                result.active_row[ab] = intersection(&a.active, &b.usable);
                result.active_row[ba] = intersection(&b.active, &a.usable);
            }
        }
        Ok(result)
    }

    /// Shift the *earlier input column*. Each worker owns full result rows,
    /// so integer reduction order and output indexing are independent of jobs.
    pub fn permutation_counts(
        &self,
        shifts: &[usize],
        weights: &[i64],
        jobs: usize,
    ) -> Result<PermutationCounts, Error> {
        if !(1..=64).contains(&jobs) {
            return Err(Error::Invalid("n_jobs must be in [1, 64]"));
        }
        if shifts.len() != weights.len() {
            return Err(Error::Invalid(
                "shifts and multiplicities must be aligned vectors",
            ));
        }
        if shifts.iter().any(|&s| s >= self.length) {
            return Err(Error::Invalid("shifts must be in [0, length)"));
        }
        if weights.iter().any(|&w| w <= 0) {
            return Err(Error::Invalid("multiplicities must be positive"));
        }
        let draws = weights
            .iter()
            .try_fold(0_i64, |sum, &w| sum.checked_add(w))
            .ok_or(Error::Overflow(
                "total multiplicity exceeds the int64 count range",
            ))?;
        let n = self.columns.len();
        let pairs = n * n.saturating_sub(1) / 2;
        let steps = pairs
            .saturating_mul(self.length.div_ceil(64))
            .saturating_mul(shifts.len());
        if shifts.len() > 1_000_000 || steps > 1_000_000_000 {
            return Err(Error::Invalid("permutation work limit exceeded"));
        }
        let mut output = PermutationCounts {
            counts: zeros(pairs)?,
            eligible: zeros(pairs)?,
        };
        if pairs == 0 {
            return Ok(output);
        }
        let workers = jobs
            .min(n - 1)
            .min(thread::available_parallelism().map_or(1, usize::from));
        if workers == 1 {
            self.compute_rows(
                0,
                shifts,
                weights,
                draws,
                &mut output.counts,
                &mut output.eligible,
            );
            return Ok(output);
        }
        thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut counts = output.counts.as_mut_slice();
            let mut eligible = output.eligible.as_mut_slice();
            let block_size = (n - 1).div_ceil(workers);
            for start in (0..n - 1).step_by(block_size) {
                let end = (start + block_size).min(n - 1);
                let size: usize = (start..end).map(|i| n - i - 1).sum();
                let (block_counts, rest_counts) = counts.split_at_mut(size);
                let (block_eligible, rest_eligible) = eligible.split_at_mut(size);
                counts = rest_counts;
                eligible = rest_eligible;
                handles.push(
                    thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            self.compute_rows(
                                start,
                                shifts,
                                weights,
                                draws,
                                block_counts,
                                block_eligible,
                            )
                        })
                        .map_err(|_| Error::Worker)?,
                );
            }
            for handle in handles {
                handle.join().map_err(|_| Error::Worker)?;
            }
            Ok::<_, Error>(())
        })?;
        Ok(output)
    }

    fn compute_rows(
        &self,
        mut i: usize,
        shifts: &[usize],
        weights: &[i64],
        draws: i64,
        mut counts: &mut [i64],
        mut eligible: &mut [bool],
    ) {
        while !counts.is_empty() {
            let a = &self.columns[i];
            let later = &self.columns[i + 1..];
            let mut positive = Vec::new();
            for (j, b) in later.iter().enumerate() {
                eligible[j] = a.complete && b.complete && (a.has_activity || b.has_activity);
                if !eligible[j] {
                    continue;
                }
                let observed = intersection(&a.active, &b.active);
                if observed == 0 {
                    counts[j] = draws;
                } else {
                    positive.push((j, observed));
                }
            }
            if !positive.is_empty() {
                let mut shifted = vec![0; a.active.len()];
                for (&shift, &weight) in shifts.iter().zip(weights) {
                    rotate(&a.active, self.length, shift, &mut shifted);
                    for &(j, observed) in &positive {
                        if intersection(&shifted, &later[j].active) >= observed {
                            counts[j] += weight;
                        }
                    }
                }
            }
            counts = &mut counts[later.len()..];
            eligible = &mut eligible[later.len()..];
            i += 1;
        }
    }
}

// Fill each output word from at most two adjacent input words. A partial
// final word wraps to the first input bit at length, never at a padded bit.
// Trailing output bits need no mask because the other operand is zero-padded.
fn rotate(input: &[u64], length: usize, shift: usize, output: &mut [u64]) {
    let mut start = if shift == 0 { 0 } else { length - shift };
    for out in output {
        let word = start / 64;
        let offset = start % 64;
        *out = input[word] >> offset;
        if offset != 0 && word + 1 < input.len() {
            *out |= input[word + 1] << (64 - offset);
        }
        let until_wrap = length - start;
        if until_wrap < 64 {
            *out |= input[0] << until_wrap;
            start = 64 - until_wrap;
        } else if until_wrap == 64 {
            start = 0;
        } else {
            start += 64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_buffers_and_draws() {
        assert!(BinaryPanel::from_bits(&[], &[], 2, 2).is_err());
        assert!(BinaryPanel::from_bits(&[4], &[3], 2, 1).is_err());
        assert!(BinaryPanel::from_bits(&[1], &[2], 2, 1).is_err());
        assert!(BinaryPanel::from_bits(&[], &[], 0, usize::MAX).is_err());
        let panel = BinaryPanel::from_bits(&[1, 2], &[3, 3], 2, 2).unwrap();
        assert!(panel.permutation_counts(&[2], &[1], 1).is_err());
        assert!(panel.permutation_counts(&[1], &[0], 1).is_err());
        assert!(panel.permutation_counts(&[1], &[], 1).is_err());
        assert!(panel.permutation_counts(&[], &[], 0).is_err());
        assert!(matches!(
            panel.permutation_counts(&[0, 1], &[i64::MAX, 1], 1),
            Err(Error::Overflow(_))
        ));
    }

    #[test]
    fn all_rotations_across_word_boundaries() {
        for n in 1_usize..=193 {
            let mut bits = vec![0; n.div_ceil(64)];
            let mut shifted = bits.clone();
            for i in 0..n {
                if i % 11 < 3 || i % 7 == 1 {
                    bits[i / 64] |= 1 << (i % 64);
                }
            }
            for shift in 0..n {
                rotate(&bits, n, shift, &mut shifted);
                for i in 0..n {
                    let j = (i + shift) % n;
                    assert_eq!(
                        (bits[i / 64] >> (i % 64)) & 1,
                        (shifted[j / 64] >> (j % 64)) & 1
                    );
                }
            }
        }
    }
}
