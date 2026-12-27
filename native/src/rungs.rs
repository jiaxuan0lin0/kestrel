//! The feed-forward rungs that the near starts of a group share (near_start_filter.py, group_rungs).
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// ``usable`` holds ``cells`` x ``levels`` flags per start, ``group`` the group of each. In every physics cell a group
/// takes the rung at which most of its starts are usable (the smallest on a tie); a start is kept when it is usable at
/// all of them. While a group keeps no start, it gives up the rung of the cell with the fewest usable starts (the first
/// on a tie). Returns the rungs, ``none`` where a group has none, and the kept starts.
pub fn shared(group: &[i64], groups: usize, usable: &[bool], cells: usize, levels: usize, none: u8) -> (Vec<u8>, Vec<bool>) {
    let mut first = vec![0usize; groups + 1];
    for &g in group {
        first[g as usize + 1] += 1;
    }
    for g in 0..groups {
        first[g + 1] += first[g];
    }
    let mut next = first.clone();
    let mut members = vec![0u32; group.len()];
    for (start, &g) in group.iter().enumerate() {
        members[next[g as usize]] = start as u32;
        next[g as usize] += 1;
    }
    let kept: Vec<AtomicBool> = group.iter().map(|_| AtomicBool::new(false)).collect();
    let mut rungs = vec![none; groups * cells];
    rungs.par_chunks_mut(cells).enumerate().with_min_len(1024).for_each_init(
        || vec![0u32; cells * levels],
        |counts, (g, rungs)| {
            let members = &members[first[g]..first[g + 1]];
            let flags = |start: u32| &usable[start as usize * cells * levels..][..cells * levels];
            counts.fill(0);
            for &start in members {
                counts.iter_mut().zip(flags(start)).for_each(|(count, &flag)| *count += flag as u32);
            }
            for (cell, rung) in rungs.iter_mut().enumerate() {
                let counts = &counts[cell * levels..][..levels];
                let most = *counts.iter().max().unwrap();
                if most > 0 {
                    *rung = counts.iter().position(|&count| count == most).unwrap() as u8;
                }
            }
            while rungs.iter().any(|&rung| rung != none) {
                let mut any = false;
                for &start in members {
                    let flags = flags(start);
                    if rungs.iter().enumerate().all(|(cell, &rung)| rung == none || flags[cell * levels + rung as usize]) {
                        kept[start as usize].store(true, Relaxed);
                        any = true;
                    }
                }
                if any {
                    break;
                }
                let support = |cell: usize| counts[cell * levels + rungs[cell] as usize];
                let least = (0..cells).filter(|&cell| rungs[cell] != none).min_by_key(|&cell| support(cell)).unwrap();
                rungs[least] = none;
            }
        },
    );
    (rungs, kept.into_iter().map(AtomicBool::into_inner).collect())
}
