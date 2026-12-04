
pub(super) const IDLE_MS: u64 = 5_000;

pub(super) const FREED_AT_ONCE: usize = 8;

pub(super) struct Stock<T> {
    kept: std::collections::BTreeMap<u64, Vec<(T, u64)>>,
    count: u64,
    bytes: u64,
}

impl<T> Stock<T> {
    pub(super) const fn new() -> Self {
        Stock { kept: std::collections::BTreeMap::new(), count: 0, bytes: 0 }
    }

    pub(super) fn take(&mut self, least: u64, most: u64) -> Option<(T, u64)> {
        if least > most {
            return None;
        }
        let (&size, things) = self.kept.range_mut(least..=most).find(|(_, things)| !things.is_empty())?;
        let (thing, _) = things.pop()?;
        self.count -= 1;
        self.bytes -= size;
        Some((thing, size))
    }

    pub(super) fn give(&mut self, thing: T, size: u64, now: u64) {
        self.kept.entry(size).or_default().push((thing, now));
        self.count += 1;
        self.bytes += size;
    }

    pub(super) fn stale(&mut self, now: u64, idle: u64, most: usize) -> Vec<T> {
        let mut out = Vec::new();
        for (&size, things) in &mut self.kept {
            let n = things
                .iter()
                .take(most - out.len())
                .take_while(|(_, given)| now.saturating_sub(*given) >= idle)
                .count();
            self.count -= n as u64;
            self.bytes -= size * n as u64;
            out.extend(things.drain(..n).map(|(thing, _)| thing));
            if out.len() == most {
                break;
            }
        }
        self.kept.retain(|_, things| !things.is_empty());
        out
    }

    pub(super) fn held(&self) -> (u64, u64) {
        (self.count, self.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::Stock;

    #[test]
    fn things_come_back_by_size() {
        let mut stock: Stock<u32> = Stock::new();
        assert_eq!(stock.take(1, u64::MAX), None);
        stock.give(1, 256, 0);
        stock.give(2, 65_536, 0);
        stock.give(3, 65_536, 1);
        stock.give(4, 131_072, 1);
        assert_eq!(stock.held(), (4, 256 + 2 * 65_536 + 131_072));
        assert_eq!(stock.take(256, 256), Some((1, 256)));
        assert_eq!(stock.take(256, 256), None);
        assert_eq!(stock.take(65_536, 131_072), Some((3, 65_536)));
        assert_eq!(stock.take(65_536, 65_536), Some((2, 65_536)));
        assert_eq!(stock.take(65_536, 65_536), None);
        assert_eq!(stock.take(100_000, 90_000), None, "an empty range of sizes");
        assert_eq!(stock.take(65_536, 131_072), Some((4, 131_072)));
        assert_eq!(stock.held(), (0, 0));
        assert_eq!(stock.take(0, u64::MAX), None);
    }

    #[test]
    fn idle_things_leave_oldest_first() {
        let mut stock: Stock<u32> = Stock::new();
        for i in 0..5 {
            stock.give(i, 65_536, u64::from(i) * 10);
        }
        stock.give(9, 256, 0);
        assert_eq!(stock.stale(1_020, 1_000, 2), vec![9, 0], "no more than asked at one go");
        assert_eq!(stock.stale(1_020, 1_000, 8), vec![1, 2]);
        assert_eq!(stock.stale(1_020, 1_000, 8), Vec::<u32>::new());
        assert_eq!(stock.held(), (2, 2 * 65_536));
        assert_eq!(stock.take(65_536, 65_536), Some((4, 65_536)));
        stock.give(4, 65_536, 2_000);
        assert_eq!(stock.stale(2_500, 1_000, 8), vec![3]);
        assert_eq!(stock.stale(3_000, 1_000, 8), vec![4]);
        assert_eq!(stock.held(), (0, 0));
        stock.give(7, 256, 5_000);
        assert_eq!(stock.stale(4_000, 1_000, 8), Vec::<u32>::new());
    }
}
