//! Paged KV cache allocator.

/// Fixed-size page in the KV cache.
#[derive(Clone)]
pub struct CachePage {
    /// Token identifiers assigned to this cache page.
    pub tokens: Vec<u32>,
}

/// KV cache manager.
pub struct PagedKvCache {
    pages: Vec<Option<CachePage>>,
    page_size: usize,
    used_pages: usize,
}

impl PagedKvCache {
    /// Create a new cache with a given number of pages.
    pub fn new(num_pages: usize, page_size: usize) -> Self {
        Self {
            pages: vec![None; num_pages],
            page_size,
            used_pages: 0,
        }
    }

    /// Allocate a free page.
    pub fn alloc(&mut self) -> Option<usize> {
        if let Some(idx) = self.pages.iter().position(|p| p.is_none()) {
            self.pages[idx] = Some(CachePage {
                tokens: Vec::with_capacity(self.page_size),
            });
            self.used_pages += 1;
            Some(idx)
        } else {
            None
        }
    }

    /// Allocate `count` free pages atomically.
    ///
    /// Returns `None` without changing the cache when fewer than `count`
    /// pages are available.
    pub fn alloc_many(&mut self, count: usize) -> Option<Vec<usize>> {
        let indices: Vec<_> = self
            .pages
            .iter()
            .enumerate()
            .filter_map(|(idx, page)| page.is_none().then_some(idx))
            .take(count)
            .collect();
        if indices.len() != count {
            return None;
        }
        for &idx in &indices {
            self.pages[idx] = Some(CachePage {
                tokens: Vec::with_capacity(self.page_size),
            });
        }
        self.used_pages += count;
        Some(indices)
    }

    /// Free a page.
    pub fn free(&mut self, idx: usize) {
        if self.pages[idx].take().is_some() {
            self.used_pages -= 1;
        }
    }

    /// Number of currently allocated pages.
    pub fn used_pages(&self) -> usize {
        self.used_pages
    }

    /// Number of pages currently available for atomic allocation.
    pub fn free_pages(&self) -> usize {
        self.pages.len() - self.used_pages
    }

    /// Total number of pages managed by this allocator.
    pub fn total_pages(&self) -> usize {
        self.pages.len()
    }
}

#[cfg(test)]
mod tests {
    use super::PagedKvCache;

    #[test]
    fn alloc_many_is_atomic_when_capacity_is_insufficient() {
        let mut cache = PagedKvCache::new(2, 16);

        assert!(cache.alloc_many(3).is_none());
        assert_eq!(cache.alloc_many(2), Some(vec![0, 1]));
        assert!(cache.alloc().is_none());
        assert_eq!(cache.used_pages(), 2);
        assert_eq!(cache.free_pages(), 0);
        assert_eq!(cache.total_pages(), 2);

        cache.free(0);
        assert_eq!(cache.used_pages(), 1);
        assert_eq!(cache.free_pages(), 1);
        cache.free(0);
        assert_eq!(cache.used_pages(), 1);
        assert_eq!(cache.alloc(), Some(0));
        assert_eq!(cache.used_pages(), 2);
    }
}
