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
}

impl PagedKvCache {
    /// Create a new cache with a given number of pages.
    pub fn new(num_pages: usize, page_size: usize) -> Self {
        Self {
            pages: vec![None; num_pages],
            page_size,
        }
    }

    /// Allocate a free page.
    pub fn alloc(&mut self) -> Option<usize> {
        if let Some(idx) = self.pages.iter().position(|p| p.is_none()) {
            self.pages[idx] = Some(CachePage {
                tokens: Vec::with_capacity(self.page_size),
            });
            Some(idx)
        } else {
            None
        }
    }

    /// Free a page.
    pub fn free(&mut self, idx: usize) {
        self.pages[idx] = None;
    }
}
