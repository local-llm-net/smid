//! Paged KV cache allocator.

/// Fixed-size page in the KV cache.
#[derive(Clone)]
pub struct CachePage {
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
        self.pages.iter().position(|p| p.is_none())
    }

    /// Free a page.
    pub fn free(&mut self, idx: usize) {
        self.pages[idx] = None;
    }
}
