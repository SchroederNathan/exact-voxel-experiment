//! Sub-allocated GPU geometry arenas for zero-churn voxel chunk rendering.
//! Hundreds of greedy-meshed 16³ sections pack into a handful of 4 MiB buffers,
//! minimizing vertex/index bind calls across Metal, Vulkan, and WebGPU.

use exact_game_render::HookGpu;
use exact_gpu::wgpu;
use std::ops::Range;

const ARENA_BYTES: u64 = 8 * 1024 * 1024;

struct FreeRanges {
    ranges: Vec<Range<u64>>,
}

impl FreeRanges {
    fn new(size: u64) -> Self {
        Self {
            ranges: std::iter::once(0..size).collect(),
        }
    }

    fn allocate(&mut self, size: u64, alignment: u64) -> Option<Range<u64>> {
        for (i, free) in self.ranges.iter().enumerate() {
            let start = free.start.div_ceil(alignment) * alignment;
            let end = start + size;
            if end > free.end {
                continue;
            }
            let free = free.clone();
            match (free.start < start, end < free.end) {
                (true, true) => {
                    self.ranges[i].end = start;
                    self.ranges.insert(i + 1, end..free.end);
                }
                (true, false) => self.ranges[i].end = start,
                (false, true) => self.ranges[i].start = end,
                (false, false) => {
                    self.ranges.remove(i);
                }
            }
            return Some(start..end);
        }
        None
    }

    fn free(&mut self, mut range: Range<u64>) {
        let mut idx = self.ranges.partition_point(|r| r.start < range.start);
        if idx > 0 && self.ranges[idx - 1].end == range.start {
            idx -= 1;
            range.start = self.ranges.remove(idx).start;
        }
        if idx < self.ranges.len() && self.ranges[idx].start == range.end {
            range.end = self.ranges.remove(idx).end;
        }
        self.ranges.insert(idx, range);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DrawSpan {
    pub count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
}

impl DrawSpan {
    #[inline]
    pub fn issue(self, pass: &mut wgpu::RenderPass<'_>) {
        pass.draw_indexed(
            self.first_index..self.first_index + self.count,
            self.base_vertex,
            0..1,
        );
    }
}

pub struct Allocation {
    pub arena: usize,
    range: Range<u64>,
    pub draw: DrawSpan,
}

pub struct Arena {
    pub buffer: wgpu::Buffer,
    free: FreeRanges,
    pub visible: Vec<DrawSpan>,
}

#[derive(Default)]
pub struct Arenas {
    pub list: Vec<Arena>,
}

impl Arenas {
    /// Upload interleaved vertex bytes followed by u32 index bytes into a shared arena.
    /// `stride` must be a multiple of 4 (16 for VoxelVertex, 24 for WaterVertex).
    pub fn upload(
        &mut self,
        gpu: &HookGpu<'_>,
        label: &'static str,
        vertex_bytes: &[u8],
        index_bytes: &[u8],
        stride: u64,
        index_count: u32,
    ) -> Option<(Allocation, u64)> {
        if vertex_bytes.is_empty() || index_bytes.is_empty() || index_count == 0 {
            return None;
        }
        let v_len = vertex_bytes.len() as u64;
        let i_len = index_bytes.len() as u64;
        let total = v_len + i_len;
        if total > ARENA_BYTES {
            return None;
        }
        let align = stride.max(4);
        let (arena_idx, range) = self
            .list
            .iter_mut()
            .enumerate()
            .find_map(|(idx, arena)| arena.free.allocate(total, align).map(|r| (idx, r)))
            .unwrap_or_else(|| {
                let idx = self.list.len();
                let mut free = FreeRanges::new(ARENA_BYTES);
                let r = free.allocate(total, align).unwrap();
                let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: ARENA_BYTES,
                    usage: wgpu::BufferUsages::VERTEX
                        | wgpu::BufferUsages::INDEX
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.list.push(Arena {
                    buffer,
                    free,
                    visible: Vec::with_capacity(64),
                });
                (idx, r)
            });

        let buffer = &self.list[arena_idx].buffer;
        gpu.queue.write_buffer(buffer, range.start, vertex_bytes);
        gpu.queue
            .write_buffer(buffer, range.start + v_len, index_bytes);

        let draw = DrawSpan {
            count: index_count,
            first_index: ((range.start + v_len) / 4) as u32,
            base_vertex: (range.start / stride) as i32,
        };
        Some((
            Allocation {
                arena: arena_idx,
                range,
                draw,
            },
            total,
        ))
    }

    pub fn free(&mut self, alloc: Allocation) {
        if let Some(arena) = self.list.get_mut(alloc.arena) {
            arena.free.free(alloc.range);
        }
    }

    pub fn clear(&mut self) {
        self.list.clear();
    }
}
