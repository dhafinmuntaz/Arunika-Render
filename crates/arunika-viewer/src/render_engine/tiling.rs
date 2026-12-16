//! Tiled Frustum Rendering math (Phase 2 - fully active).
//!
//! Splits high-resolution output (e.g. 4K / 4K Ultra 7680x4320)
//! into small uniformly-sized tiles (<= 1152x1152) so that
//! the GPU camera only needs ONE small permanent target (~48 MB
//! VRAM), preventing OOM on the RTX 3050 4 GB without lowering
//! shadow quality and without needing "Viewport Parking".

use bevy::prelude::{Mat4, Vec2, Vec3};

/// Maximum content size of one tile (px) before padding.
pub const DEFAULT_TILE_CORE: u32 = 1024;
/// Edge padding (px) per side so screen-space effects (Bloom/SSR/SSAO)
/// do not leave seam lines between tiles.
pub const DEFAULT_TILE_PADDING: u32 = 64;

/// Compute the GPU target dimensions required for output `full_size`.
/// Always <= 1152x1152 for any resolution (including 4K Ultra).
pub fn tiled_capture_size_for(full_size: [u32; 2]) -> [u32; 2] {
    TileGrid::new(
        full_size[0],
        full_size[1],
        DEFAULT_TILE_CORE,
        DEFAULT_TILE_PADDING,
    )
    .max_capture_size()
}

/// One render tile with its destination coordinates & padding area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderTile {
    pub index: usize,
    pub col: u32,
    pub row: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    pub pad_x: u32,
    pub pad_y: u32,
    pub pad_w: u32,
    pub pad_h: u32,
    pub crop_x: u32,
    pub crop_y: u32,
}

/// Complete tile grid for one output size.
/// All tiles in one grid have `pad_w == cap_w` and `pad_h == cap_h`
/// so a single GPU texture is reused without reallocation between tiles.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct TileGrid {
    pub full_w: u32,
    pub full_h: u32,
    pub max_tile_size: u32,
    pub padding: u32,
    pub cols: u32,
    pub rows: u32,
    pub cap_w: u32,
    pub cap_h: u32,
    pub tiles: Vec<RenderTile>,
}

impl TileGrid {
    pub fn new(full_w: u32, full_h: u32, max_tile_size: u32, padding: u32) -> Self {
        let full_w = full_w.max(1);
        let full_h = full_h.max(1);
        let max_tile_size = max_tile_size.max(64);
        let cap_limit = max_tile_size.saturating_add(padding.saturating_mul(2));

        let (cols, cap_w) = if full_w <= cap_limit {
            (1, full_w)
        } else {
            (full_w.div_ceil(max_tile_size), cap_limit)
        };
        let (rows, cap_h) = if full_h <= cap_limit {
            (1, full_h)
        } else {
            (full_h.div_ceil(max_tile_size), cap_limit)
        };

        let mut tiles = Vec::with_capacity((cols * rows) as usize);
        let mut index = 0usize;
        for row in 0..rows {
            let dst_y = row * full_h / rows;
            let dst_y1 = (row + 1) * full_h / rows;
            let dst_h = dst_y1 - dst_y;
            let pad_y = if rows == 1 {
                0
            } else {
                dst_y.saturating_sub(padding).min(full_h - cap_h)
            };
            let crop_y = dst_y - pad_y;

            for col in 0..cols {
                let dst_x = col * full_w / cols;
                let dst_x1 = (col + 1) * full_w / cols;
                let dst_w = dst_x1 - dst_x;
                let pad_x = if cols == 1 {
                    0
                } else {
                    dst_x.saturating_sub(padding).min(full_w - cap_w)
                };
                let crop_x = dst_x - pad_x;

                tiles.push(RenderTile {
                    index,
                    col,
                    row,
                    dst_x,
                    dst_y,
                    dst_w,
                    dst_h,
                    pad_x,
                    pad_y,
                    pad_w: cap_w,
                    pad_h: cap_h,
                    crop_x,
                    crop_y,
                });
                index += 1;
            }
        }
        Self {
            full_w,
            full_h,
            max_tile_size,
            padding: if cols == 1 && rows == 1 { 0 } else { padding },
            cols,
            rows,
            cap_w,
            cap_h,
            tiles,
        }
    }

    pub fn max_capture_size(&self) -> [u32; 2] {
        [self.cap_w, self.cap_h]
    }
}

/// NDC transform matrix (post-projection) mapping the sub-region
/// `tile` (with padding) of the full `full_w x full_h` image onto the whole
/// NDC space [-1, +1] x [-1, +1], plus the sub-pixel offset `jitter_px`.
pub fn tile_ndc_matrix(full_w: u32, full_h: u32, tile: &RenderTile, jitter_px: Vec2) -> Mat4 {
    let fw = full_w.max(1) as f32;
    let fh = full_h.max(1) as f32;
    let left = 2.0 * (tile.pad_x as f32) / fw - 1.0;
    let right = 2.0 * ((tile.pad_x + tile.pad_w) as f32) / fw - 1.0;
    let top = 1.0 - 2.0 * (tile.pad_y as f32) / fh;
    let bottom = 1.0 - 2.0 * ((tile.pad_y + tile.pad_h) as f32) / fh;

    let sx = 2.0 / (right - left).max(1e-6);
    let sy = 2.0 / (top - bottom).max(1e-6);
    let tx = -(right + left) / (right - left).max(1e-6);
    let ty = -(top + bottom) / (top - bottom).max(1e-6);

    let jx = 2.0 * jitter_px.x / tile.pad_w.max(1) as f32;
    let jy = 2.0 * jitter_px.y / tile.pad_h.max(1) as f32;

    Mat4::from_translation(Vec3::new(tx + jx, ty + jy, 0.0))
        * Mat4::from_scale(Vec3::new(sx, sy, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::prelude::Vec4;

    #[test]
    fn single_tile_produces_identity_matrix() {
        let grid = TileGrid::new(800, 600, 1024, 64);
        assert_eq!(grid.tiles.len(), 1);
        let m = tile_ndc_matrix(800, 600, &grid.tiles[0], Vec2::ZERO);
        assert!(m.abs_diff_eq(Mat4::IDENTITY, 1e-6));
    }

    #[test]
    fn grid_covers_4k_exact_once_with_small_gpu_target() {
        let grid = TileGrid::new(3840, 2160, 1024, 64);
        assert_eq!((grid.cols, grid.rows), (4, 3));
        assert_eq!(grid.tiles.len(), 12);
        let max_cap = grid.max_capture_size();
        assert_eq!(max_cap, [1152, 1152]);
        let total_px: u64 = grid
            .tiles
            .iter()
            .map(|t| t.dst_w as u64 * t.dst_h as u64)
            .sum();
        assert_eq!(total_px, 3840u64 * 2160u64);
        for t in &grid.tiles {
            assert_eq!((t.pad_w, t.pad_h), (1152, 1152), "all tiles uniform");
            assert!(t.pad_x + t.pad_w <= 3840);
            assert!(t.pad_y + t.pad_h <= 2160);
            assert!(t.crop_x + t.dst_w <= t.pad_w);
            assert!(t.crop_y + t.dst_h <= t.pad_h);
        }
    }

    #[test]
    fn grid_handles_1080p_and_vertical_916_efficiently() {
        let g1080 = TileGrid::new(1920, 1080, 1024, 64);
        assert_eq!((g1080.cols, g1080.rows), (2, 1));
        assert_eq!(g1080.max_capture_size(), [1152, 1080]);

        let g916 = TileGrid::new(1080, 1920, 1024, 64);
        assert_eq!((g916.cols, g916.rows), (1, 2));
        assert_eq!(g916.max_capture_size(), [1080, 1152]);

        let g8k = TileGrid::new(7680, 4320, 1024, 64);
        assert_eq!(g8k.max_capture_size(), [1152, 1152]);
        let px: u64 = g8k.tiles.iter().map(|t| t.dst_w as u64 * t.dst_h as u64).sum();
        assert_eq!(px, 7680u64 * 4320u64);
    }

    #[test]
    fn off_center_matrix_maps_tile_corners_to_full_ndc() {
        let grid = TileGrid::new(2000, 2000, 1000, 0);
        let br = grid
            .tiles
            .iter()
            .find(|t| t.col == 1 && t.row == 1)
            .expect("bottom-right tile exists");
        let m = tile_ndc_matrix(2000, 2000, br, Vec2::ZERO);
        let tl = m * Vec4::new(0.0, 0.0, 0.5, 1.0);
        assert!((tl.x + 1.0).abs() < 1e-5 && (tl.y - 1.0).abs() < 1e-5, "{tl:?}");
        let br_pt = m * Vec4::new(1.0, -1.0, 0.5, 1.0);
        assert!((br_pt.x - 1.0).abs() < 1e-5 && (br_pt.y + 1.0).abs() < 1e-5, "{br_pt:?}");
        assert!((tl.z - 0.5).abs() < 1e-6);
    }
}