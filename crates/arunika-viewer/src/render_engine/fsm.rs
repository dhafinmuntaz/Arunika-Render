//! Centralised Finite State Machine (FSM) for the lifecycle of one render job.
//!
//! Unifies the progress & status contract for both render engines
//! (Option C — Dual Engine):
//! - `RealtimeTiled`: Bevy Tiled Raster (fast, video, panorama)
//! - `StudioPathTrace`: Progressive CPU/GPU Path Tracer (real GI)

use std::path::PathBuf;

/// Render engine choice (Option C — Dual Engine).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[allow(dead_code)]
pub enum RenderEngineKind {
    #[default]
    RealtimeTiled,
    StudioPathTrace,
}

#[allow(dead_code)]
impl RenderEngineKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::RealtimeTiled => "Realtime (Tiled)",
            Self::StudioPathTrace => "Studio (Path Trace)",
        }
    }
}

/// Explicit state of the active render job.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
#[allow(dead_code)]
pub enum RenderFsmState {
    #[default]
    Idle,
    Preparing,
    Rendering {
        tile: u32,
        total_tiles: u32,
        pass: u32,
        total_passes: u32,
    },
    Denoising,
    PostProcessing,
    Writing,
    Completed {
        output: PathBuf,
    },
    Cancelled,
    Failed {
        reason: String,
    },
}

/// State machine for controlling a single render job deterministically.
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub struct RenderJobFsm {
    pub state: RenderFsmState,
    pub engine: RenderEngineKind,
    pub started_at: f32,
    pub cancel_requested: bool,
}

#[allow(dead_code)]
impl RenderJobFsm {
    pub fn begin(&mut self, engine: RenderEngineKind, now_secs: f32) {
        self.engine = engine;
        self.started_at = now_secs;
        self.cancel_requested = false;
        self.state = RenderFsmState::Preparing;
    }

    pub fn set_rendering(&mut self, tile: u32, total_tiles: u32, pass: u32, total_passes: u32) {
        if self.cancel_requested {
            self.state = RenderFsmState::Cancelled;
            return;
        }
        self.state = RenderFsmState::Rendering {
            tile,
            total_tiles: total_tiles.max(1),
            pass,
            total_passes: total_passes.max(1),
        };
    }

    pub fn enter_denoise(&mut self) {
        self.state = if self.cancel_requested {
            RenderFsmState::Cancelled
        } else {
            RenderFsmState::Denoising
        };
    }

    pub fn enter_post(&mut self) {
        self.state = if self.cancel_requested {
            RenderFsmState::Cancelled
        } else {
            RenderFsmState::PostProcessing
        };
    }

    pub fn enter_write(&mut self) {
        self.state = if self.cancel_requested {
            RenderFsmState::Cancelled
        } else {
            RenderFsmState::Writing
        };
    }

    pub fn complete(&mut self, output: PathBuf) {
        self.state = RenderFsmState::Completed { output };
        self.cancel_requested = false;
    }

    pub fn fail(&mut self, reason: impl Into<String>) {
        self.state = RenderFsmState::Failed {
            reason: reason.into(),
        };
        self.cancel_requested = false;
    }

    pub fn cancel(&mut self) {
        self.cancel_requested = true;
        self.state = RenderFsmState::Cancelled;
    }

    pub fn reset(&mut self) {
        self.state = RenderFsmState::Idle;
        self.cancel_requested = false;
    }

    pub fn is_active(&self) -> bool {
        matches!(
            self.state,
            RenderFsmState::Preparing
                | RenderFsmState::Rendering { .. }
                | RenderFsmState::Denoising
                | RenderFsmState::PostProcessing
                | RenderFsmState::Writing
        )
    }

    pub fn progress(&self) -> f32 {
        match &self.state {
            RenderFsmState::Idle | RenderFsmState::Cancelled | RenderFsmState::Failed { .. } => 0.0,
            RenderFsmState::Preparing => 0.05,
            RenderFsmState::Rendering {
                tile,
                total_tiles,
                pass,
                total_passes,
            } => {
                let total_units = (*total_tiles as f32 * *total_passes as f32).max(1.0);
                let done_units = (*pass as f32 * *total_tiles as f32 + *tile as f32)
                    .clamp(0.0, total_units);
                0.05 + 0.80 * (done_units / total_units)
            }
            RenderFsmState::Denoising => 0.90,
            RenderFsmState::PostProcessing => 0.95,
            RenderFsmState::Writing => 0.98,
            RenderFsmState::Completed { .. } => 1.0,
        }
    }

    pub fn phase_label(&self) -> String {
        match &self.state {
            RenderFsmState::Idle => "Idle".to_string(),
            RenderFsmState::Preparing => format!("Preparing {}…", self.engine.label()),
            RenderFsmState::Rendering {
                tile,
                total_tiles,
                pass,
                total_passes,
            } => match self.engine {
                RenderEngineKind::RealtimeTiled => {
                    if *total_tiles > 1 {
                        format!(
                            "Rendering tile {}/{} (pass {}/{})…",
                            tile + 1,
                            total_tiles,
                            pass + 1,
                            total_passes
                        )
                    } else {
                        format!("Rendering pass {}/{}…", pass + 1, total_passes)
                    }
                }
                RenderEngineKind::StudioPathTrace => {
                    format!("Path tracing {}/{} SPP…", pass + 1, total_passes)
                }
            },
            RenderFsmState::Denoising => "Denoising (OIDN)…".to_string(),
            RenderFsmState::PostProcessing => "Applying post-processing…".to_string(),
            RenderFsmState::Writing => "Saving image…".to_string(),
            RenderFsmState::Completed { .. } => "Done".to_string(),
            RenderFsmState::Cancelled => "Cancelled".to_string(),
            RenderFsmState::Failed { reason } => format!("Failed: {reason}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsm_progress_is_monotonic_through_happy_path() {
        let mut fsm = RenderJobFsm::default();
        assert!(!fsm.is_active());
        fsm.begin(RenderEngineKind::RealtimeTiled, 1.0);
        assert!(fsm.is_active());
        let mut prev = fsm.progress();
        for pass in 0..2 {
            for tile in 0..4 {
                fsm.set_rendering(tile, 4, pass, 2);
                let p = fsm.progress();
                assert!(p >= prev, "progress went backward: {p} < {prev}");
                prev = p;
            }
        }
        fsm.enter_denoise();
        assert!(fsm.progress() > prev);
        prev = fsm.progress();
        fsm.enter_post();
        assert!(fsm.progress() > prev);
        prev = fsm.progress();
        fsm.enter_write();
        assert!(fsm.progress() > prev);
        fsm.complete(PathBuf::from("out.png"));
        assert_eq!(fsm.progress(), 1.0);
        assert!(!fsm.is_active());
    }

    #[test]
    fn fsm_cancel_blocks_further_transitions() {
        let mut fsm = RenderJobFsm::default();
        fsm.begin(RenderEngineKind::StudioPathTrace, 2.0);
        fsm.cancel();
        assert_eq!(fsm.state, RenderFsmState::Cancelled);
        assert!(!fsm.is_active());
        fsm.enter_denoise();
        assert_eq!(fsm.state, RenderFsmState::Cancelled);
    }
}