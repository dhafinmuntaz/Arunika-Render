//! Render video: camera pose per frame + ffmpeg command.
//! All functions here are pure (no GPU) so they can be tested;
//! frame capture lives in `sync_video_job` (main.rs) via
//! an offscreen camera + `Screenshot::image`, and encoding runs on
//! a background thread (ffmpeg) or the frame PNG + `encode.bat` fallback
//! if ffmpeg is not found.

use crate::arunika_ui::{tour_camera_between, TourWaypoint};

/// Video resolutions offered (720p default — 24 fps capture
/// at 1080p is much slower).
pub const VIDEO_RESOLUTIONS: [[u32; 2]; 2] = [[1280, 720], [1920, 1080]];

/// Camera pose of a single video frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoPose {
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_h_deg: f32,
}

/// Camera eye position from an orbit pose (inverse of `OrbitState::dir`).
pub fn video_eye(pose: &VideoPose) -> [f32; 3] {
    let dir = [
        pose.pitch.cos() * pose.yaw.sin(),
        pose.pitch.sin(),
        pose.pitch.cos() * pose.yaw.cos(),
    ];
    [
        pose.target[0] + pose.distance * dir[0],
        pose.target[1] + pose.distance * dir[1],
        pose.target[2] + pose.distance * dir[2],
    ]
}

/// Tour duration (seconds) from waypoints + duration per leg.
pub fn video_tour_duration(waypoints: &[TourWaypoint], leg_seconds: f32) -> f32 {
    if waypoints.len() < 2 {
        0.0
    } else {
        (waypoints.len() - 1) as f32 * leg_seconds.max(0.5)
    }
}

/// Number of video frames for a duration + fps.
pub fn video_total_frames(duration_secs: f32, fps: u32) -> usize {
    ((duration_secs.max(0.0) * fps.max(1) as f32).round() as usize).max(1)
}

/// Camera pose of frame `frame` (0-based) out of `total` frames.
/// Tour (≥2 waypoints): interpolate along the full tour; otherwise,
/// a 360° orbit from the starting pose (yaw + 2π·t, target/pitch/distance/FOV
/// unchanged). `t = frame / total` — the last frame does not repeat
/// the first frame (the orbit video stops 1 frame short of a full turn).
pub fn video_frame_pose(
    frame: usize,
    total: usize,
    start: &VideoPose,
    waypoints: &[TourWaypoint],
    leg_seconds: f32,
) -> VideoPose {
    let total = total.max(1);
    let t = if waypoints.len() >= 2 {
        if total <= 1 {
            1.0
        } else {
            frame.min(total - 1) as f32 / (total - 1) as f32
        }
    } else {
        (frame.min(total - 1) as f32) / total as f32
    };
    if waypoints.len() >= 2 {
        let leg = leg_seconds.max(0.5);
        let total_dur = video_tour_duration(waypoints, leg);
        let time = t * total_dur;
        let leg_idx = ((time / leg).floor() as usize).min(waypoints.len() - 2);
        let local_t = ((time - leg_idx as f32 * leg) / leg).clamp(0.0, 1.0);
        let (target, yaw, pitch, distance, fov) =
            tour_camera_between(&waypoints[leg_idx], &waypoints[leg_idx + 1], local_t);
        VideoPose { target, yaw, pitch, distance, fov_h_deg: fov }
    } else {
        VideoPose {
            target: start.target,
            yaw: start.yaw + 2.0 * std::f32::consts::PI * t,
            pitch: start.pitch,
            distance: start.distance,
            fov_h_deg: start.fov_h_deg,
        }
    }
}

/// File name of a single frame in the video working folder.
pub fn video_frame_path(dir: &std::path::Path, frame: usize) -> std::path::PathBuf {
    dir.join(format!("frame_{frame:04}.png"))
}

/// ffmpeg command to assemble PNG frames into MP4 (H.264,
/// yuv420p so it plays anywhere). Split out as a
/// builder so its arguments can be tested without running ffmpeg.
pub fn ffmpeg_command(
    frames_dir: &std::path::Path,
    fps: u32,
    out: &std::path::Path,
) -> std::process::Command {
    let mut cmd = std::process::Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-framerate",
        &fps.to_string(),
        "-i",
        &frames_dir.join("frame_%04d.png").to_string_lossy(),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        &out.to_string_lossy(),
    ]);
    cmd
}

/// Whether ffmpeg is on PATH (used to decide the fallback
/// frame PNG + `encode.bat`).
pub fn ffmpeg_available() -> bool {
    std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wp(name: &str, target_x: f32, yaw: f32) -> TourWaypoint {
        TourWaypoint {
            name: name.to_string(),
            target: [target_x, 0.0, 0.0],
            yaw,
            pitch: 0.2,
            distance: 10.0,
            fov_h_deg: 60.0,
        }
    }

    #[test]
    fn video_eye_matches_orbit_dir() {
        // yaw 0, pitch 0: camera at +Z from the target.
        let pose = VideoPose { target: [1.0, 2.0, 3.0], yaw: 0.0, pitch: 0.0, distance: 10.0, fov_h_deg: 60.0 };
        let eye = video_eye(&pose);
        assert!((eye[0] - 1.0).abs() < 1e-5);
        assert!((eye[1] - 2.0).abs() < 1e-5);
        assert!((eye[2] - 13.0).abs() < 1e-5);
    }

    #[test]
    fn video_frame_pose_tour_midpoint_and_end() {
        let wps = [wp("A", 0.0, 0.0), wp("B", 10.0, std::f32::consts::FRAC_PI_2)];
        let start = VideoPose { target: [0.0, 0.0, 0.0], yaw: 0.0, pitch: 0.2, distance: 10.0, fov_h_deg: 60.0 };
        // Total 49 frames: frame 24 = exact midpoint (t=0.5), frame 48 = exact end B (t=1.0).
        let mid = video_frame_pose(24, 49, &start, &wps, 2.0);
        assert!((mid.target[0] - 5.0).abs() < 1e-4, "tour midpoint: x=5, got {}", mid.target[0]);
        assert!((mid.yaw - std::f32::consts::FRAC_PI_4).abs() < 1e-4, "tour midpoint: yaw 45°");
        let last = video_frame_pose(48, 49, &start, &wps, 2.0);
        assert!((last.target[0] - 10.0).abs() < 1e-4, "tour end reaches B exactly, got {}", last.target[0]);
    }

    #[test]
    fn video_frame_pose_orbit_full_circle() {
        let start = VideoPose { target: [0.0, 0.0, 0.0], yaw: 0.0, pitch: 0.2, distance: 10.0, fov_h_deg: 60.0 };
        let total = 48;
        let quarter = video_frame_pose(12, total, &start, &[], 3.0);
        assert!((quarter.yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-4, "quarter turn: yaw 90°");
        let last = video_frame_pose(47, total, &start, &[], 3.0);
        // Last frame is 1/48 short of a full turn (does not repeat the start).
        assert!((last.yaw - 2.0 * std::f32::consts::PI * 47.0 / 48.0).abs() < 1e-4, "orbit end at 47/48 turns");
    }

    #[test]
    fn ffmpeg_command_args() {
        let cmd = ffmpeg_command(std::path::Path::new("/tmp/v"), 24, std::path::Path::new("/tmp/v.mp4"));
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().to_string())
            .collect();
        assert_eq!(args[0], "-y");
        assert_eq!(args[2], "24");
        assert!(args[4].ends_with("frame_%04d.png"));
        assert_eq!(args[args.len() - 1], "/tmp/v.mp4");
    }
}
