//! Native Rust/C LiveSync bridge DLL loaded in-process by SketchUp via Ruby `Fiddle`.

mod extractor;
mod su_api;

use extractor::{BridgeSession, FullSyncStream};
use su_api::TexScale;
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, OnceLock};

const ABI_VERSION: u32 = 1;

static LAST_ERROR: OnceLock<Mutex<String>> = OnceLock::new();

fn last_error_lock() -> &'static Mutex<String> {
    LAST_ERROR.get_or_init(|| Mutex::new(String::new()))
}

fn set_last_error(msg: impl Into<String>) {
    if let Ok(mut guard) = last_error_lock().lock() {
        *guard = msg.into();
    }
}

fn clear_last_error() {
    set_last_error(String::new());
}

unsafe fn str_from_raw(ptr: *const u8, len: usize) -> String {
    if ptr.is_null() || len == 0 {
        return String::new();
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    String::from_utf8_lossy(slice).into_owned()
}

unsafe fn write_out_buf(data: Vec<u8>, out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    if out_ptr.is_null() || out_len.is_null() {
        set_last_error("Null output pointer");
        return -1;
    }
    let len = data.len();
    if len == 0 {
        *out_ptr = std::ptr::null_mut();
        *out_len = 0;
        return 0;
    }
    let mut boxed = data.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);
    *out_ptr = ptr;
    *out_len = len;
    0
}

#[no_mangle]
pub extern "C" fn arunika_bridge_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn arunika_bridge_is_available() -> i32 {
    match catch_unwind(su_api::get_api) {
        Ok(Ok(_)) => 1,
        Ok(Err(e)) => {
            set_last_error(e);
            0
        }
        Err(_) => {
            set_last_error("Panic while probing SketchUp C API exports");
            0
        }
    }
}

/// Returns the last error UTF-8 bytes (`*out_ptr`, `*out_len`). Free with `arunika_bridge_free_buf`.
#[no_mangle]
pub unsafe extern "C" fn arunika_bridge_last_error(
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let msg = last_error_lock()
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    write_out_buf(msg.into_bytes(), out_ptr, out_len)
}

#[no_mangle]
pub unsafe extern "C" fn arunika_bridge_free_buf(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let slice = std::slice::from_raw_parts_mut(ptr, len);
        drop(Box::from_raw(slice as *mut [u8]));
    }
}

#[no_mangle]
pub extern "C" fn arunika_bridge_session_new() -> *mut c_void {
    clear_last_error();
    match catch_unwind(BridgeSession::new_active) {
        Ok(Ok(session)) => Box::into_raw(Box::new(session)) as *mut c_void,
        Ok(Err(e)) => {
            set_last_error(e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("Panic in arunika_bridge_session_new");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn arunika_bridge_session_free(session: *mut c_void) {
    if !session.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(session as *mut BridgeSession));
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn arunika_bridge_extract_definition(
    session: *mut c_void,
    def_id: i32,
    dkey_ptr: *const u8,
    dkey_len: usize,
    rev: u64,
    has_inh_tex: i32,
    inh_s_scale: f64,
    inh_t_scale: f64,
    edit_inv_ptr: *const f64,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if session.is_null() {
        set_last_error("Null session pointer");
        return -1;
    }
    clear_last_error();
    let sess = &mut *(session as *mut BridgeSession);
    let dkey = str_from_raw(dkey_ptr, dkey_len);
    let inh_tex = if has_inh_tex != 0 && inh_s_scale.abs() > 1.0e-12 && inh_t_scale.abs() > 1.0e-12
    {
        Some(TexScale {
            s_scale: inh_s_scale,
            t_scale: inh_t_scale,
            width_in: 1.0 / inh_s_scale,
            height_in: 1.0 / inh_t_scale,
        })
    } else {
        None
    };
    let edit_inv = if edit_inv_ptr.is_null() {
        None
    } else {
        let slice = std::slice::from_raw_parts(edit_inv_ptr, 16);
        let mut arr = [0.0f64; 16];
        arr.copy_from_slice(slice);
        Some(arr)
    };
    match catch_unwind(AssertUnwindSafe(|| {
        sess.extract_definition_wire(def_id, &dkey, rev, inh_tex, edit_inv)
    })) {
        Ok(Ok(bytes)) => write_out_buf(bytes, out_ptr, out_len),
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("Panic in arunika_bridge_extract_definition");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn arunika_bridge_extract_baked_node(
    session: *mut c_void,
    def_id: i32,
    node_key_ptr: *const u8,
    node_key_len: usize,
    name_ptr: *const u8,
    name_len: usize,
    is_group: i32,
    job_tr_ptr: *const f64,
    inh_mat_ptr: *const u8,
    inh_mat_len: usize,
    has_inh_tex: i32,
    inh_s_scale: f64,
    inh_t_scale: f64,
    inh_layer_ptr: *const u8,
    inh_layer_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if session.is_null() || job_tr_ptr.is_null() {
        set_last_error("Null session or job_tr pointer");
        return -1;
    }
    clear_last_error();
    let sess = &mut *(session as *mut BridgeSession);
    let node_key = str_from_raw(node_key_ptr, node_key_len);
    let name = str_from_raw(name_ptr, name_len);
    let inh_mat_s = str_from_raw(inh_mat_ptr, inh_mat_len);
    let inh_layer = str_from_raw(inh_layer_ptr, inh_layer_len);
    let mut job_tr = [0.0f64; 16];
    job_tr.copy_from_slice(std::slice::from_raw_parts(job_tr_ptr, 16));
    let inh_tex = if has_inh_tex != 0 && inh_s_scale.abs() > 1.0e-12 && inh_t_scale.abs() > 1.0e-12
    {
        Some(TexScale {
            s_scale: inh_s_scale,
            t_scale: inh_t_scale,
            width_in: 1.0 / inh_s_scale,
            height_in: 1.0 / inh_t_scale,
        })
    } else {
        None
    };

    match catch_unwind(AssertUnwindSafe(|| {
        sess.extract_baked_node_wire(
            def_id,
            &node_key,
            &name,
            is_group != 0,
            job_tr,
            (!inh_mat_s.is_empty()).then_some(inh_mat_s.as_str()),
            inh_tex,
            if inh_layer.is_empty() {
                extractor::INHERITED_LAYER_TOKEN
            } else {
                &inh_layer
            },
        )
    })) {
        Ok(Ok(bytes)) => write_out_buf(bytes, out_ptr, out_len),
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("Panic in arunika_bridge_extract_baked_node");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn arunika_bridge_extract_loose_faces(
    session: *mut c_void,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if session.is_null() {
        set_last_error("Null session pointer");
        return -1;
    }
    clear_last_error();
    let sess = &mut *(session as *mut BridgeSession);
    match catch_unwind(AssertUnwindSafe(|| sess.extract_loose_faces_wire())) {
        Ok(Ok(bytes)) => write_out_buf(bytes, out_ptr, out_len),
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("Panic in arunika_bridge_extract_loose_faces");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn arunika_bridge_begin_sync(
    active_def_id: i32,
    edit_inv_ptr: *const f64,
) -> *mut c_void {
    clear_last_error();
    let edit_inv = if edit_inv_ptr.is_null() {
        None
    } else {
        let mut arr = [0.0f64; 16];
        arr.copy_from_slice(std::slice::from_raw_parts(edit_inv_ptr, 16));
        Some(arr)
    };
    match catch_unwind(AssertUnwindSafe(|| {
        FullSyncStream::begin(active_def_id, edit_inv)
    })) {
        Ok(Ok(stream)) => Box::into_raw(Box::new(stream)) as *mut c_void,
        Ok(Err(e)) => {
            set_last_error(e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("Panic in arunika_bridge_begin_sync");
            std::ptr::null_mut()
        }
    }
}

/// Returns `1` if more chunks remain, `0` when finished, `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn arunika_bridge_pump_chunk(
    handle: *mut c_void,
    budget_ms: u32,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if handle.is_null() {
        set_last_error("Null stream handle");
        return -1;
    }
    clear_last_error();
    let stream = &mut *(handle as *mut FullSyncStream);
    match catch_unwind(AssertUnwindSafe(|| stream.pump_chunk(budget_ms))) {
        Ok(Ok((bytes, has_more))) => {
            if write_out_buf(bytes, out_ptr, out_len) < 0 {
                return -1;
            }
            if has_more { 1 } else { 0 }
        }
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("Panic in arunika_bridge_pump_chunk");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn arunika_bridge_end_sync(handle: *mut c_void) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(handle as *mut FullSyncStream));
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::extractor::*;
    use super::su_api::{SUPoint3D, TexScale};
    use super::*;

    #[test]
    fn wire_builder_encodes_exact_akm1_frames_and_chunks() {
        let mut buckets = BucketMap::new();
        // 1 triangle (9 pos floats, 9 norm floats, 6 uv floats)
        let bucket = buckets
            .entry(("Concrete".to_string(), "Layer0".to_string(), "front"))
            .or_default();
        bucket.positions = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        bucket.normals = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        bucket.uvs = vec![0.0, 1.0, 1.0, 1.0, 0.0, 0.0];

        let mut wb = WireBuilder::default();
        wb.push_def_buckets("def_42", 7, &buckets);

        let nl = wb.buf.iter().position(|&b| b == b'\n').unwrap();
        let line = std::str::from_utf8(&wb.buf[..nl]).unwrap();
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(v["type"], "def_mesh_clear");
        assert_eq!(v["def_key"], "def_42");
        assert_eq!(v["rev"], 7);

        let frame = &wb.buf[nl + 1..];
        assert_eq!(&frame[0..4], BIN_MAGIC);
        assert_eq!(frame[4], BIN_KIND_DEF_MESH_PATCH);
        let hdr_len = u32::from_le_bytes(frame[5..9].try_into().unwrap()) as usize;
        let hdr: serde_json::Value = serde_json::from_slice(&frame[9..9 + hdr_len]).unwrap();
        assert_eq!(hdr["def_key"], "def_42");
        assert_eq!(hdr["rev"], 7);
        assert_eq!(hdr["material"], "Concrete");
        assert_eq!(hdr["layer"], "Layer0");
        assert_eq!(hdr["cull"], "front");
        assert_eq!(hdr["pos_floats"], 9);
        assert_eq!(hdr["norm_floats"], 9);
        assert_eq!(hdr["uv_floats"], 6);

        let expected_payload_bytes = (9 + 9 + 6) * 4;
        assert_eq!(frame.len(), 9 + hdr_len + expected_payload_bytes);
    }

    #[test]
    fn clean_trs_and_normal_matrix_handle_scale_mirror_and_shear() {
        let uniform = [
            2.0, 0.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, 0.0, //
            0.0, 0.0, 2.0, 0.0, //
            10.0, 20.0, 30.0, 1.0,
        ];
        assert!(clean_trs(&uniform));
        let m_m = skp_matrix_meters(&uniform);
        assert!((m_m[12] - 0.254).abs() < 1.0e-5);
        assert!((m_m[13] - 0.508).abs() < 1.0e-5);
        assert!((m_m[14] - 0.762).abs() < 1.0e-5);

        let mut mirrored = uniform;
        mirrored[0] = -2.0;
        assert!(determinant3(&mirrored) < 0.0);
        assert!(!clean_trs(&mirrored));

        let mut sheared = uniform;
        sheared[4] = 1.0; // non-orthogonal Y axis
        assert!(!clean_trs(&sheared));

        let non_uniform = [
            2.0, 0.0, 0.0, 0.0, //
            0.0, 4.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        let nm = normal_matrix_3x3(&non_uniform);
        assert!((nm[0] - 0.5).abs() < 1.0e-9);
        assert!((nm[4] - 0.25).abs() < 1.0e-9);
        assert!((nm[8] - 1.0).abs() < 1.0e-9);
    }

    #[test]
    fn compute_stq_uv_matches_ruby_direct_and_inherited_rules() {
        let ts = TexScale {
            s_scale: 0.025, // 1 / 40 inches
            t_scale: 0.05,  // 1 / 20 inches
            width_in: 40.0,
            height_in: 20.0,
        };
        // Direct face material: STQ already scaled, V flips as 1.0 - t/q.
        let uv_direct = compute_stq_uv(
            SUPoint3D {
                x: 0.5,
                y: 0.75,
                z: 2.0,
            },
            false,
            Some(&ts),
        );
        assert!((uv_direct[0] - 0.25).abs() < 1.0e-5);
        assert!((uv_direct[1] - 0.625).abs() < 1.0e-5);

        // Inherited container material: STQ in model inches -> multiply by s_scale / t_scale.
        let uv_inh = compute_stq_uv(
            SUPoint3D {
                x: 20.0,
                y: 10.0,
                z: 1.0,
            },
            true,
            Some(&ts),
        );
        assert!((uv_inh[0] - 0.5).abs() < 1.0e-5);
        assert!((uv_inh[1] - 0.5).abs() < 1.0e-5);

        assert_eq!(def_key_from_parts(99, 12, Some(&ts)), "def_99|40.0x20.0");
        assert_eq!(def_key_from_parts(0, 12, None), "deid_12");
    }

    #[test]
    fn abi_version_and_buf_round_trip() {
        assert_eq!(arunika_bridge_abi_version(), 1);
        unsafe {
            let mut ptr: *mut u8 = std::ptr::null_mut();
            let mut len: usize = 0;
            assert_eq!(write_out_buf(vec![1, 2, 3, 4], &mut ptr, &mut len), 0);
            assert_eq!(len, 4);
            assert!(!ptr.is_null());
            assert_eq!(std::slice::from_raw_parts(ptr, len), &[1, 2, 3, 4]);
            arunika_bridge_free_buf(ptr, len);
        }
    }
}
