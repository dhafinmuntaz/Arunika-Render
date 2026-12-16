//! Dynamic FFI bindings to SketchUp's Live C API (`SketchUp.exe` exports).
//!
//! Zero compile-time link dependency on the Trimble SDK `.lib`: every `SU*`
//! symbol is resolved once at runtime via `GetModuleHandleW` + `GetProcAddress`.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_void, CStr};
use std::sync::OnceLock;

pub type SUResult = i32;
pub const SU_ERROR_NONE: SUResult = 0;

macro_rules! su_ref {
    ($name:ident) => {
        #[repr(transparent)]
        #[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
        pub struct $name(pub *mut c_void);

        impl $name {
            pub const INVALID: Self = Self(std::ptr::null_mut());
            #[inline]
            pub fn is_valid(&self) -> bool {
                !self.0.is_null()
            }
        }
    };
}

su_ref!(SUModelRef);
su_ref!(SUEntitiesRef);
su_ref!(SUFaceRef);
su_ref!(SUGroupRef);
su_ref!(SUComponentInstanceRef);
su_ref!(SUComponentDefinitionRef);
su_ref!(SUDrawingElementRef);
su_ref!(SUEntityRef);
su_ref!(SULayerRef);
su_ref!(SUMaterialRef);
su_ref!(SUTextureRef);
su_ref!(SUMeshHelperRef);
su_ref!(SUStringRef);
su_ref!(SUAttributeDictionaryRef);
su_ref!(SUTypedValueRef);
su_ref!(SUInstancePathRef);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct SUPoint3D {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct SUVector3D {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct SUTransformation {
    pub values: [f64; 16],
}

impl Default for SUTransformation {
    fn default() -> Self {
        Self {
            values: [
                1.0, 0.0, 0.0, 0.0, // col 0
                0.0, 1.0, 0.0, 0.0, // col 1
                0.0, 0.0, 1.0, 0.0, // col 2
                0.0, 0.0, 0.0, 1.0, // col 3
            ],
        }
    }
}

pub struct SuApi {
    pub SUApplicationGetActiveModel: unsafe extern "C" fn(*mut SUModelRef) -> SUResult,
    pub SUStringCreate: unsafe extern "C" fn(*mut SUStringRef) -> SUResult,
    pub SUStringRelease: unsafe extern "C" fn(*mut SUStringRef) -> SUResult,
    pub SUStringGetUTF8Length: unsafe extern "C" fn(SUStringRef, *mut usize) -> SUResult,
    pub SUStringGetUTF8: unsafe extern "C" fn(SUStringRef, usize, *mut u8, *mut usize) -> SUResult,
    pub SUModelGetEntities: unsafe extern "C" fn(SUModelRef, *mut SUEntitiesRef) -> SUResult,
    pub SUModelGetDefaultLayer: unsafe extern "C" fn(SUModelRef, *mut SULayerRef) -> SUResult,
    pub SUModelGetActivePath: unsafe extern "C" fn(SUModelRef, *mut SUInstancePathRef) -> SUResult,
    pub SUInstancePathRelease: unsafe extern "C" fn(*mut SUInstancePathRef) -> SUResult,
    pub SUInstancePathGetTransform:
        unsafe extern "C" fn(SUInstancePathRef, *mut SUTransformation) -> SUResult,
    pub SUEntitiesGetNumFaces: unsafe extern "C" fn(SUEntitiesRef, *mut usize) -> SUResult,
    pub SUEntitiesGetFaces:
        unsafe extern "C" fn(SUEntitiesRef, usize, *mut SUFaceRef, *mut usize) -> SUResult,
    pub SUEntitiesGetNumGroups: unsafe extern "C" fn(SUEntitiesRef, *mut usize) -> SUResult,
    pub SUEntitiesGetGroups:
        unsafe extern "C" fn(SUEntitiesRef, usize, *mut SUGroupRef, *mut usize) -> SUResult,
    pub SUEntitiesGetNumInstances: unsafe extern "C" fn(SUEntitiesRef, *mut usize) -> SUResult,
    pub SUEntitiesGetInstances: unsafe extern "C" fn(
        SUEntitiesRef,
        usize,
        *mut SUComponentInstanceRef,
        *mut usize,
    ) -> SUResult,
    pub SUFaceToDrawingElement: unsafe extern "C" fn(SUFaceRef) -> SUDrawingElementRef,
    pub SUFaceGetFrontMaterial: unsafe extern "C" fn(SUFaceRef, *mut SUMaterialRef) -> SUResult,
    pub SUFaceGetBackMaterial: unsafe extern "C" fn(SUFaceRef, *mut SUMaterialRef) -> SUResult,
    pub SUGroupToDrawingElement: unsafe extern "C" fn(SUGroupRef) -> SUDrawingElementRef,
    pub SUGroupToEntity: unsafe extern "C" fn(SUGroupRef) -> SUEntityRef,
    pub SUGroupGetDefinition:
        unsafe extern "C" fn(SUGroupRef, *mut SUComponentDefinitionRef) -> SUResult,
    pub SUGroupGetTransform: unsafe extern "C" fn(SUGroupRef, *mut SUTransformation) -> SUResult,
    pub SUGroupGetName: unsafe extern "C" fn(SUGroupRef, *mut SUStringRef) -> SUResult,
    pub SUComponentInstanceToDrawingElement:
        unsafe extern "C" fn(SUComponentInstanceRef) -> SUDrawingElementRef,
    pub SUComponentInstanceToEntity: unsafe extern "C" fn(SUComponentInstanceRef) -> SUEntityRef,
    pub SUComponentInstanceGetDefinition:
        unsafe extern "C" fn(SUComponentInstanceRef, *mut SUComponentDefinitionRef) -> SUResult,
    pub SUComponentInstanceGetTransform:
        unsafe extern "C" fn(SUComponentInstanceRef, *mut SUTransformation) -> SUResult,
    pub SUComponentInstanceGetName:
        unsafe extern "C" fn(SUComponentInstanceRef, *mut SUStringRef) -> SUResult,
    pub SUComponentDefinitionToEntity:
        unsafe extern "C" fn(SUComponentDefinitionRef) -> SUEntityRef,
    pub SUComponentDefinitionGetEntities:
        unsafe extern "C" fn(SUComponentDefinitionRef, *mut SUEntitiesRef) -> SUResult,
    pub SUComponentDefinitionGetName:
        unsafe extern "C" fn(SUComponentDefinitionRef, *mut SUStringRef) -> SUResult,
    pub SUComponentDefinitionGetGuid:
        unsafe extern "C" fn(SUComponentDefinitionRef, *mut SUStringRef) -> SUResult,
    pub SUDrawingElementToEntity: unsafe extern "C" fn(SUDrawingElementRef) -> SUEntityRef,
    pub SUDrawingElementGetHidden: unsafe extern "C" fn(SUDrawingElementRef, *mut bool) -> SUResult,
    pub SUDrawingElementGetLayer:
        unsafe extern "C" fn(SUDrawingElementRef, *mut SULayerRef) -> SUResult,
    pub SUDrawingElementGetMaterial:
        unsafe extern "C" fn(SUDrawingElementRef, *mut SUMaterialRef) -> SUResult,
    pub SUEntityGetID: unsafe extern "C" fn(SUEntityRef, *mut i32) -> SUResult,
    pub SUEntityGetPersistentID: unsafe extern "C" fn(SUEntityRef, *mut i64) -> SUResult,
    pub SUEntityGetAttributeDictionary: unsafe extern "C" fn(
        SUEntityRef,
        *const c_char,
        *mut SUAttributeDictionaryRef,
    ) -> SUResult,
    pub SUAttributeDictionaryGetValue: unsafe extern "C" fn(
        SUAttributeDictionaryRef,
        *const c_char,
        *mut SUTypedValueRef,
    ) -> SUResult,
    pub SUTypedValueCreate: unsafe extern "C" fn(*mut SUTypedValueRef) -> SUResult,
    pub SUTypedValueRelease: unsafe extern "C" fn(*mut SUTypedValueRef) -> SUResult,
    pub SUTypedValueGetBool: unsafe extern "C" fn(SUTypedValueRef, *mut bool) -> SUResult,
    pub SULayerGetName: unsafe extern "C" fn(SULayerRef, *mut SUStringRef) -> SUResult,
    pub SULayerToEntity: unsafe extern "C" fn(SULayerRef) -> SUEntityRef,
    pub SUMaterialGetName: unsafe extern "C" fn(SUMaterialRef, *mut SUStringRef) -> SUResult,
    pub SUMaterialGetTexture: unsafe extern "C" fn(SUMaterialRef, *mut SUTextureRef) -> SUResult,
    pub SUTextureGetDimensions:
        unsafe extern "C" fn(SUTextureRef, *mut usize, *mut usize, *mut f64, *mut f64) -> SUResult,
    pub SUMeshHelperCreate: unsafe extern "C" fn(*mut SUMeshHelperRef, SUFaceRef) -> SUResult,
    pub SUMeshHelperRelease: unsafe extern "C" fn(*mut SUMeshHelperRef) -> SUResult,
    pub SUMeshHelperGetNumTriangles: unsafe extern "C" fn(SUMeshHelperRef, *mut usize) -> SUResult,
    pub SUMeshHelperGetNumVertices: unsafe extern "C" fn(SUMeshHelperRef, *mut usize) -> SUResult,
    pub SUMeshHelperGetVertices:
        unsafe extern "C" fn(SUMeshHelperRef, usize, *mut SUPoint3D, *mut usize) -> SUResult,
    pub SUMeshHelperGetNormals:
        unsafe extern "C" fn(SUMeshHelperRef, usize, *mut SUVector3D, *mut usize) -> SUResult,
    pub SUMeshHelperGetFrontSTQCoords:
        unsafe extern "C" fn(SUMeshHelperRef, usize, *mut SUPoint3D, *mut usize) -> SUResult,
    pub SUMeshHelperGetBackSTQCoords:
        unsafe extern "C" fn(SUMeshHelperRef, usize, *mut SUPoint3D, *mut usize) -> SUResult,
    pub SUMeshHelperGetVertexIndices:
        unsafe extern "C" fn(SUMeshHelperRef, usize, *mut usize, *mut usize) -> SUResult,
}

unsafe impl Send for SuApi {}
unsafe impl Sync for SuApi {}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;
    extern "system" {
        pub fn GetModuleHandleW(lpModuleName: *const u16) -> *mut c_void;
        pub fn GetProcAddress(hModule: *mut c_void, lpProcName: *const u8) -> *const c_void;
    }
}

static SU_API: OnceLock<Result<SuApi, String>> = OnceLock::new();

pub fn get_api() -> Result<&'static SuApi, String> {
    SU_API
        .get_or_init(|| unsafe { load_api_internal() })
        .as_ref()
        .map_err(|e| e.clone())
}

#[cfg(not(windows))]
unsafe fn load_api_internal() -> Result<SuApi, String> {
    Err("arunika-skp-bridge is only supported on Windows".to_string())
}

#[cfg(windows)]
unsafe fn load_api_internal() -> Result<SuApi, String> {
    let exe_mod = win32::GetModuleHandleW(std::ptr::null());
    if exe_mod.is_null() {
        return Err("GetModuleHandleW(NULL) returned null".to_string());
    }
    let su_exe_name: Vec<u16> = "SketchUp.exe\0".encode_utf16().collect();
    let su_mod = win32::GetModuleHandleW(su_exe_name.as_ptr());

    unsafe fn sym<T>(m1: *mut c_void, m2: *mut c_void, name: &[u8]) -> Result<T, String> {
        let mut ptr = win32::GetProcAddress(m1, name.as_ptr());
        if ptr.is_null() && !m2.is_null() {
            ptr = win32::GetProcAddress(m2, name.as_ptr());
        }
        if ptr.is_null() {
            let label = CStr::from_bytes_with_nul(name)
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|_| "<invalid>".to_string());
            return Err(format!("Missing SketchUp C API export: {label}"));
        }
        Ok(std::mem::transmute_copy(&ptr))
    }

    macro_rules! load_sym {
        ($name:literal) => {
            sym(exe_mod, su_mod, concat!($name, "\0").as_bytes())?
        };
    }

    Ok(SuApi {
        SUApplicationGetActiveModel: load_sym!("SUApplicationGetActiveModel"),
        SUStringCreate: load_sym!("SUStringCreate"),
        SUStringRelease: load_sym!("SUStringRelease"),
        SUStringGetUTF8Length: load_sym!("SUStringGetUTF8Length"),
        SUStringGetUTF8: load_sym!("SUStringGetUTF8"),
        SUModelGetEntities: load_sym!("SUModelGetEntities"),
        SUModelGetDefaultLayer: load_sym!("SUModelGetDefaultLayer"),
        SUModelGetActivePath: load_sym!("SUModelGetActivePath"),
        SUInstancePathRelease: load_sym!("SUInstancePathRelease"),
        SUInstancePathGetTransform: load_sym!("SUInstancePathGetTransform"),
        SUEntitiesGetNumFaces: load_sym!("SUEntitiesGetNumFaces"),
        SUEntitiesGetFaces: load_sym!("SUEntitiesGetFaces"),
        SUEntitiesGetNumGroups: load_sym!("SUEntitiesGetNumGroups"),
        SUEntitiesGetGroups: load_sym!("SUEntitiesGetGroups"),
        SUEntitiesGetNumInstances: load_sym!("SUEntitiesGetNumInstances"),
        SUEntitiesGetInstances: load_sym!("SUEntitiesGetInstances"),
        SUFaceToDrawingElement: load_sym!("SUFaceToDrawingElement"),
        SUFaceGetFrontMaterial: load_sym!("SUFaceGetFrontMaterial"),
        SUFaceGetBackMaterial: load_sym!("SUFaceGetBackMaterial"),
        SUGroupToDrawingElement: load_sym!("SUGroupToDrawingElement"),
        SUGroupToEntity: load_sym!("SUGroupToEntity"),
        SUGroupGetDefinition: load_sym!("SUGroupGetDefinition"),
        SUGroupGetTransform: load_sym!("SUGroupGetTransform"),
        SUGroupGetName: load_sym!("SUGroupGetName"),
        SUComponentInstanceToDrawingElement: load_sym!("SUComponentInstanceToDrawingElement"),
        SUComponentInstanceToEntity: load_sym!("SUComponentInstanceToEntity"),
        SUComponentInstanceGetDefinition: load_sym!("SUComponentInstanceGetDefinition"),
        SUComponentInstanceGetTransform: load_sym!("SUComponentInstanceGetTransform"),
        SUComponentInstanceGetName: load_sym!("SUComponentInstanceGetName"),
        SUComponentDefinitionToEntity: load_sym!("SUComponentDefinitionToEntity"),
        SUComponentDefinitionGetEntities: load_sym!("SUComponentDefinitionGetEntities"),
        SUComponentDefinitionGetName: load_sym!("SUComponentDefinitionGetName"),
        SUComponentDefinitionGetGuid: load_sym!("SUComponentDefinitionGetGuid"),
        SUDrawingElementToEntity: load_sym!("SUDrawingElementToEntity"),
        SUDrawingElementGetHidden: load_sym!("SUDrawingElementGetHidden"),
        SUDrawingElementGetLayer: load_sym!("SUDrawingElementGetLayer"),
        SUDrawingElementGetMaterial: load_sym!("SUDrawingElementGetMaterial"),
        SUEntityGetID: load_sym!("SUEntityGetID"),
        SUEntityGetPersistentID: load_sym!("SUEntityGetPersistentID"),
        SUEntityGetAttributeDictionary: load_sym!("SUEntityGetAttributeDictionary"),
        SUAttributeDictionaryGetValue: load_sym!("SUAttributeDictionaryGetValue"),
        SUTypedValueCreate: load_sym!("SUTypedValueCreate"),
        SUTypedValueRelease: load_sym!("SUTypedValueRelease"),
        SUTypedValueGetBool: load_sym!("SUTypedValueGetBool"),
        SULayerGetName: load_sym!("SULayerGetName"),
        SULayerToEntity: load_sym!("SULayerToEntity"),
        SUMaterialGetName: load_sym!("SUMaterialGetName"),
        SUMaterialGetTexture: load_sym!("SUMaterialGetTexture"),
        SUTextureGetDimensions: load_sym!("SUTextureGetDimensions"),
        SUMeshHelperCreate: load_sym!("SUMeshHelperCreate"),
        SUMeshHelperRelease: load_sym!("SUMeshHelperRelease"),
        SUMeshHelperGetNumTriangles: load_sym!("SUMeshHelperGetNumTriangles"),
        SUMeshHelperGetNumVertices: load_sym!("SUMeshHelperGetNumVertices"),
        SUMeshHelperGetVertices: load_sym!("SUMeshHelperGetVertices"),
        SUMeshHelperGetNormals: load_sym!("SUMeshHelperGetNormals"),
        SUMeshHelperGetFrontSTQCoords: load_sym!("SUMeshHelperGetFrontSTQCoords"),
        SUMeshHelperGetBackSTQCoords: load_sym!("SUMeshHelperGetBackSTQCoords"),
        SUMeshHelperGetVertexIndices: load_sym!("SUMeshHelperGetVertexIndices"),
    })
}

impl SuApi {
    pub unsafe fn read_su_string<F>(&self, fill_fn: F) -> String
    where
        F: FnOnce(*mut SUStringRef) -> SUResult,
    {
        let mut s = SUStringRef::INVALID;
        if (self.SUStringCreate)(&mut s) != SU_ERROR_NONE || !s.is_valid() {
            return String::new();
        }
        let mut out = String::new();
        if fill_fn(&mut s) == SU_ERROR_NONE {
            let mut byte_len: usize = 0;
            if (self.SUStringGetUTF8Length)(s, &mut byte_len) == SU_ERROR_NONE && byte_len > 0 {
                let mut buf = vec![0u8; byte_len + 1];
                let mut copied: usize = 0;
                if (self.SUStringGetUTF8)(s, buf.len(), buf.as_mut_ptr(), &mut copied)
                    == SU_ERROR_NONE
                {
                    let len = copied.min(buf.len());
                    let slice = match buf[..len].iter().position(|&b| b == 0) {
                        Some(z) => &buf[..z],
                        None => &buf[..len],
                    };
                    out = String::from_utf8_lossy(slice).into_owned();
                }
            }
        }
        let _ = (self.SUStringRelease)(&mut s);
        out
    }

    pub unsafe fn entity_id(&self, ent: SUEntityRef) -> i32 {
        let mut id = 0i32;
        if ent.is_valid() {
            let _ = (self.SUEntityGetID)(ent, &mut id);
        }
        id
    }

    pub unsafe fn entity_persistent_id(&self, ent: SUEntityRef) -> i64 {
        let mut pid = 0i64;
        if ent.is_valid() {
            let _ = (self.SUEntityGetPersistentID)(ent, &mut pid);
        }
        pid
    }

    pub unsafe fn entity_bool_attr(
        &self,
        ent: SUEntityRef,
        dict_name: &CStr,
        key_name: &CStr,
    ) -> bool {
        if !ent.is_valid() {
            return false;
        }
        let mut dict = SUAttributeDictionaryRef::INVALID;
        if (self.SUEntityGetAttributeDictionary)(ent, dict_name.as_ptr(), &mut dict)
            != SU_ERROR_NONE
            || !dict.is_valid()
        {
            return false;
        }
        let mut tv = SUTypedValueRef::INVALID;
        if (self.SUTypedValueCreate)(&mut tv) != SU_ERROR_NONE || !tv.is_valid() {
            return false;
        }
        let mut b = false;
        let ok = if (self.SUAttributeDictionaryGetValue)(dict, key_name.as_ptr(), &mut tv)
            == SU_ERROR_NONE
        {
            (self.SUTypedValueGetBool)(tv, &mut b) == SU_ERROR_NONE && b
        } else {
            false
        };
        let _ = (self.SUTypedValueRelease)(&mut tv);
        ok
    }

    pub unsafe fn drawing_element_hidden(&self, de: SUDrawingElementRef) -> bool {
        let mut hidden = false;
        if de.is_valid() {
            let _ = (self.SUDrawingElementGetHidden)(de, &mut hidden);
        }
        hidden
    }

    pub unsafe fn drawing_element_layer_name(
        &self,
        de: SUDrawingElementRef,
        default_layer_id: i32,
        inherited_layer: &str,
    ) -> String {
        if de.is_valid() {
            let mut layer = SULayerRef::INVALID;
            if (self.SUDrawingElementGetLayer)(de, &mut layer) == SU_ERROR_NONE && layer.is_valid()
            {
                let ent = (self.SULayerToEntity)(layer);
                let lid = self.entity_id(ent);
                if lid != default_layer_id {
                    let name = self.read_su_string(|s| (self.SULayerGetName)(layer, s));
                    if !name.is_empty() {
                        return name;
                    }
                }
            }
        }
        if inherited_layer.is_empty() {
            "Default".to_string()
        } else {
            inherited_layer.to_string()
        }
    }

    pub unsafe fn material_info(&self, mat: SUMaterialRef) -> Option<MatInfo> {
        if !mat.is_valid() {
            return None;
        }
        let name = self.read_su_string(|s| (self.SUMaterialGetName)(mat, s));
        let mut tex = SUTextureRef::INVALID;
        let tex_scale = if (self.SUMaterialGetTexture)(mat, &mut tex) == SU_ERROR_NONE
            && tex.is_valid()
        {
            let mut pw = 0usize;
            let mut ph = 0usize;
            let mut s_scale = 1.0f64;
            let mut t_scale = 1.0f64;
            if (self.SUTextureGetDimensions)(tex, &mut pw, &mut ph, &mut s_scale, &mut t_scale)
                == SU_ERROR_NONE
            {
                let width_in = if s_scale.abs() > 1.0e-12 {
                    1.0 / s_scale
                } else {
                    1.0
                };
                let height_in = if t_scale.abs() > 1.0e-12 {
                    1.0 / t_scale
                } else {
                    1.0
                };
                Some(TexScale {
                    s_scale,
                    t_scale,
                    width_in,
                    height_in,
                })
            } else {
                None
            }
        } else {
            None
        };
        Some(MatInfo {
            mat_ptr: mat.0 as usize,
            name,
            tex: tex_scale,
        })
    }
}

#[derive(Clone, Debug)]
pub struct TexScale {
    pub s_scale: f64,
    pub t_scale: f64,
    pub width_in: f64,
    pub height_in: f64,
}

#[derive(Clone, Debug)]
pub struct MatInfo {
    pub mat_ptr: usize,
    pub name: String,
    pub tex: Option<TexScale>,
}
