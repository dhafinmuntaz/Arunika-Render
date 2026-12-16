//! Secure credential storage (Windows Credential Manager) and OAuth 2.0 PKCE browser flows.

use crate::providers::ProviderId;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use percent_encoding::{utf8_percent_encode, NON_ALPHANUMERIC};
use rand::RngCore;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const OPENROUTER_AUTH_URL: &str = "https://openrouter.ai/auth";
pub const OPENROUTER_EXCHANGE_URL: &str = "https://openrouter.ai/api/v1/auth/keys";
pub const GOOGLE_AUTH_URL: &str = "https://accounts.google.com/o/oauth2/v2/auth";
pub const GOOGLE_TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
pub const GOOGLE_GEMINI_SCOPE: &str = "https://www.googleapis.com/auth/generative-language.retriever";

/// Build the credential store target key for a given provider.
pub fn cred_target(provider: ProviderId) -> String {
    format!("ArunikaRender/AI/{}", provider.storage_key())
}

/// Abstract secret store so tests can swap Windows Credential Manager for in-memory storage.
pub trait CredentialStore: Send + Sync {
    fn save_secret(&self, target: &str, secret: &str) -> Result<(), String>;
    fn load_secret(&self, target: &str) -> Result<Option<String>, String>;
    fn delete_secret(&self, target: &str) -> Result<(), String>;
    fn has_secret(&self, target: &str) -> bool {
        matches!(self.load_secret(target), Ok(Some(s)) if !s.trim().is_empty())
    }
}

/// In-memory credential store used by automated tests.
#[derive(Default)]
pub struct MemoryCredentialStore {
    map: Mutex<HashMap<String, String>>,
}

impl MemoryCredentialStore {
    pub fn new() -> Self {
        Self::default()
    }
}

impl CredentialStore for MemoryCredentialStore {
    fn save_secret(&self, target: &str, secret: &str) -> Result<(), String> {
        let mut guard = self.map.lock().map_err(|_| "store lock poisoned".to_string())?;
        guard.insert(target.to_string(), secret.to_string());
        Ok(())
    }

    fn load_secret(&self, target: &str) -> Result<Option<String>, String> {
        let guard = self.map.lock().map_err(|_| "store lock poisoned".to_string())?;
        Ok(guard.get(target).cloned())
    }

    fn delete_secret(&self, target: &str) -> Result<(), String> {
        let mut guard = self.map.lock().map_err(|_| "store lock poisoned".to_string())?;
        guard.remove(target);
        Ok(())
    }
}

/// Native Windows Credential Manager store (`CRED_TYPE_GENERIC`).
#[cfg(windows)]
#[derive(Default, Clone, Copy)]
pub struct WindowsCredentialStore;

#[cfg(windows)]
impl CredentialStore for WindowsCredentialStore {
    fn save_secret(&self, target: &str, secret: &str) -> Result<(), String> {
        use windows::core::PWSTR;
        use windows::Win32::Security::Credentials::{
            CredWriteW, CREDENTIALW, CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC,
        };

        let mut wide_target: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
        let mut wide_user: Vec<u16> = "ArunikaUser"
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let mut bytes = secret.as_bytes().to_vec();
        let blob_len = u32::try_from(bytes.len())
            .map_err(|_| "Secret exceeds Windows credential maximum length".to_string())?;

        let cred = CREDENTIALW {
            Type: CRED_TYPE_GENERIC,
            TargetName: PWSTR(wide_target.as_mut_ptr()),
            UserName: PWSTR(wide_user.as_mut_ptr()),
            CredentialBlobSize: blob_len,
            CredentialBlob: if bytes.is_empty() {
                std::ptr::null_mut()
            } else {
                bytes.as_mut_ptr()
            },
            Persist: CRED_PERSIST_LOCAL_MACHINE,
            ..Default::default()
        };
        // SAFETY: all pointers outlive CredWriteW on the stack and blob size matches buffer len.
        unsafe { CredWriteW(&cred, 0) }
            .map_err(|e| format!("Failed saving secret to Windows Credential Manager: {e}"))
    }

    fn load_secret(&self, target: &str) -> Result<Option<String>, String> {
        use core::ffi::c_void;
        use windows::core::PCWSTR;
        use windows::Win32::Foundation::ERROR_NOT_FOUND;
        use windows::Win32::Security::Credentials::{
            CredFree, CredReadW, CREDENTIALW, CRED_TYPE_GENERIC,
        };

        let wide_target: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
        let mut cred_ptr: *mut CREDENTIALW = std::ptr::null_mut();
        // SAFETY: cred_ptr receives an OS-allocated CREDENTIALW buffer freed below via CredFree.
        let res = unsafe {
            CredReadW(
                PCWSTR(wide_target.as_ptr()),
                CRED_TYPE_GENERIC,
                None,
                &mut cred_ptr,
            )
        };
        if let Err(err) = res {
            if err.code() == ERROR_NOT_FOUND.to_hresult() {
                return Ok(None);
            }
            return Err(format!("Failed reading Windows Credential Manager: {err}"));
        }
        if cred_ptr.is_null() {
            return Ok(None);
        }
        let secret = unsafe {
            let cred = &*cred_ptr;
            let len = cred.CredentialBlobSize as usize;
            let out = if cred.CredentialBlob.is_null() || len == 0 {
                Ok(None)
            } else {
                let slice = std::slice::from_raw_parts(cred.CredentialBlob, len);
                String::from_utf8(slice.to_vec())
                    .map(Some)
                    .map_err(|e| format!("Stored credential is not valid UTF-8: {e}"))
            };
            CredFree(cred_ptr as *const c_void);
            out
        };
        secret
    }

    fn delete_secret(&self, target: &str) -> Result<(), String> {
        use windows::core::PCWSTR;
        use windows::Win32::Foundation::ERROR_NOT_FOUND;
        use windows::Win32::Security::Credentials::{CredDeleteW, CRED_TYPE_GENERIC};

        let wide_target: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: wide_target is null-terminated UTF-16.
        match unsafe { CredDeleteW(PCWSTR(wide_target.as_ptr()), CRED_TYPE_GENERIC, None) } {
            Ok(()) => Ok(()),
            Err(err) if err.code() == ERROR_NOT_FOUND.to_hresult() => Ok(()),
            Err(err) => Err(format!("Failed deleting credential: {err}")),
        }
    }
}

#[cfg(not(windows))]
#[derive(Default, Clone, Copy)]
pub struct WindowsCredentialStore;

#[cfg(not(windows))]
fn default_unix_vault_path() -> Result<std::path::PathBuf, String> {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Ok(std::path::PathBuf::from(trimmed)
                .join("arunika-render")
                .join("vault.json"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return Ok(std::path::PathBuf::from(trimmed)
                .join(".config")
                .join("arunika-render")
                .join("vault.json"));
        }
    }
    Err("Neither XDG_CONFIG_HOME nor HOME is set for credential vault storage.".to_string())
}

#[cfg(any(not(windows), test))]
fn load_vault_map(path: &std::path::Path) -> Result<std::collections::BTreeMap<String, String>, String> {
    match std::fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str(&raw)
            .map_err(|e| format!("Failed parsing credential vault {}: {e}", path.display())),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Ok(std::collections::BTreeMap::new())
        }
        Err(err) => Err(format!(
            "Failed reading credential vault {}: {err}",
            path.display()
        )),
    }
}

#[cfg(any(not(windows), test))]
fn save_vault_map(
    path: &std::path::Path,
    map: &std::collections::BTreeMap<String, String>,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating vault dir {}: {e}", parent.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
            }
        }
    }
    let json = serde_json::to_string_pretty(map)
        .map_err(|e| format!("Failed serializing credential vault: {e}"))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json.as_bytes())
        .map_err(|e| format!("Failed writing credential vault {}: {e}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("Failed securing credential vault permissions: {e}"))?;
    }
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    std::fs::rename(&tmp, path)
        .map_err(|e| format!("Failed committing credential vault {}: {e}", path.display()))
}

#[cfg(any(not(windows), test))]
fn file_vault_save(path: &std::path::Path, target: &str, secret: &str) -> Result<(), String> {
    let mut map = load_vault_map(path).unwrap_or_default();
    map.insert(target.to_string(), secret.to_string());
    save_vault_map(path, &map)
}

#[cfg(any(not(windows), test))]
fn file_vault_load(path: &std::path::Path, target: &str) -> Result<Option<String>, String> {
    let map = load_vault_map(path)?;
    Ok(map.get(target).cloned())
}

#[cfg(any(not(windows), test))]
fn file_vault_delete(path: &std::path::Path, target: &str) -> Result<(), String> {
    if !path.exists() {
        return Ok(());
    }
    let mut map = load_vault_map(path)?;
    if map.remove(target).is_some() {
        save_vault_map(path, &map)?;
    }
    Ok(())
}

#[cfg(not(windows))]
impl CredentialStore for WindowsCredentialStore {
    fn save_secret(&self, target: &str, secret: &str) -> Result<(), String> {
        let path = default_unix_vault_path()?;
        file_vault_save(&path, target, secret)
    }

    fn load_secret(&self, target: &str) -> Result<Option<String>, String> {
        let path = default_unix_vault_path()?;
        file_vault_load(&path, target)
    }

    fn delete_secret(&self, target: &str) -> Result<(), String> {
        let path = default_unix_vault_path()?;
        file_vault_delete(&path, target)
    }
}

/// Compute RFC 7636 S256 code challenge from a PKCE verifier.
pub fn s256_challenge(verifier: &str) -> String {
    let digest = Sha256::digest(verifier.as_bytes());
    URL_SAFE_NO_PAD.encode(digest)
}

/// Generated PKCE verifier + S256 challenge + CSRF state token.
#[derive(Clone, Debug)]
pub struct PkcePair {
    pub verifier: String,
    pub challenge_s256: String,
    pub state: String,
}

impl PkcePair {
    pub fn generate() -> Self {
        let mut verifier_bytes = [0u8; 48];
        let mut state_bytes = [0u8; 24];
        let mut rng = rand::rng();
        rng.fill_bytes(&mut verifier_bytes);
        rng.fill_bytes(&mut state_bytes);
        let verifier = URL_SAFE_NO_PAD.encode(verifier_bytes);
        let state = URL_SAFE_NO_PAD.encode(state_bytes);
        let challenge_s256 = s256_challenge(&verifier);
        Self {
            verifier,
            challenge_s256,
            state,
        }
    }
}

fn pct(input: &str) -> String {
    utf8_percent_encode(input, NON_ALPHANUMERIC).to_string()
}

/// Construct the browser OpenRouter OAuth PKCE authorization URL.
pub fn build_openrouter_auth_url(callback_url: &str, pkce: &PkcePair) -> String {
    format!(
        "{OPENROUTER_AUTH_URL}?callback_url={}&code_challenge={}&code_challenge_method=S256",
        pct(callback_url),
        pct(&pkce.challenge_s256),
    )
}

/// Construct the browser Google OAuth 2.0 PKCE authorization URL for Gemini.
pub fn build_google_auth_url(client_id: &str, redirect_uri: &str, pkce: &PkcePair) -> String {
    format!(
        "{GOOGLE_AUTH_URL}?client_id={}&redirect_uri={}&response_type=code&scope={}&code_challenge={}&code_challenge_method=S256&state={}&access_type=offline&prompt=consent",
        pct(client_id.trim()),
        pct(redirect_uri),
        pct(GOOGLE_GEMINI_SCOPE),
        pct(&pkce.challenge_s256),
        pct(&pkce.state),
    )
}

/// Extract `(code, state)` from an HTTP GET callback request string.
pub fn parse_oauth_callback_request(request_text: &str) -> Result<(String, Option<String>), String> {
    let first_line = request_text.lines().next().unwrap_or("");
    let target = first_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| "Malformed HTTP callback request line".to_string())?;
    let parsed = url::Url::parse(&format!("http://127.0.0.1{target}"))
        .map_err(|e| format!("Failed parsing OAuth callback URL: {e}"))?;

    let mut code: Option<String> = None;
    let mut state: Option<String> = None;
    let mut err_code: Option<String> = None;
    let mut err_desc: Option<String> = None;
    for (k, v) in parsed.query_pairs() {
        match k.as_ref() {
            "code" => code = Some(v.into_owned()),
            "state" => state = Some(v.into_owned()),
            "error" => err_code = Some(v.into_owned()),
            "error_description" => err_desc = Some(v.into_owned()),
            _ => {}
        }
    }
    if let Some(ec) = err_code {
        let msg = err_desc.unwrap_or_default();
        return Err(format!("OAuth provider returned error '{ec}': {msg}"));
    }
    let code = code.filter(|s| !s.trim().is_empty()).ok_or_else(|| {
        "OAuth callback did not contain a 'code' parameter".to_string()
    })?;
    Ok((code, state))
}

fn write_oauth_http_response(stream: &mut std::net::TcpStream, ok: bool, msg: &str) {
    let title = if ok {
        "Arunika Sign-In Complete"
    } else {
        "Arunika Sign-In Error"
    };
    let status = if ok { "200 OK" } else { "400 Bad Request" };
    let safe_msg = msg
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    let body = format!(
        "<!doctype html><html><body style='font-family:system-ui;background:#11141a;color:#eef2f7;display:flex;justify-content:center;align-items:center;height:100vh;margin:0'><div style='padding:28px;border:1px solid #2b3240;border-radius:12px;max-width:460px;text-align:center'><h2>{title}</h2><p>{safe_msg}</p><p style='color:#9aa6b8;font-size:13px'>You can close this tab and return to Arunika Render.</p></div></body></html>"
    );
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

/// Listen on an ephemeral localhost socket for one OAuth redirect and return its authorization `code`.
pub fn wait_for_oauth_callback(
    listener: TcpListener,
    expected_state: Option<&str>,
    timeout: Duration,
    cancel: Arc<AtomicBool>,
) -> Result<String, String> {
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("Failed setting OAuth listener non-blocking: {e}"))?;
    let started = Instant::now();

    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("OAuth sign-in cancelled by user.".to_string());
        }
        if started.elapsed() > timeout {
            return Err("OAuth sign-in timed out waiting for browser redirect.".to_string());
        }
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                let mut buf = [0u8; 8192];
                let n = stream.read(&mut buf).unwrap_or(0);
                let text = String::from_utf8_lossy(&buf[..n]);
                // Ignore browser favicon probes.
                if text.starts_with("GET /favicon.ico") {
                    let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    continue;
                }
                match parse_oauth_callback_request(&text) {
                    Ok((code, state)) => {
                        if let Some(exp) = expected_state {
                            if state.as_deref() != Some(exp) {
                                write_oauth_http_response(
                                    &mut stream,
                                    false,
                                    "OAuth state mismatch; please retry sign-in from Arunika.",
                                );
                                return Err("OAuth CSRF state mismatch.".to_string());
                            }
                        }
                        write_oauth_http_response(
                            &mut stream,
                            true,
                            "Authorization received cleanly.",
                        );
                        return Ok(code);
                    }
                    Err(e) => {
                        write_oauth_http_response(&mut stream, false, &e);
                        return Err(e);
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(err) => {
                return Err(format!("OAuth callback socket error: {err}"));
            }
        }
    }
}

/// Exchange an OpenRouter OAuth PKCE code for a user-scoped OpenRouter API key.
pub fn exchange_openrouter_code(
    exchange_url: &str,
    code: &str,
    verifier: &str,
) -> Result<String, String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(30)))
        .http_status_as_error(false)
        .build()
        .into();

    let payload = serde_json::json!({
        "code": code,
        "code_verifier": verifier,
        "code_challenge_method": "S256"
    })
    .to_string();

    let mut resp = agent
        .post(exchange_url)
        .header("Content-Type", "application/json")
        .send(payload.as_bytes())
        .map_err(|e| format!("OpenRouter token exchange HTTP error: {e}"))?;
    let status = resp.status().as_u16();
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("OpenRouter exchange body error: {e}"))?;
    if !(200..300).contains(&status) {
        return Err(format!(
            "OpenRouter token exchange failed (HTTP {status}): {body}"
        ));
    }
    let val: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("Invalid OpenRouter JSON: {e}"))?;
    val.get("key")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "OpenRouter exchange response omitted 'key'".to_string())
}

/// Exchange a Google OAuth 2.0 PKCE authorization code for a short-lived Bearer access token.
pub fn exchange_google_code(
    token_url: &str,
    client_id: &str,
    redirect_uri: &str,
    code: &str,
    verifier: &str,
) -> Result<String, String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(30)))
        .http_status_as_error(false)
        .build()
        .into();

    let form = format!(
        "client_id={}&redirect_uri={}&code={}&code_verifier={}&grant_type=authorization_code",
        pct(client_id.trim()),
        pct(redirect_uri),
        pct(code),
        pct(verifier),
    );
    let mut resp = agent
        .post(token_url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .send(form.as_bytes())
        .map_err(|e| format!("Google token exchange HTTP error: {e}"))?;
    let status = resp.status().as_u16();
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Google token body error: {e}"))?;
    if !(200..300).contains(&status) {
        return Err(format!("Google token exchange failed (HTTP {status}): {body}"));
    }
    let val: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("Invalid Google token JSON: {e}"))?;
    val.get("access_token")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "Google token response omitted 'access_token'".to_string())
}

/// Start an interactive OpenRouter browser OAuth PKCE flow in the background.
/// Returns `(auth_url_to_display, receiver_for_final_api_key)`.
pub fn start_openrouter_oauth_pkce(
    cancel: Arc<AtomicBool>,
) -> Result<(String, Receiver<Result<String, String>>), String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Failed opening localhost OAuth callback port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed reading OAuth port: {e}"))?
        .port();
    let callback_url = format!("http://127.0.0.1:{port}/callback");
    let pkce = PkcePair::generate();
    let auth_url = build_openrouter_auth_url(&callback_url, &pkce);

    let _ = webbrowser::open(&auth_url);
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let res = wait_for_oauth_callback(listener, None, Duration::from_secs(180), cancel)
            .and_then(|code| exchange_openrouter_code(OPENROUTER_EXCHANGE_URL, &code, &pkce.verifier));
        let _ = tx.send(res);
    });
    Ok((auth_url, rx))
}

/// Start an interactive Google OAuth 2.0 PKCE flow for Gemini in the background.
pub fn start_google_oauth_pkce(
    client_id: String,
    cancel: Arc<AtomicBool>,
) -> Result<(String, Receiver<Result<String, String>>), String> {
    if client_id.trim().is_empty() {
        return Err("Enter your Google Desktop OAuth Client ID before signing in.".to_string());
    }
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Failed opening localhost OAuth callback port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed reading OAuth port: {e}"))?
        .port();
    let redirect_uri = format!("http://127.0.0.1:{port}/callback");
    let pkce = PkcePair::generate();
    let auth_url = build_google_auth_url(&client_id, &redirect_uri, &pkce);

    let _ = webbrowser::open(&auth_url);
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let res = wait_for_oauth_callback(
            listener,
            Some(&pkce.state),
            Duration::from_secs(180),
            cancel,
        )
        .and_then(|code| {
            exchange_google_code(
                GOOGLE_TOKEN_URL,
                &client_id,
                &redirect_uri,
                &code,
                &pkce.verifier,
            )
        });
        let _ = tx.send(res);
    });
    Ok((auth_url, rx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc7636_s256_challenge_matches_known_vector() {
        // RFC 7636 Appendix B test vector:
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        assert_eq!(
            s256_challenge(verifier),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }

    #[test]
    fn memory_credential_store_crud_works() {
        let store = MemoryCredentialStore::new();
        let target = cred_target(ProviderId::AnthropicClaude);
        assert!(!store.has_secret(&target));
        store.save_secret(&target, "sk-ant-test-123").unwrap();
        assert!(store.has_secret(&target));
        assert_eq!(store.load_secret(&target).unwrap().as_deref(), Some("sk-ant-test-123"));
        store.delete_secret(&target).unwrap();
        assert!(!store.has_secret(&target));
    }

    #[cfg(windows)]
    #[test]
    fn windows_credential_manager_roundtrip() {
        let store = WindowsCredentialStore;
        let target = format!("ArunikaRender/Test/Phase5_{}", std::process::id());
        let _ = store.delete_secret(&target);
        store.save_secret(&target, "arunika_test_secret_xyz").unwrap();
        assert!(store.has_secret(&target));
        assert_eq!(
            store.load_secret(&target).unwrap().as_deref(),
            Some("arunika_test_secret_xyz")
        );
        store.delete_secret(&target).unwrap();
        assert_eq!(store.load_secret(&target).unwrap(), None);
    }

    #[test]
    fn loopback_oauth_callback_and_openrouter_exchange_work() {
        let cb_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cb_port = cb_listener.local_addr().unwrap().port();
        let cancel = Arc::new(AtomicBool::new(false));
        let pkce = PkcePair::generate();
        let verifier_clone = pkce.verifier.clone();
        let state_clone = pkce.state.clone();

        // Mock OpenRouter token exchange endpoint on localhost.
        let mock_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mock_port = mock_listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let (mut s, _) = mock_listener.accept().unwrap();
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            loop {
                match s.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        let text = String::from_utf8_lossy(&buf);
                        if let Some(hdr_end) = text.find("\r\n\r\n") {
                            let cl = text[..hdr_end]
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    if k.eq_ignore_ascii_case("content-length") {
                                        v.trim().parse::<usize>().ok()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0);
                            if buf.len() >= hdr_end + 4 + cl {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let req = String::from_utf8_lossy(&buf);
            assert!(req.contains("\"code\":\"auth_code_99\""));
            assert!(req.contains(&format!("\"code_verifier\":\"{verifier_clone}\"")));
            let body = r#"{"key":"sk-or-v1-mocked-key"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes());
        });

        let wait_handle = std::thread::spawn(move || {
            wait_for_oauth_callback(
                cb_listener,
                Some(&state_clone),
                Duration::from_secs(5),
                cancel,
            )
        });

        // Simulate browser redirect hitting the ephemeral localhost listener.
        let mut client = std::net::TcpStream::connect(("127.0.0.1", cb_port)).unwrap();
        let get_req = format!(
            "GET /callback?code=auth_code_99&state={} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            pkce.state
        );
        client.write_all(get_req.as_bytes()).unwrap();

        let code = wait_handle.join().unwrap().unwrap();
        assert_eq!(code, "auth_code_99");
        let exchange_url = format!("http://127.0.0.1:{mock_port}/api/v1/auth/keys");
        let api_key = exchange_openrouter_code(&exchange_url, &code, &pkce.verifier).unwrap();
        assert_eq!(api_key, "sk-or-v1-mocked-key");
    }

    #[test]
    fn file_vault_roundtrip_save_load_overwrite_delete() {
        let dir = std::env::temp_dir().join(format!("arunika_vault_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let vault = dir.join("vault.json");

        assert_eq!(file_vault_load(&vault, "ArunikaRender/AI/openrouter").unwrap(), None);
        file_vault_save(&vault, "ArunikaRender/AI/openrouter", "secret-1").unwrap();
        assert_eq!(
            file_vault_load(&vault, "ArunikaRender/AI/openrouter").unwrap(),
            Some("secret-1".to_string())
        );

        file_vault_save(&vault, "ArunikaRender/AI/openrouter", "secret-2").unwrap();
        file_vault_save(&vault, "ArunikaRender/AI/gemini", "gem-key").unwrap();
        assert_eq!(
            file_vault_load(&vault, "ArunikaRender/AI/openrouter").unwrap(),
            Some("secret-2".to_string())
        );

        file_vault_delete(&vault, "ArunikaRender/AI/openrouter").unwrap();
        assert_eq!(file_vault_load(&vault, "ArunikaRender/AI/openrouter").unwrap(), None);
        assert_eq!(
            file_vault_load(&vault, "ArunikaRender/AI/gemini").unwrap(),
            Some("gem-key".to_string())
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
