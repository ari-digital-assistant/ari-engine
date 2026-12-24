//! The one way this crate builds an HTTPS client.
//!
//! It trusts the bundled webpki-roots CA set, as every other reqwest client
//! in the engine does. reqwest's own `rustls` setup goes through
//! `rustls-platform-verifier`, which needs JNI initialisation on Android
//! before its first handshake; `ari-skill-loader`'s `tls.rs` has the full
//! story.
//!
//! The `ring` provider is pinned because two providers are linked into the
//! binary and rustls refuses to pick between them.

use std::sync::Arc;

use reqwest::blocking::ClientBuilder;

/// A blocking client builder with the TLS set up. The caller adds its own
/// timeouts and builds it.
pub(crate) fn builder() -> ClientBuilder {
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let tls = rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .with_safe_default_protocol_versions()
        .expect("rustls ring provider supports TLS 1.2 + 1.3")
        .with_root_certificates(roots)
        .with_no_client_auth();
    reqwest::blocking::Client::builder().use_preconfigured_tls(tls)
}
