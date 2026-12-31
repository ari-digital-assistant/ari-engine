//! Binding C libraries that Ari opens at run time rather than links: LiteRT-LM,
//! the voice engines, and sherpa-onnx's C API. Each is declared once with
//! [`c_api!`], which loads every function it names together, so a library
//! missing one fails as a whole when it is opened rather than at the first call.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

pub use libloading;
use libloading::Library;

/// Opens the library at `path`, or without one the library the loader finds
/// by `file_name`. The error names the file and says why it wouldn't open.
///
/// # Safety
///
/// As for [`Library::new`]: opening a library runs its initialisers.
pub unsafe fn open(path: Option<&PathBuf>, file_name: OsString) -> Result<Library, String> {
    // SAFETY: the caller vouches for the library.
    let library = match path {
        Some(path) => unsafe { open_at(path) },
        None => unsafe { Library::new(&file_name) },
    };
    library.map_err(|e| {
        let file = path.map_or(file_name.as_os_str(), |p| p.as_os_str());
        format!("can't open {}: {e}", file.to_string_lossy())
    })
}

#[cfg(not(windows))]
unsafe fn open_at(path: &Path) -> Result<Library, libloading::Error> {
    // SAFETY: the caller vouches for the library.
    unsafe { Library::new(path) }
}

/// Takes the libraries it needs from its own folder too. Windows would look
/// beside the program and then in System32, which has an older ONNX Runtime.
#[cfg(windows)]
unsafe fn open_at(path: &Path) -> Result<Library, libloading::Error> {
    use libloading::os::windows;
    // The flag needs a full path with no forward slashes.
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    // SAFETY: the caller vouches for the library.
    unsafe { windows::Library::load_with_flags(&path, windows::LOAD_WITH_ALTERED_SEARCH_PATH) }.map(Into::into)
}

/// Declares a library's C functions and loads them all at once.
///
/// ```ignore
/// ari_native::c_api! {
///     struct Api in "litert-lm", prefix "litert_lm_" {
///         engine_delete: fn(*mut c_void);
///     }
/// }
/// ```
///
/// Each field is the C name without its prefix. `Api::bind` takes the opened
/// library and returns the table, or which function was missing.
#[macro_export]
macro_rules! c_api {
    (
        $(#[$meta:meta])*
        $vis:vis struct $api:ident in $library:literal, prefix $prefix:literal {
            $($name:ident: fn($($arg:ty),*) $(-> $ret:ty)?;)*
        }
    ) => {
        $(#[$meta])*
        $vis struct $api {
            $($name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
            _library: $crate::libloading::Library,
        }

        impl $api {
            /// SAFETY: `library` must be the library this table describes,
            /// whose functions have the signatures above.
            unsafe fn bind(library: $crate::libloading::Library) -> Result<Self, String> {
                $(
                    // SAFETY: the caller vouches for the signature.
                    let $name = *unsafe {
                        library.get::<unsafe extern "C" fn($($arg),*) $(-> $ret)?>(
                            concat!($prefix, stringify!($name)),
                        )
                    }
                    .map_err(|e| format!(concat!($library, " has no ", $prefix, "{}: {}"), stringify!($name), e))?;
                )*
                Ok($api { $($name,)* _library: library })
            }
        }
    };
}
