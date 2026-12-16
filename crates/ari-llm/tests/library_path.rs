//! The library is opened once per process, so this test has a binary of its own.

use std::path::{Path, PathBuf};

use ari_llm::{Accelerator, LlmFallback};

#[test]
fn a_model_loads_through_the_library_the_host_named() {
    let library = PathBuf::from("/nonexistent/ari-test/liblitert-lm.so");
    assert!(ari_llm::set_library_path(library.clone()));
    assert!(!ari_llm::set_library_path(PathBuf::from("liblitert-lm.so")), "only the first call counts");

    let error = match LlmFallback::load(Path::new("/nonexistent/ari-test/model.litertlm"), Accelerator::Cpu) {
        Ok(_) => panic!("loaded without a library"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.starts_with("llm model load failed: can't open /nonexistent/ari-test/liblitert-lm.so: "),
        "{error}"
    );
}
