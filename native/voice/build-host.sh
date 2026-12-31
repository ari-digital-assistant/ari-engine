#!/bin/sh
# Builds ari_voice_native for this machine into target/voice-native/, with
# sherpa-onnx's C API and the ONNX Runtime both load beside it, and espeak-ng
# with its data for Piper voices' phonemes.
# ari-voice's tests load them from there, so run this before `cargo test`
# whenever anything in native/voice changes. The first run downloads TFLite
# Micro, ONNX Runtime's headers, sherpa-onnx and espeak-ng.
# On Windows, run it from Git Bash; it needs Visual Studio's C++ tools.
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
case "$(uname -s)" in
    MINGW*)
        root="$(cygpath --mixed "$root")"
        # Microsoft's compiler, which CMake finds by itself.
        set --
        ;;
    *)
        # Clang, as Android's NDK uses: GCC rejects TFLite Micro's error reporter.
        set -- -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
        ;;
esac
out="$root/target/voice-native"
# Windows counts a DLL as a runtime file, not a library. $<1:...> is just the
# path: without it Visual Studio's projects add a folder named Release.
cmake -S "$root/native/voice" -B "$out/build" "$@" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$out" \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="\$<1:$out>"
# Only the library: the fetched projects bring targets of their own.
cmake --build "$out/build" --config Release --parallel --target ari_voice_native
echo "Built the voice libraries in $out"
