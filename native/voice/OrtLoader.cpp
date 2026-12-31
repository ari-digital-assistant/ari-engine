#include "OrtLoader.h"

#ifdef _WIN32
#include <windows.h>

#include <string>
#else
#include <dlfcn.h>
#endif

#include "Logging.h"

static constexpr char LOG_TAG[] = "OrtLoader";

using GetApiBase = const OrtApiBase*(ORT_API_CALL*)();

#ifdef _WIN32
/**
 * The onnxruntime.dll beside this library. By its bare name Windows could find
 * its own instead: System32 has an older one.
 */
static GetApiBase findGetApiBase() {
    HMODULE self = nullptr;
    GetModuleHandleExW(
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        reinterpret_cast<LPCWSTR>(&findGetApiBase), &self);
    std::wstring path(32768, L'\0');  // the longest path Windows has
    path.resize(GetModuleFileNameW(self, path.data(), static_cast<DWORD>(path.size())));
    path.replace(path.rfind(L'\\') + 1, std::wstring::npos, L"onnxruntime.dll");
    HMODULE library = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (library == nullptr) {
        LOGE(LOG_TAG, "Could not load onnxruntime.dll: error %lu", GetLastError());
        return nullptr;
    }
    return reinterpret_cast<GetApiBase>(GetProcAddress(library, "OrtGetApiBase"));
}
#else
static GetApiBase findGetApiBase() {
    void* library = dlopen("libonnxruntime.so", RTLD_NOW);
    if (library == nullptr) {
        LOGE(LOG_TAG, "Could not load libonnxruntime.so: %s", dlerror());
        return nullptr;
    }
    return reinterpret_cast<GetApiBase>(dlsym(library, "OrtGetApiBase"));
}
#endif

/**
 * The ONNX Runtime sherpa-onnx comes with, which the app already ships. Loaded
 * rather than linked so the build needs only its headers, and a second copy of
 * the runtime never reaches the app. Its version can move with sherpa-onnx;
 * any runtime at least as new as the headers serves ORT_API_VERSION.
 */
static const OrtApi* loadOrtApi() {
    GetApiBase getApiBase = findGetApiBase();
    if (getApiBase == nullptr) {
        LOGE(LOG_TAG, "No OrtGetApiBase");
        return nullptr;
    }
    const OrtApi* api = getApiBase()->GetApi(ORT_API_VERSION);
    if (api == nullptr) {
        LOGE(LOG_TAG, "ONNX Runtime %s is older than API version %d",
             getApiBase()->GetVersionString(), ORT_API_VERSION);
    }
    return api;
}

const OrtApi* ariOrtApi() {
    static const OrtApi* api = loadOrtApi();
    return api;
}
