// The resident worker for Cohere Transcribe, on transcribe.cpp.
//
// Speaks exactly the protocol of ../worker.cpp, so ResidentWorker drives
// either one: WFW1/WFW2 requests in on stdin, WFR1 responses out on stdout.
// Arguments: MODEL THREADS GPU(0/1) [FLASH_ATTN(0/1) [cohere]]. The flash
// attention flag is accepted and ignored: transcribe.cpp picks its own.
//
// Of a request it reads the language, the prompt and the PCM. Cohere decodes
// greedily, so beam, best-of, temperature and the no-speech threshold have
// nothing to set; a language Cohere does not know (or "auto") runs it in its
// own auto mode instead of failing the pass.
#include "transcribe.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#endif

static bool read_exact(void * data, size_t size) {
    auto * bytes = static_cast<unsigned char *>(data);
    while (size) {
        size_t n = std::fread(bytes, 1, size, stdin);
        if (!n) return false;
        bytes += n;
        size -= n;
    }
    return true;
}

static uint32_t u32(const unsigned char * p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

static float f32(const unsigned char * p) {
    uint32_t bits = u32(p);
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

static void engine_log(transcribe_log_level level, const char * text, void *) {
    if (level == TRANSCRIBE_LOG_LEVEL_DEBUG) return;
    std::fputs(text, stderr);
    if (level != TRANSCRIBE_LOG_LEVEL_CONT && level != TRANSCRIBE_LOG_LEVEL_NONE &&
        (!*text || text[std::strlen(text) - 1] != '\n'))
        std::fputc('\n', stderr);
}

static void reply(const std::string & text, uint32_t status = 0) {
    uint32_t size = uint32_t(text.size());
    unsigned char header[12] = {'W', 'F', 'R', '1'};
    for (int i = 0; i < 4; ++i) {
        header[4 + i] = (size >> (8 * i)) & 255;
        header[8 + i] = (status >> (8 * i)) & 255;
    }
    if (std::fwrite(header, 1, sizeof(header), stdout) != sizeof(header) ||
        std::fwrite(text.data(), 1, text.size(), stdout) != text.size() ||
        std::fflush(stdout)) throw std::runtime_error("response pipe closed");
}

// The text of a finished run. A decode that ran out of budget or started
// looping still carries everything before that point; dictation keeps it.
static bool decoded(transcribe_status status) {
    return status == TRANSCRIBE_OK || status == TRANSCRIBE_ERR_OUTPUT_TRUNCATED ||
           status == TRANSCRIBE_ERR_OUTPUT_REPETITION;
}

static std::string trim(const char * text) {
    std::string out = text ? text : "";
    size_t start = out.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    return out.substr(start, out.find_last_not_of(" \t\r\n") - start + 1);
}

// Prefer a discrete GPU, and on a machine with an NVIDIA card that one: an
// Intel iGPU enumerated first must not get a 2B model.
static transcribe_device_t pick_gpu() {
    transcribe_device_t first_discrete = nullptr;
    for (int i = 0; i < transcribe_device_count(); ++i) {
        transcribe_device_t dev = transcribe_device_get(i);
        transcribe_device_info info;
        transcribe_device_info_init(&info);
        if (transcribe_device_get_info(dev, &info) != TRANSCRIBE_OK) continue;
        if (!info.kind || std::strcmp(info.kind, "vulkan")) continue;
        std::fprintf(stderr, "worker: vulkan device %d: %s\n", i,
                     info.description ? info.description : "?");
        if (info.device_type != TRANSCRIBE_DEVICE_TYPE_GPU) continue;
        if (info.description && std::strstr(info.description, "NVIDIA")) return dev;
        if (!first_discrete) first_discrete = dev;
    }
    return first_discrete;
}

static int run(const std::vector<std::string> & args) {
    if (args.size() == 2 && args[1] == "--help") {
        std::fprintf(stderr, "whisper-flow-cohere-worker MODEL THREADS GPU(0/1) [FLASH_ATTN(0/1) [cohere]]\n");
        return 0;
    }
    if (args.size() < 4 || args.size() > 6) return 2;
    if (args.size() == 6 && args[5] != "cohere") return 2;
    int threads = std::stoi(args[2]);
    if (threads < 1 || threads > 64) return 2;
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif
    transcribe_log_set(engine_log, nullptr);
    const bool gpu = args[3] == "1";
    transcribe_model_load_params load;
    transcribe_model_load_params_init(&load);
    load.backend = TRANSCRIBE_BACKEND_CPU;
    if (gpu) {
        load.backend = TRANSCRIBE_BACKEND_VULKAN;
        load.device = pick_gpu();
        if (!load.device) {
            reply("No Vulkan GPU is available", 1);
            return 3;
        }
    }
    std::fprintf(stderr, "worker: loading cohere model\n");
    // UTF-8 path: transcribe.cpp opens it with the wide API on Windows.
    transcribe_model * raw_model = nullptr;
    transcribe_status st = transcribe_model_load_file(args[1].c_str(), &load, &raw_model);
    std::unique_ptr<transcribe_model, decltype(&transcribe_model_free)> model(raw_model, transcribe_model_free);
    if (st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "worker: load failed: %s\n", transcribe_status_string(st));
        reply("Could not load the speech model", 1);
        return 3;
    }
    const char * backend = transcribe_model_backend(model.get());
    std::fprintf(stderr, "worker: %s on %s\n", transcribe_model_variant_string(model.get()),
                 backend ? backend : "?");
    if (gpu && (!backend || !std::strstr(backend, "ulkan"))) {
        reply("Could not load the speech model on the GPU", 1);
        return 3;
    }
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    sp.n_threads = threads;
    transcribe_session * raw_session = nullptr;
    st = transcribe_session_init(model.get(), &sp, &raw_session);
    // Declared after the model, so it is freed first: a session borrows it.
    std::unique_ptr<transcribe_session, decltype(&transcribe_session_free)> session(raw_session, transcribe_session_free);
    if (st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "worker: session failed: %s\n", transcribe_status_string(st));
        reply("Could not load the speech model", 1);
        return 3;
    }
    const bool takes_prompt = transcribe_model_supports(model.get(), TRANSCRIBE_FEATURE_CONTEXT_PROMPT);
    auto decode = [&](const float * pcm, int samples, const std::string & language,
                      const std::string & prompt) -> transcribe_status {
        transcribe_run_params p;
        transcribe_run_params_init(&p);
        p.timestamps = TRANSCRIBE_TIMESTAMPS_NONE;
        // Dictation, not a court record: drop the "um"s, repeats and false
        // starts, as the user would have if they had typed it.
        p.transcript_style = TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN;
        p.language = language.empty() || language == "auto" ? nullptr : language.c_str();
        p.prompt = takes_prompt && !prompt.empty() ? prompt.c_str() : nullptr;
        transcribe_status s = transcribe_run(session.get(), pcm, samples, &p);
        if (s == TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE && p.language) {
            p.language = nullptr;
            s = transcribe_run(session.get(), pcm, samples, &p);
        }
        return s;
    };
    // Vulkan compiles pipelines on first use. Pay that cost before READY,
    // rather than letting the first live pass hit its short timeout. Never
    // publish warmup text.
    std::vector<float> silence(16000, 0.0f);
    st = decode(silence.data(), int(silence.size()), "en", "");
    if (!decoded(st)) {
        std::fprintf(stderr, "worker: warmup failed: %s\n", transcribe_status_string(st));
        reply("Speech worker warmup failed", 1);
        return 3;
    }
    reply(gpu ? "READY GPU" : "READY CPU");
    for (;;) {
        std::array<unsigned char, 44> h{};
        if (!read_exact(h.data(), 40)) return 0;
        const bool v2 = !std::memcmp(h.data(), "WFW2", 4);
        if (!v2 && std::memcmp(h.data(), "WFW1", 4)) return 4;
        if (v2 && !read_exact(h.data() + 40, 4)) return 0;
        const float temperature_inc = v2 ? f32(h.data() + 40) : 0.2f;
        if (!std::isfinite(temperature_inc) || temperature_inc < 0 || temperature_inc > 1) return 4;
        uint32_t samples = u32(h.data() + 4), beam = u32(h.data() + 8);
        uint32_t best = u32(h.data() + 12), suppress = u32(h.data() + 16);
        uint32_t context = u32(h.data() + 20), langlen = u32(h.data() + 24);
        uint32_t promptlen = u32(h.data() + 28);
        float temperature = f32(h.data() + 32), threshold = f32(h.data() + 36);
        if (!samples || samples > 16000 * 600 || beam < 1 || beam > 16 ||
            best < 1 || best > 16 || suppress > 1 || context > 1500 ||
            langlen > 32 || promptlen > 65536 || !std::isfinite(temperature) ||
            temperature < 0 || temperature > 1 || !std::isfinite(threshold) ||
            threshold < 0 || threshold > 1) return 4;
        std::string language(langlen, '\0'), prompt(promptlen, '\0');
        std::vector<float> pcm(samples);
        if (!read_exact(language.data(), langlen) || !read_exact(prompt.data(), promptlen) ||
            !read_exact(pcm.data(), pcm.size() * sizeof(float))) return 4;
        if (std::any_of(pcm.begin(), pcm.end(), [](float v) { return !std::isfinite(v); })) return 4;
        // Shorter than two frame hops is refused outright: that is silence.
        if (samples < 320) {
            reply("");
            continue;
        }
        st = decode(pcm.data(), int(samples), language, prompt);
        if (!decoded(st)) {
            std::fprintf(stderr, "worker: decode failed: %s\n", transcribe_status_string(st));
            reply("Speech decode failed", 1);
            continue;
        }
        reply(trim(transcribe_full_text(session.get())));
    }
}

#ifdef _WIN32
int wmain(int argc, wchar_t ** argv) {
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i) {
        int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1, nullptr, 0, nullptr, nullptr);
        if (!size) return 2;
        std::string value(size, '\0');
        WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1, value.data(), size, nullptr, nullptr);
        value.pop_back();
        args.push_back(value);
    }
#else
int main(int argc, char ** argv) {
    std::vector<std::string> args(argv, argv + argc);
#endif
    try { return run(args); }
    catch (const std::exception & e) {
        std::fprintf(stderr, "worker: %s\n", e.what());
        return 5;
    }
}
