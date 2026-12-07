#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define FIT_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#if defined(__GNUC__) || defined(__clang__)
#include <immintrin.h>
#endif
#endif

namespace {

struct IsaFlags {
    bool avx2 = false;
    bool fma = false;
    bool avx_vnni = false;
    bool avx512f = false;
    bool avx512_vnni = false;
    bool avx512_bf16 = false;
    bool amx = false;
    bool asimd = false;
};

#if defined(FIT_X86)
void cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    for (int i = 0; i < 4; ++i) out[i] = static_cast<uint32_t>(regs[i]);
#else
    __cpuid_count(leaf, subleaf, out[0], out[1], out[2], out[3]);
#endif
}

uint64_t xgetbv0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}

IsaFlags detect_isa() {
    IsaFlags f;
    uint32_t r[4] = {0, 0, 0, 0};
    cpuid_query(0, 0, r);
    uint32_t max_leaf = r[0];
    if (max_leaf < 1) return f;

    cpuid_query(1, 0, r);
    bool osxsave = (r[2] & (1u << 27)) != 0;
    bool avx_cpu = (r[2] & (1u << 28)) != 0;
    bool fma_cpu = (r[2] & (1u << 12)) != 0;
    if (!osxsave || !avx_cpu) return f;

    uint64_t xcr0 = xgetbv0();
    bool os_ymm = (xcr0 & 0x6) == 0x6;
    bool os_zmm = (xcr0 & 0xE6) == 0xE6;
    bool os_amx = (xcr0 & (0x3ULL << 17)) == (0x3ULL << 17);
    if (!os_ymm) return f;

    f.fma = fma_cpu;
    if (max_leaf >= 7) {
        uint32_t r70[4] = {0, 0, 0, 0};
        cpuid_query(7, 0, r70);
        f.avx2 = (r70[1] & (1u << 5)) != 0;
        if (os_zmm) {
            f.avx512f = (r70[1] & (1u << 16)) != 0;
            f.avx512_vnni = (r70[2] & (1u << 11)) != 0;
        }
        if (os_amx) {
            bool amx_tile = (r70[3] & (1u << 24)) != 0;
            bool amx_int8 = (r70[3] & (1u << 25)) != 0;
            bool amx_bf16 = (r70[3] & (1u << 22)) != 0;
            f.amx = amx_tile && (amx_int8 || amx_bf16);
        }
        if (r70[0] >= 1) {
            uint32_t r71[4] = {0, 0, 0, 0};
            cpuid_query(7, 1, r71);
            f.avx_vnni = (r71[0] & (1u << 4)) != 0;
            if (os_zmm) {
                f.avx512_bf16 = (r71[0] & (1u << 5)) != 0;
            }
        }
    }
    return f;
}
#else
IsaFlags detect_isa() {
    IsaFlags f;
#if defined(__aarch64__) || defined(_M_ARM64)
    f.asimd = true;
#endif
    return f;
}
#endif

std::vector<int> detect_physical_core_ids(int fallback_logical) {
    struct CoreEntry {
        uint8_t eff;
        int cpu_id;
    };
    std::vector<CoreEntry> cores;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            DWORD offset = 0;
            while (offset < len) {
                auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
                if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0) {
                    const auto& gm = info->Processor.GroupMask[0];
                    if (gm.Group == 0 && gm.Mask != 0) {
                        int first_bit = 0;
                        uintptr_t m = static_cast<uintptr_t>(gm.Mask);
                        while ((m & 1u) == 0) {
                            m >>= 1;
                            ++first_bit;
                        }
                        cores.push_back({info->Processor.EfficiencyClass, first_bit});
                    }
                }
                if (info->Size == 0) break;
                offset += info->Size;
            }
        }
    }
#elif defined(__linux__)
    std::set<int> seen;
    for (int id = 0; id < std::min(fallback_logical, 256); ++id) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(id) + "/topology/thread_siblings_list";
        std::ifstream f(p);
        if (!f) continue;
        std::string line;
        if (!std::getline(f, line) || line.empty()) continue;
        int leader = std::stoi(line);
        if (seen.insert(leader).second) {
            int eff = 0;
            std::ifstream tf("/sys/devices/system/cpu/cpu" + std::to_string(leader) + "/topology/core_type");
            if (tf) {
                std::string tline;
                if (std::getline(tf, tline) && tline.find("Core") != std::string::npos) eff = 1;
            }
            cores.push_back({static_cast<uint8_t>(eff), leader});
        }
    }
#endif
    if (cores.empty()) {
        int phys = std::max(1, fallback_logical > 1 ? fallback_logical / 2 : 1);
        int stride = fallback_logical >= phys * 2 ? 2 : 1;
        for (int i = 0; i < phys; ++i) {
            cores.push_back({0, i * stride});
        }
    } else {
        std::sort(cores.begin(), cores.end(), [](const CoreEntry& a, const CoreEntry& b) {
            if (a.eff != b.eff) return a.eff > b.eff;
            return a.cpu_id < b.cpu_id;
        });
    }
    std::vector<int> ids;
    ids.reserve(cores.size());
    for (const auto& c : cores) ids.push_back(c.cpu_id);
    return ids;
}

std::string build_hex_mask(const std::vector<int>& core_ids, int count) {
    if (core_ids.empty() || count <= 0) return "";
    int take = std::min<int>(count, static_cast<int>(core_ids.size()));
    int max_bit = 0;
    for (int i = 0; i < take; ++i) {
        if (core_ids[i] >= 0 && core_ids[i] < 256) {
            max_bit = std::max(max_bit, core_ids[i]);
        }
    }
    int n_nibbles = (max_bit / 4) + 1;
    std::vector<uint8_t> nibbles(static_cast<size_t>(n_nibbles), 0);
    for (int i = 0; i < take; ++i) {
        int b = core_ids[i];
        if (b >= 0 && b < 256) {
            nibbles[static_cast<size_t>(b / 4)] |= static_cast<uint8_t>(1u << (b % 4));
        }
    }
    std::string hex = "0x";
    static const char* kHex = "0123456789abcdef";
    for (int i = n_nibbles - 1; i >= 0; --i) {
        hex.push_back(kHex[nibbles[static_cast<size_t>(i)]]);
    }
    return hex;
}

#if defined(FIT_X86) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
uint64_t scan_avx2(const uint8_t* ptr, size_t bytes, int repeats) {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    const size_t step = 128;
    const size_t n = bytes - (bytes % step);
    for (int r = 0; r < repeats; ++r) {
        for (size_t i = 0; i < n; i += step) {
            const auto* p = reinterpret_cast<const __m256i*>(ptr + i);
            acc0 = _mm256_xor_si256(acc0, _mm256_load_si256(p));
            acc1 = _mm256_xor_si256(acc1, _mm256_load_si256(p + 1));
            acc2 = _mm256_xor_si256(acc2, _mm256_load_si256(p + 2));
            acc3 = _mm256_xor_si256(acc3, _mm256_load_si256(p + 3));
        }
    }
    acc0 = _mm256_xor_si256(_mm256_xor_si256(acc0, acc1), _mm256_xor_si256(acc2, acc3));
    alignas(32) uint64_t lanes[4] = {0, 0, 0, 0};
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc0);
    return lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3];
}
#endif

uint64_t scan_scalar(const uint8_t* ptr, size_t bytes, int repeats) {
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    const auto* p = reinterpret_cast<const uint64_t*>(ptr);
    const size_t words = (bytes / sizeof(uint64_t)) & ~size_t(3);
    for (int r = 0; r < repeats; ++r) {
        for (size_t i = 0; i < words; i += 4) {
            a0 ^= p[i];
            a1 ^= p[i + 1];
            a2 ^= p[i + 2];
            a3 ^= p[i + 3];
        }
    }
    return a0 ^ a1 ^ a2 ^ a3;
}

double measure_bw_gbs(const uint8_t* buf, size_t total_bytes, int n_threads, bool use_avx2) {
    const int repeats = 3;
    const size_t slice = (total_bytes / static_cast<size_t>(n_threads)) & ~size_t(127);
    if (slice < 4096) return 0.0;

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<uint64_t> sink{0};

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        const uint8_t* start = buf + static_cast<size_t>(t) * slice;
        workers.emplace_back([&, start]() {
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            uint64_t res = 0;
#if defined(FIT_X86) && (defined(__GNUC__) || defined(__clang__))
            if (use_avx2) {
                res = scan_avx2(start, slice, repeats);
            } else {
                res = scan_scalar(start, slice, repeats);
            }
#else
            (void)use_avx2;
            res = scan_scalar(start, slice, repeats);
#endif
            sink.fetch_xor(res, std::memory_order_relaxed);
        });
    }

    while (ready.load(std::memory_order_acquire) < n_threads) {
        std::this_thread::yield();
    }
    auto t0 = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    for (auto& w : workers) w.join();
    auto t1 = std::chrono::steady_clock::now();

    double sec = std::chrono::duration<double>(t1 - t0).count();
    double bytes_read = static_cast<double>(slice) * static_cast<double>(n_threads) * static_cast<double>(repeats);
    volatile uint64_t keep = sink.load(std::memory_order_relaxed);
    (void)keep;
    return sec > 1e-6 ? (bytes_read / (sec * 1e9)) : 0.0;
}

}  // namespace

int main() {
    auto t_start = std::chrono::steady_clock::now();
    int logical = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    std::vector<int> core_ids = detect_physical_core_ids(logical);
    int physical = std::max(1, static_cast<int>(core_ids.size()));
    IsaFlags isa = detect_isa();

    const size_t buf_bytes = 32ULL * 1024ULL * 1024ULL;
    auto* buf = static_cast<uint8_t*>(::operator new(buf_bytes, std::align_val_t(64)));
    for (size_t i = 0; i < buf_bytes; i += 64) {
        buf[i] = static_cast<uint8_t>((i >> 6) & 0xFF);
    }

    std::vector<int> candidates;
    for (int t : {1, 2, 4, 6, 8, 12, 16, 24, 32}) {
        if (t <= physical) candidates.push_back(t);
    }
    if (candidates.empty() || candidates.back() != physical) {
        candidates.push_back(physical);
    }

    double peak_bw = 0.0;
    std::vector<std::pair<int, double>> samples;
    (void)measure_bw_gbs(buf, buf_bytes, std::min(2, physical), isa.avx2);
    for (int t : candidates) {
        double b0 = measure_bw_gbs(buf, buf_bytes, t, isa.avx2);
        double b1 = measure_bw_gbs(buf, buf_bytes, t, isa.avx2);
        double b2 = measure_bw_gbs(buf, buf_bytes, t, isa.avx2);
        double arr[3] = {b0, b1, b2};
        std::sort(arr, arr + 3);
        double bw = arr[1];
        samples.emplace_back(t, bw);
        if (bw > peak_bw) peak_bw = bw;
    }
    ::operator delete(buf, std::align_val_t(64));

    int opt_decode = physical;
    int min_decode = std::min(physical, std::max(4, physical / 2));
    for (const auto& kv : samples) {
        if (kv.first >= min_decode && kv.second >= peak_bw * 0.97) {
            opt_decode = kv.first;
            break;
        }
    }
    int opt_batch = physical;
    std::string decode_mask = build_hex_mask(core_ids, opt_decode);
    std::string batch_mask = build_hex_mask(core_ids, opt_batch);

    std::vector<std::string> isa_list;
    if (isa.avx2) isa_list.emplace_back("avx2");
    if (isa.fma) isa_list.emplace_back("fma");
    if (isa.avx_vnni) isa_list.emplace_back("avx_vnni");
    if (isa.avx512f) isa_list.emplace_back("avx512f");
    if (isa.avx512_vnni) isa_list.emplace_back("avx512_vnni");
    if (isa.avx512_bf16) isa_list.emplace_back("avx512_bf16");
    if (isa.amx) isa_list.emplace_back("amx");
    if (isa.asimd) isa_list.emplace_back("asimd");

    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t_start)
                  .count();

    std::printf("{\"physical_cores\":%d,\"logical_cores\":%d,\"isa\":[", physical, logical);
    for (size_t i = 0; i < isa_list.size(); ++i) {
        std::printf("\"%s\"%s", isa_list[i].c_str(), (i + 1 < isa_list.size()) ? "," : "");
    }
    std::printf(
        "],\"mem_bw_gbs\":%.2f,\"optimal_decode_threads\":%d,\"optimal_batch_threads\":%d,"
        "\"decode_cpu_mask\":\"%s\",\"batch_cpu_mask\":\"%s\",\"probe_ms\":%lld}\n",
        peak_bw,
        opt_decode,
        opt_batch,
        decode_mask.c_str(),
        batch_mask.c_str(),
        static_cast<long long>(ms));
    return 0;
}
