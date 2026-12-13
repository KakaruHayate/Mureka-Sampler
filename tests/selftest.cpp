// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Contract self-test. Deliberately needs no model weights, so CI can run it on a
// machine with no GPU and no 1.4 GB download. It covers the parts of the contract that
// have actually broken before or that the API depends on:
//
//   * the mel2note frame count must follow a plain left-to-right float sum
//     (this is the regression test for the off-by-one frame bug -- the fixture below
//     gives 49 frames naively and 50 with compensated summation, so reintroducing
//     compensation fails here instead of silently shipping)
//   * WAV round-trip, mono downmix and resampling
//   * JSON parse/dump semantics the API relies on
//   * the C ABI surface: version, manifest, and failure being reported as JSON
#include <cstdint>
#include "conditioning.h"
#include "json.h"
#include "svs_capi.h"
#include "wavio.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failed = 0;
int g_checked = 0;

void check(bool ok, const char * what) {
    ++g_checked;
    if (!ok) {
        ++g_failed;
        std::printf("  FAIL  %s\n", what);
    } else {
        std::printf("  ok    %s\n", what);
    }
}

void check_near(double a, double b, double eps, const char * what) {
    const bool ok = std::fabs(a - b) <= eps;
    ++g_checked;
    if (!ok) {
        ++g_failed;
        std::printf("  FAIL  %s (%.17g vs %.17g)\n", what, a, b);
    } else {
        std::printf("  ok    %s\n", what);
    }
}

// ---------------------------------------------------------------------------
// Frame count: the fixture has ten 0.1 s notes. A plain left-to-right double
// accumulation gives 0.9999999999999999 -> int(49.99999999999999) = 49 frames.
// Compensated summation (CPython >= 3.12, or our old bug) gives exactly 1.0 -> 50.
// The reference implementation runs Python 3.10, so 49 is correct.
// ---------------------------------------------------------------------------
void test_frame_count() {
    std::printf("frame count (mel2note length)\n");
    svs::Segment seg;
    // Alternate two phonemes so the upstream merge step cannot merge the notes and
    // change the duration list we depend on.
    seg.phoneme = "<SP>";
    seg.note_pitch = "0";
    seg.note_type = "1";
    seg.duration = "0.1";
    for (int i = 0; i < 9; ++i) {
        seg.phoneme += (i % 2 == 0) ? " zh_a" : " zh_b";
        seg.note_pitch += " 60";
        seg.note_type += " 2";
        seg.duration += " 0.1";
    }

    std::map<std::string, int32_t> phones;
    phones["<PAD>"] = 0;
    phones["<SP>"] = 1;
    phones["<BOW>"] = 2;
    phones["<EOW>"] = 3;
    phones["zh_a"] = 4;
    phones["zh_b"] = 5;

    const svs::Score s = svs::build_score(seg, phones);

    // Independent reference: plain accumulation, then the upstream expression.
    double naive = 0.0;
    for (int i = 0; i < 10; ++i) naive += 0.1;
    const int64_t expect = static_cast<int64_t>(naive * svs::kSampleRate / svs::kHop);

    check_near(naive, 0.9999999999999999, 1e-18, "fixture: naive sum is 0.9999999999999999");
    check(expect == 49, "fixture: naive reference gives 49 frames");
    check(s.frames == 49, "build_score follows plain summation (49), not compensation (50)");
    check(s.frames == expect, "build_score frames == reference frames");
    check(static_cast<int64_t>(s.mel2note.size()) == s.frames, "mel2note length == frames");
}

void test_json() {
    std::printf("json\n");
    const std::string src =
        R"({"a":1,"b":[true,null,"x\ny"],"c":{"d":-2.5},"e":"\u4e2d"})";
    std::string err;
    svs::Json j = svs::Json::parse(src, &err);
    check(j.is_object(), "parses an object");
    check(j["a"].as_int() == 1, "integer field");
    check(j["b"].at(0).as_bool(), "array bool");
    check(j["b"].at(1).is_null(), "array null");
    check(j["b"].at(2).as_string() == "x\ny", "string escape \\n");
    check_near(j["c"]["d"].as_number(), -2.5, 1e-12, "nested number");
    check(j["e"].as_string() == "\xe4\xb8\xad", "\\u escape becomes UTF-8");
    check(!j.has("missing"), "missing key reports absent");
    check(j["missing"].is_null(), "missing key reads as null");

    svs::Json rebuilt = svs::Json::parse(j.dump(), &err);
    check(rebuilt.dump() == j.dump(), "dump/parse round-trips");

    svs::Json bad = svs::Json::parse("{oops", &err);
    check(bad.is_null() && !err.empty(), "malformed json reports an error");

    svs::Json o = svs::Json::object();
    o.set("v", svs::Json::num(1e300));
    check(o.dump().find("1e+300") != std::string::npos || o.dump().find("1e300") != std::string::npos,
          "large numbers dump in exponent form");
}

void test_wav() {
    std::printf("wav io\n");
    const std::string path = "selftest_tmp.wav";
    std::vector<float> x(1000);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.01f * static_cast<float>(i)) * 0.5f;

    svs::write_wav(path, x, 24000);
    svs::WavData w = svs::load_wav(path);
    check(w.sample_rate == 24000, "sample rate survives the round trip");
    check(w.channels == 1, "channel count is mono");
    check(w.samples.size() == x.size(), "sample count survives the round trip");
    bool same = w.samples.size() == x.size();
    for (size_t i = 0; same && i < x.size(); ++i) same = w.samples[i] == x[i];
    check(same, "F32 samples are bit-exact after the round trip");
    std::remove(path.c_str());

    // mono downmix of an interleaved stereo buffer
    svs::WavData st;
    st.sample_rate = 24000;
    st.channels = 2;
    st.samples = {1.0f, 0.0f, 0.5f, 0.5f, -1.0f, 1.0f};
    svs::WavData mo = svs::to_mono(st);
    check(mo.samples.size() == 3, "downmix keeps one sample per frame");
    check_near(mo.samples[0], 0.5, 1e-9, "downmix averages channels");
    check_near(mo.samples[2], 0.0, 1e-9, "downmix averages negative/positive");

    // resampling: identity at the same rate, and roughly halving 48k -> 24k
    svs::WavData a;
    a.sample_rate = 24000;
    a.channels = 1;
    a.samples.resize(500);
    for (size_t i = 0; i < a.samples.size(); ++i) a.samples[i] = static_cast<float>(i) * 0.001f;
    svs::WavData same_rate = svs::resample(a, 24000);
    check(same_rate.samples.size() == a.samples.size(), "resample is a no-op at the same rate");

    svs::WavData b;
    b.sample_rate = 48000;
    b.channels = 1;
    b.samples.resize(4800);
    for (size_t i = 0; i < b.samples.size(); ++i)
        b.samples[i] = std::sin(2.0 * 3.14159265358979 * 440.0 * static_cast<double>(i) / 48000.0);
    svs::WavData down = svs::resample(b, 24000);
    check_near(static_cast<double>(down.samples.size()), 2400.0, 2.0, "48k->24k halves the length");
    // a 440 Hz tone should survive with its amplitude roughly intact
    double peak = 0.0;
    for (size_t i = 200; i < down.samples.size() - 200; ++i)
        peak = std::max(peak, std::fabs(static_cast<double>(down.samples[i])));
    check_near(peak, 1.0, 0.05, "resampled 440 Hz tone keeps its amplitude");
}

void test_abi() {
    std::printf("c abi\n");
    check(svs_abi_version() == SVS_ABI_VERSION, "reported ABI version matches the header");

    char * mf = svs_manifest();
    check(mf != nullptr, "manifest is non-null");
    if (mf) {
        std::string err;
        svs::Json m = svs::Json::parse(mf, &err);
        check(m.is_object(), "manifest is a JSON object");
        check(m["abi_version"].as_int() == SVS_ABI_VERSION, "manifest carries the ABI version");
        check(m["api"].as_string() == "svs/v1", "manifest names the API version");
        check(m["capabilities"]["cache"].as_bool(), "manifest advertises cache support");
        svs_free_string(mf);
    }

    // Opening with no config must fail as JSON, not crash and not throw.
    char * err = nullptr;
    check(svs_open(nullptr, &err) == nullptr, "open(NULL) returns NULL");
    check(err != nullptr, "open(NULL) reports an error");
    if (err) {
        std::string perr;
        svs::Json e = svs::Json::parse(err, &perr);
        check(e.is_object() && !e["ok"].as_bool(), "error payload has ok=false");
        check(e["error"]["code"].as_string() == "invalid_request", "error carries a code");
        svs_free_string(err);
    }

    // A missing required field must be reported, not crash.
    err = nullptr;
    check(svs_open(R"({"phoneset":"x"})", &err) == nullptr, "open without model fails");
    if (err) { svs_free_string(err); err = nullptr; }

    // Synthesizing on a NULL handle is an error in JSON form.
    char * out = svs_synthesize(nullptr, R"({"api":"svs/v1"})");
    check(out != nullptr, "synthesize(NULL) still returns JSON");
    if (out) {
        std::string perr;
        svs::Json j = svs::Json::parse(out, &perr);
        check(j.is_object() && !j["ok"].as_bool(), "synthesize(NULL) reports failure");
        svs_free_string(out);
    }

    svs_free_string(nullptr);   // must be a no-op
    check(true, "svs_free_string(NULL) is a no-op");
}

} // namespace

int main() {
    std::printf("svs selftest\n");
    test_frame_count();
    test_json();
    test_wav();
    test_abi();
    std::printf("\n%d checks, %d failed\n", g_checked, g_failed);
    return g_failed == 0 ? 0 : 1;
}
