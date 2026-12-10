// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// svs_serve -- resident HTTP/JSON inference service (docs/API.md).
//
// Thin wrapper: the model is opened once through the C ABI and every request goes
// through svs_synthesize. Nothing about synthesis lives here, so the HTTP layer could
// be pointed at any implementation of the same ABI.
#include <utility>
#include "json.h"
#include "svs_capi.h"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "httpd.h"

namespace {

volatile bool g_stop = false;

void on_signal(int) { g_stop = true; }

struct Args {
    std::string model, phoneset, backend = "Vulkan0", bind = "127.0.0.1", root;
    int port = 7701;
    bool allow_absolute = false, disable_coopmat2 = false, deterministic = false, help = false;
};

bool parse_args(int argc, char ** argv, Args * a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        const auto next = [&](const char * def) -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string(def);
        };
        if (k == "--model") a->model = next("");
        else if (k == "--phoneset") a->phoneset = next("");
        else if (k == "--backend") a->backend = next("Vulkan0");
        else if (k == "--bind") a->bind = next("127.0.0.1");
        else if (k == "--port") a->port = std::atoi(next("7701").c_str());
        else if (k == "--root") a->root = next("");
        else if (k == "--allow-absolute") a->allow_absolute = true;
        else if (k == "--disable-coopmat2") a->disable_coopmat2 = true;
        else if (k == "--deterministic") a->deterministic = true;
        else if (k == "--help" || k == "-h") a->help = true;
        else {
            std::fprintf(stderr, "[serve] unknown argument '%s'\n", k.c_str());
            return false;
        }
    }
    if (a->help) return true;
    if (a->model.empty() || a->phoneset.empty()) {
        std::fprintf(stderr, "[serve] --model and --phoneset are required\n");
        return false;
    }
    return true;
}

void usage() {
    std::printf(
        "svs_serve -- resident inference service (API: docs/API.md)\n"
        "\n"
        "  --model <path>          GGUF model (required)\n"
        "  --phoneset <path>       phone_set.json (required)\n"
        "  --backend <name>        ggml backend device (default Vulkan0)\n"
        "  --bind <addr>           listen address (default 127.0.0.1; loopback only)\n"
        "  --port <n>              listen port (default 7701)\n"
        "  --root <dir>            sandbox root for request paths (default cwd)\n"
        "  --allow-absolute        accept absolute paths (off by default)\n"
        "  --disable-coopmat2      slow but maximally conservative Vulkan path\n"
        "  --deterministic         bit-reproducible output (implies --disable-coopmat2)\n"
        "\n"
        "Endpoints: GET /v1/health, POST /v1/synthesize\n");
}

} // namespace

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    Args args;
    if (!parse_args(argc, argv, &args)) { usage(); return 2; }
    if (args.help) { usage(); return 0; }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    // ---- open the model once ----
    svs::Json cfg = svs::Json::object();
    cfg.set("model", svs::Json::str(args.model));
    cfg.set("phoneset", svs::Json::str(args.phoneset));
    cfg.set("backend", svs::Json::str(args.backend));
    if (!args.root.empty()) cfg.set("root", svs::Json::str(args.root));
    cfg.set("allow_absolute", svs::Json::boolean(args.allow_absolute));
    cfg.set("disable_coopmat2", svs::Json::boolean(args.disable_coopmat2));
    cfg.set("deterministic", svs::Json::boolean(args.deterministic));

    char * err = nullptr;
    void * handle = svs_open(cfg.dump().c_str(), &err);
    if (!handle) {
        std::fprintf(stderr, "[serve] open failed: %s\n", err ? err : "(no detail)");
        svs_free_string(err);
        return 1;
    }

    const auto t_start = std::chrono::steady_clock::now();
    long requests = 0;

    const auto handler = [&](const svs::HttpRequest & req) -> svs::HttpResponse {
        auto reply = [&](const svs::Json & j, int status) {
            svs::HttpResponse r;
            r.status = status;
            r.body = j.dump();
            return r;
        };
        const auto bad = [&](const char * code, const std::string & msg) {
            svs::Json j = svs::Json::object();
            j.set("ok", svs::Json::boolean(false));
            svs::Json e = svs::Json::object();
            e.set("code", svs::Json::str(code));
            e.set("message", svs::Json::str(msg));
            j.set("error", std::move(e));
            return reply(j, svs::status_for_code(code));
        };

        if (req.path == "/v1/health" || req.path == "/health") {
            if (req.method != "GET") return bad("invalid_request", "use GET");
            std::string perr;
            char * mf = svs_manifest();
            svs::Json j = svs::Json::parse(mf ? mf : "{}", &perr);
            svs_free_string(mf);
            if (!j.is_object()) j = svs::Json::object();
            j.set("ok", svs::Json::boolean(true));
            j.set("status", svs::Json::str("ready"));
            j.set("model", svs::Json::str(args.model));
            j.set("backend", svs::Json::str(args.backend));
            j.set("root", svs::Json::str(args.root.empty() ? std::string("(cwd)") : args.root));
            j.set("allow_absolute", svs::Json::boolean(args.allow_absolute));
            j.set("deterministic", svs::Json::boolean(args.deterministic || args.disable_coopmat2));
            const double up = std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - t_start).count();
            j.set("uptime_s", svs::Json::num(up));
            j.set("requests", svs::Json::num(static_cast<double>(requests)));
            return reply(j, 200);
        }

        if (req.path == "/v1/synthesize") {
            if (req.method != "POST") return bad("invalid_request", "use POST");
            char * out = svs_synthesize(handle, req.body.c_str());
            if (!out) return bad("internal", "out of memory");
            ++requests;
            std::string perr;
            svs::Json j = svs::Json::parse(out, &perr);
            svs_free_string(out);
            if (!j.is_object()) return bad("internal", "internal: unparsable response");
            if (j["ok"].as_bool()) return reply(j, 200);
            const std::string code = j["error"]["code"].as_string("internal");
            return reply(j, svs::status_for_code(code));
        }

        if (req.path == "/" ) {
            svs::Json j = svs::Json::object();
            j.set("ok", svs::Json::boolean(true));
            svs::Json eps = svs::Json::array();
            eps.push(svs::Json::str("GET /v1/health"));
            eps.push(svs::Json::str("POST /v1/synthesize"));
            j.set("endpoints", std::move(eps));
            j.set("docs", svs::Json::str("docs/API.md"));
            return reply(j, 200);
        }
        return bad("not_found", "unknown path");
    };

    std::fprintf(stderr, "[serve] model ready, serving\n");
    svs::HttpServer server;
    const int rc = server.run(args.bind, args.port, handler, &g_stop);
    svs_close(handle);
    std::fprintf(stderr, "[serve] stopped after %ld request(s)\n", requests);
    return rc;
}
