// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Minimal HTTP/1.1 server. No third-party dependency: it speaks just enough HTTP for
// the API in docs/API.md (request line, Content-Length bodies, Connection: close).
//
// Connections are handled one at a time. That is deliberate: the C ABI serialises
// synthesis anyway (single GPU context), so concurrency here would only add a queue
// without adding throughput.
#pragma once

#include <functional>
#include <string>

namespace svs {

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

struct HttpResponse {
    int status = 200;
    std::string body;
    std::string content_type = "application/json; charset=utf-8";
};

class HttpServer {
  public:
    using Handler = std::function<HttpResponse(const HttpRequest &)>;

    // Binds and serves until `stop` is set or the socket fails. Returns a process exit
    // code (0 on clean stop).
    int run(const std::string & bind_addr, int port, const Handler & handler,
            const volatile bool * stop);
};

// Maps an API error code (docs/API.md section 2) to its HTTP status.
int status_for_code(const std::string & code);

} // namespace svs
