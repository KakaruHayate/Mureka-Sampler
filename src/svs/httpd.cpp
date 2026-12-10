// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
#include <stdexcept>
#include "httpd.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
using sock_t = SOCKET;
#  define SVS_INVALID INVALID_SOCKET
#  define svs_close_socket closesocket
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <sys/socket.h>
#  include <unistd.h>
using sock_t = int;
#  define SVS_INVALID (-1)
#  define svs_close_socket ::close
#endif

namespace svs {

namespace {

constexpr size_t kMaxHeader = 64 * 1024;
constexpr size_t kMaxBody = 256u * 1024u * 1024u;

const char * reason(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 422: return "Unprocessable Entity";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "OK";
    }
}

bool send_all(sock_t s, const char * data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const int n = ::send(s, data + sent, static_cast<int>(len - sent), 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void send_response(sock_t s, const HttpResponse & r) {
    char head[512];
    std::snprintf(head, sizeof(head),
                  "HTTP/1.1 %d %s\r\n"
                  "Content-Type: %s\r\n"
                  "Content-Length: %zu\r\n"
                  "Connection: close\r\n"
                  "Cache-Control: no-store\r\n"
                  "\r\n",
                  r.status, reason(r.status), r.content_type.c_str(), r.body.size());
    if (!send_all(s, head, std::strlen(head))) return;
    send_all(s, r.body.data(), r.body.size());
}

// Reads request line + headers, then exactly Content-Length body bytes.
bool read_request(sock_t s, HttpRequest * out, int * err_status) {
    std::string buf;
    buf.reserve(4096);

    size_t header_end = std::string::npos;
    char chunk[8192];
    while (header_end == std::string::npos) {
        const int n = ::recv(s, chunk, sizeof(chunk), 0);
        if (n <= 0) return false;
        buf.append(chunk, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > kMaxHeader) { *err_status = 413; return false; }
    }

    const std::string head = buf.substr(0, header_end);
    const size_t line_end = head.find("\r\n");
    const std::string req_line = head.substr(0, line_end);

    {
        const size_t sp1 = req_line.find(' ');
        const size_t sp2 = req_line.rfind(' ');
        if (sp1 == std::string::npos || sp2 == std::string::npos || sp2 <= sp1) return false;
        out->method = req_line.substr(0, sp1);
        out->path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
        const size_t q = out->path.find('?');
        if (q != std::string::npos) out->path.resize(q);
    }

    size_t content_length = 0;
    {
        size_t pos = line_end == std::string::npos ? head.size() : line_end + 2;
        while (pos < head.size()) {
            const size_t eol = head.find("\r\n", pos);
            const std::string line = head.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
            const size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string name = line.substr(0, colon);
                for (auto & c : name) c = static_cast<char>(::tolower(static_cast<unsigned char>(c)));
                if (name == "content-length") {
                    content_length = static_cast<size_t>(std::strtoull(line.c_str() + colon + 1, nullptr, 10));
                }
            }
            if (eol == std::string::npos) break;
            pos = eol + 2;
        }
    }
    if (content_length > kMaxBody) { *err_status = 413; return false; }

    out->body = buf.substr(header_end + 4);
    while (out->body.size() < content_length) {
        const int n = ::recv(s, chunk, sizeof(chunk), 0);
        if (n <= 0) return false;
        out->body.append(chunk, static_cast<size_t>(n));
    }
    if (out->body.size() > content_length) out->body.resize(content_length);
    return true;
}

} // namespace

int status_for_code(const std::string & code) {
    if (code == "invalid_json" || code == "invalid_request") return 400;
    if (code == "path_denied") return 403;
    if (code == "not_found") return 404;
    if (code == "unsupported_api") return 415;
    if (code == "unsupported_param") return 422;
    if (code == "busy") return 503;
    return 500;
}

int HttpServer::run(const std::string & bind_addr, int port, const Handler & handler,
                    const volatile bool * stop) {
#if defined(_WIN32)
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "[serve] WSAStartup failed\n");
        return 1;
    }
#endif
    sock_t listener = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listener == SVS_INVALID) {
        std::fprintf(stderr, "[serve] socket() failed\n");
        return 1;
    }
    int yes = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&yes), sizeof(yes));

    sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<unsigned short>(port));
    if (bind_addr.empty() || bind_addr == "127.0.0.1") {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    } else if (bind_addr == "0.0.0.0") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, bind_addr.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[serve] bad bind address '%s'\n", bind_addr.c_str());
        svs_close_socket(listener);
        return 1;
    }
    if (::bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "[serve] bind(%s:%d) failed (already in use?)\n", bind_addr.c_str(), port);
        svs_close_socket(listener);
        return 1;
    }
    if (::listen(listener, 16) != 0) {
        std::fprintf(stderr, "[serve] listen() failed\n");
        svs_close_socket(listener);
        return 1;
    }
    std::fprintf(stderr, "[serve] listening on http://%s:%d\n", bind_addr.c_str(), port);
    std::fflush(stderr);

    while (!(stop && *stop)) {
        sock_t client = ::accept(listener, nullptr, nullptr);
        if (client == SVS_INVALID) {
            if (stop && *stop) break;
            continue;
        }
        HttpRequest req;
        int err_status = 400;
        if (!read_request(client, &req, &err_status)) {
            HttpResponse r;
            r.status = err_status;
            // Keep the JSON code consistent with the status, per docs/API.md section 4.
            r.body = (err_status == 413)
                ? "{\"ok\":false,\"error\":{\"code\":\"payload_too_large\",\"message\":\"request body too large\"}}"
                : "{\"ok\":false,\"error\":{\"code\":\"invalid_request\",\"message\":\"malformed request\"}}";
            send_response(client, r);
            svs_close_socket(client);
            continue;
        }
        HttpResponse resp;
        try {
            resp = handler(req);
        } catch (const std::exception & e) {
            resp.status = 500;
            resp.body = std::string("{\"ok\":false,\"error\":{\"code\":\"internal\",\"message\":\"") + e.what() + "\"}";
        }
        send_response(client, resp);
        svs_close_socket(client);
    }
    svs_close_socket(listener);
#if defined(_WIN32)
    WSACleanup();
#endif
    return 0;
}

} // namespace svs
