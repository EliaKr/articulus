#include "ws_server.hpp"

#include "base64.hpp"
#include "sha1.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef SO_NOSIGPIPE
#define ARTICULUS_VIZ_NO_SO_NOSIGPIPE 1
#endif

namespace articulus::viz::net
{
    namespace
    {

        constexpr const char* websocket_guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

        std::string to_lower(std::string text)
        {
            std::transform(text.begin(), text.end(), text.begin(),
                [](unsigned char c) { return std::tolower(c); });
            return text;
        }

        std::string trim(const std::string& text)
        {
            const std::size_t begin = text.find_first_not_of(" \t\r\n");
            if (begin == std::string::npos) {
                return { };
            }
            const std::size_t end = text.find_last_not_of(" \t\r\n");
            return text.substr(begin, end - begin + 1);
        }

        bool send_all(int socket, const char* data, std::size_t size)
        {
            std::size_t sent = 0;
            while (sent < size) {
                const ssize_t result = ::send(socket, data + sent, size - sent, MSG_NOSIGNAL);
                if (result <= 0) {
                    if (result < 0 && errno == EINTR) {
                        continue;
                    }
                    return false;
                }
                sent += static_cast<std::size_t>(result);
            }
            return true;
        }

        bool send_all(int socket, const std::string& data)
        {
            return send_all(socket, data.data(), data.size());
        }

        // Reads until the end of the HTTP header block ("\r\n\r\n") or the
        // connection closes/errors/exceeds a sane size for a browser request.
        bool read_http_headers(int socket, std::string& out)
        {
            constexpr std::size_t max_header_bytes = 16 * 1024;
            char buffer[4096];
            while (out.find("\r\n\r\n") == std::string::npos) {
                const ssize_t received = ::recv(socket, buffer, sizeof(buffer), 0);
                if (received <= 0) {
                    return false;
                }
                out.append(buffer, static_cast<std::size_t>(received));
                if (out.size() > max_header_bytes) {
                    return false;
                }
            }
            return true;
        }

        struct HttpRequest
        {
            std::string method;
            std::string path;
            std::unordered_map<std::string, std::string> headers; // lower-cased keys
        };

        bool parse_http_request(const std::string& raw, HttpRequest& request)
        {
            const std::size_t line_end = raw.find("\r\n");
            if (line_end == std::string::npos) {
                return false;
            }
            const std::string request_line = raw.substr(0, line_end);
            const std::size_t method_end = request_line.find(' ');
            if (method_end == std::string::npos) {
                return false;
            }
            const std::size_t path_end = request_line.find(' ', method_end + 1);
            if (path_end == std::string::npos) {
                return false;
            }
            request.method = request_line.substr(0, method_end);
            request.path = request_line.substr(method_end + 1, path_end - method_end - 1);

            std::size_t cursor = line_end + 2;
            while (cursor < raw.size()) {
                const std::size_t next = raw.find("\r\n", cursor);
                if (next == std::string::npos || next == cursor) {
                    break;
                }
                const std::string header_line = raw.substr(cursor, next - cursor);
                const std::size_t colon = header_line.find(':');
                if (colon != std::string::npos) {
                    request.headers[to_lower(trim(header_line.substr(0, colon)))]
                        = trim(header_line.substr(colon + 1));
                }
                cursor = next + 2;
            }
            return true;
        }

        void write_http_response(int socket, int status, const char* status_text,
            const std::string& body, const std::string& content_type, bool cacheable = false)
        {
            std::string response = "HTTP/1.1 " + std::to_string(status) + ' ' + status_text
                + "\r\nContent-Type: " + content_type + "\r\nContent-Length: "
                + std::to_string(body.size()) + "\r\nConnection: close\r\n";
            if (cacheable) {
                response += "Cache-Control: public, max-age=31536000, immutable\r\n";
            }
            response += "\r\n";
            send_all(socket, response);
            send_all(socket, body);
        }

        bool write_ws_text_frame(int socket, const std::string& payload)
        {
            std::string frame;
            frame.push_back(static_cast<char>(0x81)); // FIN + text opcode
            const std::size_t size = payload.size();
            if (size <= 125) {
                frame.push_back(static_cast<char>(size));
            } else if (size <= 0xFFFF) {
                frame.push_back(static_cast<char>(126));
                frame.push_back(static_cast<char>((size >> 8) & 0xFF));
                frame.push_back(static_cast<char>(size & 0xFF));
            } else {
                frame.push_back(static_cast<char>(127));
                for (int shift = 56; shift >= 0; shift -= 8) {
                    frame.push_back(
                        static_cast<char>((static_cast<std::uint64_t>(size) >> shift) & 0xFF));
                }
            }
            frame.append(payload);
            return send_all(socket, frame);
        }

    } // namespace

    HttpWsServer::HttpWsServer(int port, std::string scene_message, StaticFileResolver files) :
        port_(port), scene_message_(std::move(scene_message)), files_(std::move(files))
    {
        listen_socket_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_socket_ < 0) {
            throw std::runtime_error("articulus::viz: could not create the viewer socket");
        }
        const int reuse = 1;
        ::setsockopt(listen_socket_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

        sockaddr_in address { };
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = INADDR_ANY;
        address.sin_port = htons(static_cast<std::uint16_t>(port_));
        if (::bind(listen_socket_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
            ::close(listen_socket_);
            throw std::runtime_error(
                "articulus::viz: could not bind the viewer port " + std::to_string(port_));
        }
        if (port_ == 0) {
            socklen_t address_length = sizeof(address);
            ::getsockname(listen_socket_, reinterpret_cast<sockaddr*>(&address), &address_length);
            port_ = ntohs(address.sin_port);
        }
        if (::listen(listen_socket_, 16) < 0) {
            ::close(listen_socket_);
            throw std::runtime_error("articulus::viz: could not listen on the viewer socket");
        }

        accept_thread_ = std::thread(&HttpWsServer::accept_loop, this);
    }

    HttpWsServer::~HttpWsServer()
    {
        stopping_ = true;
        ::shutdown(listen_socket_, SHUT_RDWR);
        ::close(listen_socket_);

        {
            std::lock_guard<std::mutex> lock(connections_mutex_);
            for (const auto& connection : connections_) {
                std::lock_guard<std::mutex> connection_lock(connection->mutex);
                connection->stop = true;
                connection->cv.notify_all();
                ::shutdown(connection->socket, SHUT_RDWR);
            }
        }

        if (accept_thread_.joinable()) {
            accept_thread_.join();
        }

        std::unique_lock<std::mutex> lock(shutdown_mutex_);
        shutdown_cv_.wait_for(
            lock, std::chrono::seconds(2), [this] { return active_connections_.load() == 0; });
    }

    void HttpWsServer::broadcast(const std::string& message)
    {
        std::lock_guard<std::mutex> lock(connections_mutex_);
        for (const auto& connection : connections_) {
            std::lock_guard<std::mutex> connection_lock(connection->mutex);
            connection->pending = message;
            connection->has_pending = true;
            connection->cv.notify_all();
        }
    }

    void HttpWsServer::set_scene_message(std::string message)
    {
        std::lock_guard<std::mutex> lock(scene_mutex_);
        scene_message_ = std::move(message);
    }

    int HttpWsServer::connected_clients() const
    {
        std::lock_guard<std::mutex> lock(connections_mutex_);
        return static_cast<int>(connections_.size());
    }

    void HttpWsServer::accept_loop()
    {
        while (!stopping_) {
            sockaddr_in client_address { };
            socklen_t client_address_length = sizeof(client_address);
            const int client_socket = ::accept(listen_socket_,
                reinterpret_cast<sockaddr*>(&client_address), &client_address_length);
            if (client_socket < 0) {
                if (stopping_) {
                    break;
                }
                continue;
            }
            ++active_connections_;
            std::thread(&HttpWsServer::handle_connection, this, client_socket).detach();
        }
    }

    void HttpWsServer::handle_connection(int client_socket)
    {
        timeval receive_timeout { 5, 0 };
        ::setsockopt(
            client_socket, SOL_SOCKET, SO_RCVTIMEO, &receive_timeout, sizeof(receive_timeout));
#ifndef ARTICULUS_VIZ_NO_SO_NOSIGPIPE
        const int no_sigpipe = 1;
        ::setsockopt(client_socket, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));
#endif

        std::string raw;
        HttpRequest request;
        if (!read_http_headers(client_socket, raw) || !parse_http_request(raw, request)) {
            ::close(client_socket);
            if (--active_connections_ == 0) {
                shutdown_cv_.notify_all();
            }
            return;
        }

        const auto upgrade_it = request.headers.find("upgrade");
        const auto key_it = request.headers.find("sec-websocket-key");
        const bool is_upgrade = upgrade_it != request.headers.end()
            && to_lower(upgrade_it->second) == "websocket" && key_it != request.headers.end();

        if (is_upgrade) {
            const std::string accepted = key_it->second + websocket_guid;
            const auto digest = sha1(accepted);
            const std::string accept_key = base64_encode(digest.data(), digest.size());
            run_websocket_connection(client_socket, accept_key);
        } else {
            serve_static(client_socket, request.path);
            ::close(client_socket);
        }

        if (--active_connections_ == 0) {
            shutdown_cv_.notify_all();
        }
    }

    void HttpWsServer::serve_static(int client_socket, const std::string& path)
    {
        std::string body;
        std::string content_type;
        if (files_ && files_(path, body, content_type)) {
            write_http_response(client_socket, 200, "OK", body, content_type,
                path.rfind("/mesh/", 0) == 0);
        } else {
            write_http_response(client_socket, 404, "Not Found", "Not found", "text/plain");
        }
    }

    void HttpWsServer::run_websocket_connection(int client_socket, const std::string& accept_key)
    {
        const std::string response = "HTTP/1.1 101 Switching Protocols\r\n"
                                     "Upgrade: websocket\r\n"
                                     "Connection: Upgrade\r\n"
                                     "Sec-WebSocket-Accept: "
            + accept_key + "\r\n\r\n";
        if (!send_all(client_socket, response)) {
            ::close(client_socket);
            return;
        }
        std::string scene_message;
        {
            std::lock_guard<std::mutex> lock(scene_mutex_);
            scene_message = scene_message_;
        }
        if (!write_ws_text_frame(client_socket, scene_message)) {
            ::close(client_socket);
            return;
        }

        auto connection = std::make_shared<Connection>();
        connection->socket = client_socket;
        {
            std::lock_guard<std::mutex> lock(connections_mutex_);
            connections_.push_back(connection);
        }

        // No frames are ever read back from the browser: our protocol is
        // server-push-only, so a disconnect is detected purely by write()
        // failing once the peer is gone (or by the destructor's shutdown()).
        while (true) {
            std::string message;
            {
                std::unique_lock<std::mutex> lock(connection->mutex);
                connection->cv.wait(
                    lock, [&] { return connection->stop || connection->has_pending; });
                if (connection->stop) {
                    break;
                }
                message = std::move(connection->pending);
                connection->pending.clear();
                connection->has_pending = false;
            }
            if (!write_ws_text_frame(client_socket, message)) {
                break;
            }
        }

        {
            std::lock_guard<std::mutex> lock(connections_mutex_);
            connections_.erase(std::remove(connections_.begin(), connections_.end(), connection),
                connections_.end());
        }
        ::close(client_socket);
    }

} // namespace articulus::viz::net
