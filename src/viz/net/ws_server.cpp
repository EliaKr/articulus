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
#include <random>
#include <stdexcept>
#include <unordered_map>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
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

        // Client sockets block for at most this long on one send or receive, and a request's
        // headers must arrive within the header deadline.
        constexpr int socket_timeout_seconds = 5;
        constexpr int header_deadline_milliseconds = 10000;
        // Connections served at the same time; more are closed on accept.
        constexpr std::size_t max_connections = 64;
        // The largest client frame payload read (and dropped); larger ones end the connection.
        constexpr std::uint64_t max_client_frame_bytes = 64 * 1024;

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

        // Receives exactly `size` bytes, draining any buffered bytes from `leftover` first
        // (each recv bounded by SO_RCVTIMEO).
        bool recv_all(int socket, std::string& leftover, char* data, std::size_t size)
        {
            std::size_t received = 0;
            if (!leftover.empty() && size > 0) {
                const std::size_t take = std::min(size, leftover.size());
                std::memcpy(data, leftover.data(), take);
                leftover.erase(0, take);
                received = take;
            }
            while (received < size) {
                const ssize_t result = ::recv(socket, data + received, size - received, 0);
                if (result <= 0) {
                    if (result < 0 && errno == EINTR) {
                        continue;
                    }
                    return false;
                }
                received += static_cast<std::size_t>(result);
            }
            return true;
        }

        // Reads until the end of the HTTP header block ("\r\n\r\n"), failing when the
        // connection closes or errors, the block exceeds a sane size for a browser request, or
        // it has not arrived within the header deadline. Any bytes received past "\r\n\r\n"
        // (e.g. a pipelined WebSocket frame) are returned in `leftover`.
        bool read_http_headers(int socket, std::string& headers, std::string& leftover)
        {
            constexpr std::size_t max_header_bytes = 16 * 1024;
            const auto deadline = std::chrono::steady_clock::now()
                + std::chrono::milliseconds(header_deadline_milliseconds);
            std::string raw;
            char buffer[4096];
            std::size_t header_end = std::string::npos;
            while ((header_end = raw.find("\r\n\r\n")) == std::string::npos) {
                const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - std::chrono::steady_clock::now())
                                           .count();
                if (remaining <= 0) {
                    return false;
                }
                pollfd descriptor { socket, POLLIN, 0 };
                const int ready = ::poll(&descriptor, 1, static_cast<int>(remaining));
                if (ready < 0 && errno == EINTR) {
                    continue;
                }
                if (ready <= 0) {
                    return false;
                }
                const ssize_t received = ::recv(socket, buffer, sizeof(buffer), 0);
                if (received < 0 && errno == EINTR) {
                    continue;
                }
                if (received <= 0) {
                    return false;
                }
                raw.append(buffer, static_cast<std::size_t>(received));
                header_end = raw.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    break;
                }
                if (raw.size() > max_header_bytes) {
                    return false;
                }
            }
            const std::size_t split = header_end + 4;
            if (split > max_header_bytes) {
                return false;
            }
            leftover = raw.substr(split);
            headers = raw.substr(0, split);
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

        int hex_value(char c)
        {
            if (c >= '0' && c <= '9') {
                return c - '0';
            }
            if (c >= 'a' && c <= 'f') {
                return c - 'a' + 10;
            }
            if (c >= 'A' && c <= 'F') {
                return c - 'A' + 10;
            }
            return -1;
        }

        // Percent-decodes the path part of a request target (the query, from '?', is kept as
        // it is). Fails on a malformed escape and on escapes that would change the path's
        // structure or end it early: NUL, '/', '\', and '?' and '#' (which would start a query
        // or fragment for the file resolver).
        bool decode_path(const std::string& target, std::string& out)
        {
            const std::size_t query = target.find('?');
            const std::size_t end = query == std::string::npos ? target.size() : query;
            out.clear();
            out.reserve(target.size());
            for (std::size_t i = 0; i < end; ++i) {
                if (target[i] != '%') {
                    out.push_back(target[i]);
                    continue;
                }
                if (i + 2 >= end) {
                    return false;
                }
                const int high = hex_value(target[i + 1]);
                const int low = hex_value(target[i + 2]);
                if (high < 0 || low < 0) {
                    return false;
                }
                const char decoded = static_cast<char>(high * 16 + low);
                if (decoded == '\0' || decoded == '/' || decoded == '\\' || decoded == '?'
                    || decoded == '#') {
                    return false;
                }
                out.push_back(decoded);
                i += 2;
            }
            out.append(target, end, std::string::npos);
            return true;
        }

        // Whether a comma-separated header value lists `token` (case-insensitive).
        bool has_token(const std::string& value, const std::string& token)
        {
            std::size_t begin = 0;
            while (begin <= value.size()) {
                std::size_t end = value.find(',', begin);
                if (end == std::string::npos) {
                    end = value.size();
                }
                if (to_lower(trim(value.substr(begin, end - begin))) == token) {
                    return true;
                }
                begin = end + 1;
            }
            return false;
        }

        // 64 random bits, as 16 hexadecimal digits.
        std::string random_token()
        {
            static std::mutex mutex;
            static std::random_device device;
            std::uint64_t value;
            {
                std::lock_guard<std::mutex> lock(mutex);
                value = (static_cast<std::uint64_t>(device()) << 32) ^ device();
            }
            constexpr const char* digits = "0123456789abcdef";
            std::string token(16, '0');
            for (int i = 15; i >= 0; --i) {
                token[static_cast<std::size_t>(i)] = digits[value & 0xF];
                value >>= 4;
            }
            return token;
        }

        void write_http_response(int socket, int status, const char* status_text,
            const std::string& body, const std::string& content_type,
            const char* cache_control = nullptr)
        {
            std::string response = "HTTP/1.1 " + std::to_string(status) + ' ' + status_text
                + "\r\nContent-Type: " + content_type + "\r\nContent-Length: "
                + std::to_string(body.size()) + "\r\nConnection: close\r\n";
            if (cache_control != nullptr) {
                response += "Cache-Control: ";
                response += cache_control;
                response += "\r\n";
            }
            response += "\r\n";
            send_all(socket, response);
            send_all(socket, body);
        }

        void write_http_error(int socket, int status, const char* status_text)
        {
            write_http_response(socket, status, status_text, status_text, "text/plain");
        }

        bool send_all_parts(int socket, const char* first, std::size_t first_size,
            const char* second, std::size_t second_size)
        {
            std::size_t sent_first = 0;
            std::size_t sent_second = 0;
            while (sent_first < first_size || sent_second < second_size) {
                iovec iov[2];
                int count = 0;
                if (sent_first < first_size) {
                    iov[count].iov_base = const_cast<char*>(first + sent_first);
                    iov[count].iov_len = first_size - sent_first;
                    ++count;
                }
                if (sent_second < second_size) {
                    iov[count].iov_base = const_cast<char*>(second + sent_second);
                    iov[count].iov_len = second_size - sent_second;
                    ++count;
                }
                msghdr message { };
                message.msg_iov = iov;
                message.msg_iovlen = static_cast<decltype(message.msg_iovlen)>(count);
                const ssize_t result = ::sendmsg(socket, &message, MSG_NOSIGNAL);
                if (result <= 0) {
                    if (result < 0 && errno == EINTR) {
                        continue;
                    }
                    return false;
                }
                std::size_t written = static_cast<std::size_t>(result);
                if (sent_first < first_size) {
                    const std::size_t advance = std::min(written, first_size - sent_first);
                    sent_first += advance;
                    written -= advance;
                }
                sent_second += written;
            }
            return true;
        }

        bool write_ws_frame(int socket, unsigned char opcode, const std::string& payload)
        {
            char header[10];
            std::size_t header_size = 0;
            header[header_size++] = static_cast<char>(0x80 | opcode); // FIN + opcode
            const std::size_t size = payload.size();
            if (size <= 125) {
                header[header_size++] = static_cast<char>(size);
            } else if (size <= 0xFFFF) {
                header[header_size++] = static_cast<char>(126);
                header[header_size++] = static_cast<char>((size >> 8) & 0xFF);
                header[header_size++] = static_cast<char>(size & 0xFF);
            } else {
                header[header_size++] = static_cast<char>(127);
                for (int shift = 56; shift >= 0; shift -= 8) {
                    header[header_size++]
                        = static_cast<char>((static_cast<std::uint64_t>(size) >> shift) & 0xFF);
                }
            }
            return send_all_parts(socket, header, header_size, payload.data(), payload.size());
        }

        bool write_ws_text_frame(int socket, const std::string& payload)
        {
            return write_ws_frame(socket, 0x1, payload);
        }

        // The viewer is server-push-only, but a browser still sends pings and a
        // close frame (or closes its TCP socket) when a tab disappears. Handles
        // pending client frames, if any have arrived: a ping gets its pong, a
        // close gets its close reply and ends the connection, other frames are
        // dropped. Returns false when the connection is to end (closed, an
        // error, a protocol violation, or an oversize frame).
        bool service_client_frames(int socket, std::string& leftover)
        {
            constexpr int max_frames_per_turn = 16;
            for (int handled = 0; handled < max_frames_per_turn; ++handled) {
                if (leftover.empty()) {
                    pollfd descriptor { socket, POLLIN, 0 };
                    const int result = ::poll(&descriptor, 1, 0);
                    if (result < 0) {
                        return errno == EINTR;
                    }
                    if (result == 0) {
                        return true;
                    }
                    if ((descriptor.revents & (POLLERR | POLLNVAL)) != 0) {
                        return false;
                    }
                    if ((descriptor.revents & (POLLIN | POLLHUP)) == 0) {
                        return true;
                    }
                }
                unsigned char header[2];
                if (!recv_all(socket, leftover, reinterpret_cast<char*>(header), sizeof(header))) {
                    return false;
                }
                const bool fin = (header[0] & 0x80) != 0;
                const unsigned char rsv = header[0] & 0x70;
                const unsigned char opcode = header[0] & 0x0F;
                const bool masked = (header[1] & 0x80) != 0;
                std::uint64_t length = header[1] & 0x7F;
                bool length_msb_set = false;
                if (length >= 126) {
                    unsigned char extended[8];
                    const std::size_t bytes = length == 126 ? 2 : 8;
                    if (!recv_all(socket, leftover, reinterpret_cast<char*>(extended), bytes)) {
                        return false;
                    }
                    if (bytes == 8 && (extended[0] & 0x80) != 0) {
                        length_msb_set = true;
                    }
                    length = 0;
                    for (std::size_t i = 0; i < bytes; ++i) {
                        length = (length << 8) | extended[i];
                    }
                }
                const bool control = (opcode & 0x8) != 0;
                const bool reserved_opcode = (opcode >= 0x3 && opcode <= 0x7) || opcode >= 0xB;
                const bool protocol_error = !masked || rsv != 0 || reserved_opcode
                    || (control && (!fin || length > 125)) || length_msb_set;
                if (protocol_error || length > max_client_frame_bytes) {
                    // RFC 6455: client frames must be masked, RSV bits must be 0 without
                    // extensions, reserved opcodes are forbidden, and control frames must not
                    // be fragmented or exceed 125 bytes. 1002: protocol error, 1009: too big.
                    const std::uint16_t code = protocol_error ? 1002 : 1009;
                    write_ws_frame(socket, 0x8,
                        std::string {
                            static_cast<char>(code >> 8), static_cast<char>(code & 0xFF) });
                    return false;
                }
                unsigned char mask[4];
                if (!recv_all(socket, leftover, reinterpret_cast<char*>(mask), sizeof(mask))) {
                    return false;
                }
                std::string payload(static_cast<std::size_t>(length), '\0');
                if (!recv_all(socket, leftover, payload.data(), payload.size())) {
                    return false;
                }
                for (std::size_t i = 0; i < payload.size(); ++i) {
                    payload[i] = static_cast<char>(payload[i] ^ mask[i % 4]);
                }
                if (opcode == 0x8) {
                    // Echo the status code (when there is one) and end the connection.
                    write_ws_frame(socket, 0x8, payload.substr(0, payload.size() >= 2 ? 2 : 0));
                    return false;
                }
                if (opcode == 0x9) {
                    if (!write_ws_frame(socket, 0xA, payload)) {
                        return false;
                    }
                }
            }
            return true;
        }

        void set_cloexec_and_nonblock(int fd)
        {
            ::fcntl(fd, F_SETFD, FD_CLOEXEC);
            const int flags = ::fcntl(fd, F_GETFL, 0);
            if (flags >= 0) {
                ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
            }
        }

        void clear_nonblock(int fd)
        {
            const int flags = ::fcntl(fd, F_GETFL, 0);
            if (flags >= 0 && (flags & O_NONBLOCK) != 0) {
                ::fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
            }
        }

    } // namespace

    HttpWsServer::HttpWsServer(
        int port, std::string scene_message, std::string frame_message, StaticFileResolver files) :
        port_(port),
        scene_message_(std::move(scene_message)),
        frame_message_(std::move(frame_message)),
        files_(std::move(files))
    {
        if (port_ < 0 || port_ > 65535) {
            throw std::invalid_argument(
                "articulus::viz: viewer port must be in [0, 65535], got " + std::to_string(port_));
        }

        auto close_fds = [&] {
            if (listen_socket_ >= 0) {
                ::close(listen_socket_);
                listen_socket_ = -1;
            }
            for (int& fd : wake_pipe_) {
                if (fd >= 0) {
                    ::close(fd);
                    fd = -1;
                }
            }
        };

        if (::pipe(wake_pipe_) < 0) {
            throw std::runtime_error("articulus::viz: could not create the viewer wakeup pipe");
        }
        set_cloexec_and_nonblock(wake_pipe_[0]);
        set_cloexec_and_nonblock(wake_pipe_[1]);

        listen_socket_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_socket_ < 0) {
            close_fds();
            throw std::runtime_error("articulus::viz: could not create the viewer socket");
        }
        set_cloexec_and_nonblock(listen_socket_);
        const int reuse = 1;
        ::setsockopt(listen_socket_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

        sockaddr_in address { };
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(static_cast<std::uint16_t>(port_));
        if (::bind(listen_socket_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
            close_fds();
            throw std::runtime_error(
                "articulus::viz: could not bind the viewer port " + std::to_string(port_));
        }
        if (port_ == 0) {
            socklen_t address_length = sizeof(address);
            if (::getsockname(
                    listen_socket_, reinterpret_cast<sockaddr*>(&address), &address_length)
                < 0) {
                close_fds();
                throw std::runtime_error(
                    "articulus::viz: could not query the bound viewer socket port");
            }
            port_ = ntohs(address.sin_port);
        }
        if (::listen(listen_socket_, 16) < 0) {
            close_fds();
            throw std::runtime_error("articulus::viz: could not listen on the viewer socket");
        }

        try {
            accept_thread_ = std::thread(&HttpWsServer::accept_loop, this);
        } catch (...) {
            close_fds();
            throw;
        }
    }

    HttpWsServer::~HttpWsServer()
    {
        stopping_ = true;
        // Signal the self-pipe to wake accept_loop() reliably on both Linux and macOS
        // (shutdown() on a listening socket returns ENOTCONN on macOS and does not wake accept).
        if (wake_pipe_[1] >= 0) {
            const char byte = 1;
            while (::write(wake_pipe_[1], &byte, 1) < 0 && errno == EINTR) {
            }
        }
        ::shutdown(listen_socket_, SHUT_RDWR);
        if (accept_thread_.joinable()) {
            accept_thread_.join();
        }
        if (listen_socket_ >= 0) {
            ::close(listen_socket_);
            listen_socket_ = -1;
        }
        for (int& fd : wake_pipe_) {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
        }

        // The accept loop has stopped, so this is the complete set of
        // connection threads. Stop their sockets (HTTP and WebSocket) before
        // joining them; this also handles a connection that completed its
        // handshake while the listening socket was being shut down.
        {
            std::lock_guard<std::mutex> lock(connections_mutex_);
            for (const auto& connection : connections_) {
                std::lock_guard<std::mutex> connection_lock(connection->mutex);
                connection->stop = true;
                connection->cv.notify_all();
            }
            for (const int socket : client_sockets_) {
                ::shutdown(socket, SHUT_RDWR);
            }
        }
        for (Worker& worker : workers_) {
            if (worker.thread.joinable()) {
                worker.thread.join();
            }
        }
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

    void HttpWsServer::set_frame_message(std::string message)
    {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        frame_message_ = std::move(message);
    }

    int HttpWsServer::connected_clients() const
    {
        std::lock_guard<std::mutex> lock(connections_mutex_);
        return static_cast<int>(connections_.size());
    }

    int HttpWsServer::loaded_clients() const
    {
        std::lock_guard<std::mutex> lock(connections_mutex_);
        return static_cast<int>(std::count_if(connections_.begin(), connections_.end(),
            [](const auto& connection) { return connection->loaded; }));
    }

    void HttpWsServer::accept_loop()
    {
        while (!stopping_) {
            pollfd fds[2] { { listen_socket_, POLLIN, 0 }, { wake_pipe_[0], POLLIN, 0 } };
            const int ready = ::poll(fds, 2, -1);
            if (ready < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (stopping_) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            if (stopping_ || (fds[1].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) != 0) {
                break;
            }
            if ((fds[0].revents & (POLLERR | POLLNVAL)) != 0) {
                if (stopping_) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            if ((fds[0].revents & POLLIN) == 0) {
                continue;
            }

            sockaddr_in client_address { };
            socklen_t client_address_length = sizeof(client_address);
            const int client_socket = ::accept(listen_socket_,
                reinterpret_cast<sockaddr*>(&client_address), &client_address_length);
            if (client_socket < 0) {
                if (stopping_) {
                    break;
                }
                if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                    // Out of descriptors or memory: let other connections finish first.
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                continue;
            }
            ::fcntl(client_socket, F_SETFD, FD_CLOEXEC);
            clear_nonblock(client_socket);

            bool socket_registered = false;
            try {
                reap_workers();
                if (workers_.size() >= max_connections) {
                    ::close(client_socket);
                    continue;
                }
                auto done = std::make_shared<std::atomic<bool>>(false);
                workers_.push_back(Worker { std::thread(), done });
                try {
                    {
                        std::lock_guard<std::mutex> lock(connections_mutex_);
                        client_sockets_.insert(client_socket);
                        socket_registered = true;
                    }
                    workers_.back().thread = std::thread([this, client_socket, done] {
                        handle_connection(client_socket);
                        *done = true;
                    });
                } catch (...) {
                    workers_.pop_back();
                    throw;
                }
            } catch (...) {
                if (socket_registered) {
                    release_socket(client_socket);
                } else {
                    ::close(client_socket);
                }
                // No thread (or no memory) for this connection: it has been closed; keep
                // serving the others.
                if (stopping_) {
                    break;
                }
            }
        }
    }

    void HttpWsServer::reap_workers()
    {
        for (auto it = workers_.begin(); it != workers_.end();) {
            if (*it->done) {
                it->thread.join();
                it = workers_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void HttpWsServer::release_socket(int client_socket)
    {
        {
            std::lock_guard<std::mutex> lock(connections_mutex_);
            client_sockets_.erase(client_socket);
        }
        ::close(client_socket);
    }

    bool HttpWsServer::valid_host(const std::string& host) const
    {
        const std::string port = ':' + std::to_string(port_);
        const std::string lowered = to_lower(host);
        return lowered == "127.0.0.1" + port || lowered == "localhost" + port;
    }

    bool HttpWsServer::valid_origin(const std::string& origin) const
    {
        return valid_host(origin.rfind("http://", 0) == 0 ? origin.substr(7) : std::string { });
    }

    void HttpWsServer::handle_connection(int client_socket)
    {
        try {
            serve_connection(client_socket);
        } catch (...) {
            // A thread must not end in an exception (std::terminate); the connection is dropped.
        }
        release_socket(client_socket);
    }

    void HttpWsServer::serve_connection(int client_socket)
    {
        timeval timeout { socket_timeout_seconds, 0 };
        ::setsockopt(client_socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        ::setsockopt(client_socket, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
#ifndef ARTICULUS_VIZ_NO_SO_NOSIGPIPE
        const int no_sigpipe = 1;
        ::setsockopt(client_socket, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));
#endif

        std::string raw;
        std::string leftover;
        HttpRequest request;
        if (!read_http_headers(client_socket, raw, leftover) || !parse_http_request(raw, request)) {
            return;
        }
        if (request.method != "GET") {
            write_http_error(client_socket, 405, "Method Not Allowed");
            return;
        }
        const auto host_it = request.headers.find("host");
        const auto origin_it = request.headers.find("origin");
        if (host_it == request.headers.end() || !valid_host(host_it->second)
            || (origin_it != request.headers.end() && !valid_origin(origin_it->second))) {
            write_http_error(client_socket, 403, "Forbidden");
            return;
        }
        std::string path;
        if (!decode_path(request.path, path)) {
            write_http_error(client_socket, 400, "Bad Request");
            return;
        }

        const auto upgrade_it = request.headers.find("upgrade");
        if (upgrade_it != request.headers.end() && has_token(upgrade_it->second, "websocket")) {
            const auto key_it = request.headers.find("sec-websocket-key");
            const auto connection_it = request.headers.find("connection");
            const auto version_it = request.headers.find("sec-websocket-version");
            if (path != "/ws") {
                write_http_error(client_socket, 404, "Not Found");
                return;
            }
            if (key_it == request.headers.end() || key_it->second.empty()
                || connection_it == request.headers.end()
                || !has_token(connection_it->second, "upgrade")
                || version_it == request.headers.end() || version_it->second != "13") {
                write_http_error(client_socket, 400, "Bad Request");
                return;
            }
            const std::string accepted = key_it->second + websocket_guid;
            const auto digest = sha1(accepted);
            const std::string accept_key = base64_encode(digest.data(), digest.size());
            run_websocket_connection(client_socket, accept_key, leftover);
            return;
        }

        constexpr const char* ready_prefix = "/ready?token=";
        if (path.rfind(ready_prefix, 0) == 0) {
            const std::string token = path.substr(std::strlen(ready_prefix));
            const bool is_token = token.size() == 16
                && token.find_first_not_of("0123456789abcdef") == std::string::npos;
            if (is_token && mark_loaded(token)) {
                write_http_response(client_socket, 200, "OK", "ok", "text/plain; charset=utf-8");
            } else {
                write_http_error(client_socket, 404, "Not Found");
            }
            return;
        }
        serve_static(client_socket, path);
    }

    void HttpWsServer::serve_static(int client_socket, const std::string& path)
    {
        std::string body;
        std::string content_type;
        if (files_ && files_(path, body, content_type)) {
            // The vendored modules carry their version in the path.
            const bool is_vendor = path.rfind("/vendor/", 0) == 0;
            const bool is_mesh = path.rfind("/mesh/", 0) == 0;
            const bool is_versioned = path.find("?v=") != std::string::npos;
            const char* immutable = "public, max-age=31536000, immutable";
            write_http_response(client_socket, 200, "OK", body, content_type,
                is_vendor ? immutable
                          : (is_mesh ? (is_versioned ? immutable : "no-cache") : nullptr));
        } else {
            write_http_error(client_socket, 404, "Not Found");
        }
    }

    void HttpWsServer::run_websocket_connection(
        int client_socket, const std::string& accept_key, std::string& leftover)
    {
        const std::string response = "HTTP/1.1 101 Switching Protocols\r\n"
                                     "Upgrade: websocket\r\n"
                                     "Connection: Upgrade\r\n"
                                     "Sec-WebSocket-Accept: "
            + accept_key + "\r\n\r\n";
        if (!send_all(client_socket, response) || stopping_) {
            return;
        }

        auto connection = std::make_shared<Connection>();
        connection->socket = client_socket;
        connection->token = random_token();
        {
            std::lock_guard<std::mutex> lock(connections_mutex_);
            if (stopping_) {
                return;
            }
            connections_.push_back(connection);
        }
        const auto remove_connection = [&] {
            std::lock_guard<std::mutex> lock(connections_mutex_);
            connections_.erase(std::remove(connections_.begin(), connections_.end(), connection),
                connections_.end());
        };

        std::string scene_message;
        {
            std::lock_guard<std::mutex> lock(scene_mutex_);
            scene_message = scene_message_;
        }
        if (!scene_message.empty() && scene_message.back() == '}') {
            const std::size_t before = scene_message.size() >= 2
                ? scene_message.find_last_not_of(" \t\r\n", scene_message.size() - 2)
                : std::string::npos;
            const bool empty_object = before != std::string::npos && scene_message[before] == '{';
            scene_message.insert(scene_message.size() - 1,
                std::string(empty_object ? "" : ",") + "\"readyToken\":\"" + connection->token
                    + "\"");
        }
        std::string frame_message;
        {
            std::lock_guard<std::mutex> lock(frame_mutex_);
            frame_message = frame_message_;
        }
        if (!write_ws_text_frame(client_socket, scene_message)
            || (!frame_message.empty() && !write_ws_text_frame(client_socket, frame_message))) {
            remove_connection();
            return;
        }
        if (!leftover.empty() && !service_client_frames(client_socket, leftover)) {
            remove_connection();
            return;
        }

        // No application frames are read back from the browser: our protocol
        // is server-push-only. Between outgoing frames the client's frames are
        // served (pings, close) and TCP disconnects observed.
        while (true) {
            std::string message;
            {
                std::unique_lock<std::mutex> lock(connection->mutex);
                if (!connection->cv.wait_for(lock, std::chrono::milliseconds(100),
                        [&] { return connection->stop || connection->has_pending; })) {
                    lock.unlock();
                    if (!service_client_frames(client_socket, leftover)) {
                        break;
                    }
                    continue;
                }
                if (connection->stop) {
                    break;
                }
                message = std::move(connection->pending);
                connection->pending.clear();
                connection->has_pending = false;
            }
            if (!write_ws_text_frame(client_socket, message)
                || !service_client_frames(client_socket, leftover)) {
                break;
            }
        }
        remove_connection();
    }

    bool HttpWsServer::mark_loaded(const std::string& token)
    {
        std::lock_guard<std::mutex> lock(connections_mutex_);
        for (const auto& connection : connections_) {
            if (connection->token == token) {
                connection->loaded = true;
                return true;
            }
        }
        return false;
    }

} // namespace articulus::viz::net
