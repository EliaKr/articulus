#pragma once

// A minimal RFC 6455 WebSocket server plus a tiny static-file HTTP server on
// the same listening socket. Hand-rolled rather than a vendored dependency:
// the protocol subset the viewer actually needs is small (server pushes
// JSON text frames; the browser never needs to send anything meaningful back
// beyond the handshake and an eventual close), so a full WebSocket library
// would be a lot of surface area for very little use. POSIX sockets only
// (Linux and macOS); not intended to be portable to Windows.

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace articulus::viz::net
{

    // Resolves an HTTP GET request path to a response body and content type.
    // Returns false to produce a 404. Called from connection-handling
    // threads; must be safe to call concurrently from multiple threads.
    using StaticFileResolver = std::function<bool(
        const std::string& path, std::string& body, std::string& content_type)>;

    class HttpWsServer
    {
    public:
        // `scene_message`: sent once, verbatim, as the first WebSocket text
        // frame to every connection immediately after its handshake
        // completes. `files`: serves every plain HTTP GET request.
        HttpWsServer(int port, std::string scene_message, StaticFileResolver files);
        ~HttpWsServer();

        HttpWsServer(const HttpWsServer&) = delete;
        HttpWsServer& operator=(const HttpWsServer&) = delete;

        // Sets the pending message for every currently open WebSocket
        // connection, overwriting whatever that connection had not yet sent.
        // Never blocks on a slow client: a message a connection's own thread
        // has not caught up with by the next call is simply never sent.
        void broadcast(const std::string& message);

        // Replaces the scene sent to tabs that connect after this call.
        void set_scene_message(std::string message);

        int port() const { return port_; }
        int connected_clients() const;

    private:
        struct Connection
        {
            int socket { -1 };
            std::mutex mutex;
            std::condition_variable cv;
            std::string pending;
            bool has_pending { false };
            bool stop { false };
        };

        void accept_loop();
        void handle_connection(int client_socket);
        void run_websocket_connection(int client_socket, const std::string& accept_key);
        void serve_static(int client_socket, const std::string& path);

        int port_;
        int listen_socket_ { -1 };
        mutable std::mutex scene_mutex_;
        std::string scene_message_;
        StaticFileResolver files_;

        std::thread accept_thread_;
        std::atomic<bool> stopping_ { false };
        std::atomic<int> active_connections_ { 0 };
        std::condition_variable shutdown_cv_;
        std::mutex shutdown_mutex_;

        mutable std::mutex connections_mutex_;
        std::vector<std::shared_ptr<Connection>> connections_;
    };

} // namespace articulus::viz::net
