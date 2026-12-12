#pragma once

// A minimal RFC 6455 WebSocket server plus a tiny static-file HTTP server on
// the same listening socket. Hand-rolled rather than a vendored dependency:
// the protocol subset the viewer actually needs is small (server pushes
// JSON text frames; the browser sends nothing meaningful back beyond the
// handshake, pings and an eventual close), so a full WebSocket library
// would be a lot of surface area for very little use. POSIX sockets only
// (Linux and macOS); not intended to be portable to Windows.
//
// It listens on the loopback interface only, and answers only requests whose
// Host (and Origin, when sent) name that interface and port, so that a web
// page of another origin (DNS rebinding included) cannot read the scene or
// the served meshes.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace articulus::viz::net
{

    // Resolves an HTTP GET request path (percent-decoded, query kept) to a
    // response body and content type. Returns false to produce a 404. Called
    // from connection-handling threads; must be safe to call concurrently
    // from multiple threads.
    using StaticFileResolver = std::function<bool(
        const std::string& path, std::string& body, std::string& content_type)>;

    class HttpWsServer
    {
    public:
        // `scene_message`: static scene data sent once to every connection. The
        // latest frame, when set, follows it so a tab connecting after updates
        // starts from the current dynamic state. `files` serves ordinary HTTP
        // GET requests.
        HttpWsServer(int port, std::string scene_message, std::string frame_message,
            StaticFileResolver files);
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

        // Replaces the latest dynamic frame sent to tabs that connect after this call.
        void set_frame_message(std::string message);

        int port() const { return port_; }
        int connected_clients() const;
        int loaded_clients() const;

    private:
        struct Connection
        {
            int socket { -1 };
            std::string token;
            std::mutex mutex;
            std::condition_variable cv;
            std::string pending;
            bool has_pending { false };
            bool stop { false };
            bool loaded { false };
        };

        // A connection's thread; `done` is set when it has finished, so the accept loop can
        // join it.
        struct Worker
        {
            std::thread thread;
            std::shared_ptr<std::atomic<bool>> done;
        };

        void accept_loop();
        void reap_workers();
        void handle_connection(int client_socket);
        void serve_connection(int client_socket);
        void run_websocket_connection(
            int client_socket, const std::string& accept_key, std::string& leftover);
        void serve_static(int client_socket, const std::string& path);
        bool mark_loaded(const std::string& token);
        bool valid_host(const std::string& host) const;
        bool valid_origin(const std::string& origin) const;
        void release_socket(int client_socket);

        int port_;
        int listen_socket_ { -1 };
        int wake_pipe_[2] { -1, -1 };
        mutable std::mutex scene_mutex_;
        std::string scene_message_;
        mutable std::mutex frame_mutex_;
        std::string frame_message_;
        StaticFileResolver files_;

        std::thread accept_thread_;
        // Only the accept thread touches the workers until it has been joined.
        std::list<Worker> workers_;
        std::atomic<bool> stopping_ { false };

        mutable std::mutex connections_mutex_;
        std::vector<std::shared_ptr<Connection>> connections_;
        // Every open client socket (HTTP and WebSocket), under connections_mutex_: the
        // destructor shuts them down; a socket leaves the set before it is closed.
        std::unordered_set<int> client_sockets_;
    };

} // namespace articulus::viz::net
