"""The viewer's embedded HTTP/WebSocket server, spoken to over raw sockets: which requests it answers,
which files it serves, and the client frames it reads."""
import base64
import json
import locale
import os
import socket
import struct
import time

import numpy as np
import pytest

import articulus as arti

pytestmark = pytest.mark.skipif(
    arti.viz is None or not arti.has_urdf, reason="built without the viewer or the URDF loader")

URDF = """<robot name="r"><link name="base"><inertial><mass value="1"/>
<inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial></link></robot>"""
STL = b"solid m\nendsolid m\n"


def request(port, text, timeout=5.0):
    """Sends a raw request and returns (status, headers, body)."""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as connection:
        connection.sendall(text.encode())
        data = b""
        while True:
            chunk = connection.recv(65536)
            if not chunk:
                break
            data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    lines = head.decode().split("\r\n")
    status = int(lines[0].split()[1]) if lines and lines[0] else 0
    return status, lines[1:], body


def get(port, path, host=None, extra=""):
    host = host if host is not None else f"127.0.0.1:{port}"
    return request(port, f"GET {path} HTTP/1.1\r\nHost: {host}\r\n{extra}\r\n")


def upgrade(port, path="/ws", host=None, extra="", version="13", connection="Upgrade"):
    """Opens a WebSocket handshake; returns (socket, reader, status)."""
    host = host if host is not None else f"127.0.0.1:{port}"
    key = base64.b64encode(os.urandom(16)).decode()
    tab = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    tab.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\n"
                 f"Connection: {connection}\r\nSec-WebSocket-Key: {key}\r\n"
                 f"Sec-WebSocket-Version: {version}\r\n{extra}\r\n").encode())
    reader = tab.makefile("rb")
    status = int(reader.readline().split()[1])
    while reader.readline() not in (b"\r\n", b""):
        pass
    return tab, reader, status


def read_frame(reader):
    """One server frame: (opcode, payload)."""
    header = reader.read(2)
    assert len(header) == 2
    length = header[1] & 0x7F
    if length == 126:
        length = int.from_bytes(reader.read(2), "big")
    elif length == 127:
        length = int.from_bytes(reader.read(8), "big")
    return header[0] & 0x0F, reader.read(length)


def client_frame(opcode, payload=b"", masked=True, fin=True, rsv=0):
    mask = os.urandom(4) if masked else b""
    first = (0x80 if fin else 0) | ((rsv & 0x7) << 4) | (opcode & 0x0F)
    header = bytes([first])
    if len(payload) <= 125:
        header += bytes([(0x80 if masked else 0) | len(payload)])
    elif len(payload) <= 0xFFFF:
        header += bytes([(0x80 if masked else 0) | 126]) + struct.pack(">H", len(payload))
    else:
        header += bytes([(0x80 if masked else 0) | 127]) + struct.pack(">Q", len(payload))
    if masked:
        payload = bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))
    return header + mask + payload


def open_tab(viewer):
    tab, reader, status = upgrade(viewer.port)
    assert status == 101
    opcode, payload = read_frame(reader)
    assert opcode == 1
    scene = json.loads(payload)
    assert scene["type"] == "scene"
    assert read_frame(reader)[0] == 1   # the initial frame
    return tab, reader, scene


@pytest.fixture
def model():
    return arti.parse_urdf(URDF)


@pytest.fixture
def mesh_viewer(model, tmp_path):
    (tmp_path / "part.stl").write_bytes(STL)
    (tmp_path / "secret.txt").write_text("not a mesh")
    (tmp_path / "my part.stl").write_bytes(STL)
    (tmp_path / "folder.stl").mkdir()
    objects = [arti.viz.SceneObject("a", kind="mesh", mesh=str(tmp_path / "part.stl")),
               arti.viz.SceneObject("b", kind="mesh", mesh=str(tmp_path / "my part.stl"))]
    return arti.viz.Viewer([arti.viz.ModelInstance(model)], objects=objects, port=0)


def test_only_local_get_requests_are_answered(model):
    viewer = arti.viz.Viewer(model, port=0)
    port = viewer.port
    assert get(port, "/")[0] == 200
    assert get(port, "/", host=f"localhost:{port}")[0] == 200
    assert get(port, "/", host=f"evil.example:{port}")[0] == 403      # DNS rebinding
    assert get(port, "/", host="127.0.0.1:1")[0] == 403
    assert request(port, f"GET / HTTP/1.1\r\n\r\n")[0] == 403          # no Host
    assert get(port, "/", extra=f"Origin: http://127.0.0.1:{port}\r\n")[0] == 200
    assert get(port, "/", extra="Origin: http://evil.example\r\n")[0] == 403
    status = request(port, f"POST / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 0\r\n\r\n")[0]
    assert status == 405


def test_websocket_handshake_checks(model):
    viewer = arti.viz.Viewer(model, port=0)
    port = viewer.port
    for kwargs, expected in [({"extra": "Origin: http://evil.example\r\n"}, 403),
                             ({"host": "evil.example"}, 403),
                             ({"path": "/other"}, 404),
                             ({"version": "8"}, 400),
                             ({"connection": "keep-alive"}, 400)]:
        tab, reader, status = upgrade(port, **kwargs)
        assert status == expected, kwargs
        tab.close()
    tab, reader, status = upgrade(port, extra=f"Origin: http://localhost:{port}\r\n",
                                  connection="keep-alive, Upgrade")
    assert status == 101
    tab.close()


def test_ready_tokens_are_random(model):
    viewer = arti.viz.Viewer(model, port=0)
    tokens = []
    tabs = []
    for _ in range(2):
        tab, reader, scene = open_tab(viewer)
        tabs.append(tab)
        tokens.append(scene["readyToken"])
    for token in tokens:
        assert isinstance(token, str) and len(token) == 16 and int(token, 16) >= 0
    assert tokens[0] != tokens[1]
    assert get(viewer.port, "/ready?token=1")[0] == 404
    assert get(viewer.port, "/ready?token=" + tokens[0])[0] == 200
    for tab in tabs:
        tab.close()


def test_mesh_serving_is_limited_to_mesh_files(mesh_viewer):
    port = mesh_viewer.port
    status, _, body = get(port, "/mesh/part.stl")
    assert status == 200 and body == STL
    assert get(port, "/mesh/secret.txt")[0] == 404          # not a type the frontend loads
    assert get(port, "/mesh/folder.stl")[0] == 404          # not a regular file
    status, _, body = get(port, "/mesh/my%20part.stl")      # percent-decoded
    assert status == 200 and body == STL
    assert get(port, "/mesh/%70art.stl")[0] == 200
    for path in ["/mesh/..%2fpart.stl", "/mesh/part.stl%00.png", "/mesh/%5cpart.stl",
                 "/mesh/part%zz.stl", "/mesh/part.stl%2", "/mesh/%2e%2e/%2e%2e/etc/passwd"]:
        assert get(port, path)[0] in (400, 404), path


def test_scene_mesh_urls_are_percent_encoded(mesh_viewer):
    tab, reader, scene = open_tab(mesh_viewer)
    tab.close()
    urls = [shape["url"] for object_ in scene["objects"] for shape in object_["shapes"]]
    assert any(url.startswith("/mesh/my%20part.stl") for url in urls)
    for url in urls:
        assert get(mesh_viewer.port, url)[0] == 200


def test_client_frames_are_read(model):
    viewer = arti.viz.Viewer(model, port=0)
    # A ping gets its pong, other frames are dropped, a close gets its close reply.
    tab, reader, _ = open_tab(viewer)
    tab.sendall(client_frame(0x1, b"ignored"))
    tab.sendall(client_frame(0x9, b"hello"))
    assert read_frame(reader) == (0xA, b"hello")
    tab.sendall(client_frame(0x8, struct.pack(">H", 1000)))
    assert read_frame(reader) == (0x8, struct.pack(">H", 1000))
    assert reader.read(1) == b""
    tab.close()
    # An unmasked or oversize frame ends the connection.
    for frame in [client_frame(0x9, b"x", masked=False), client_frame(0x2, b"x" * (1 << 17))]:
        tab, reader, _ = open_tab(viewer)
        try:
            tab.sendall(frame)
        except OSError:
            pass
        opcode, _ = read_frame(reader)
        assert opcode == 0x8
        tab.close()
    deadline = time.monotonic() + 5
    while viewer.connected_clients != 0 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert viewer.connected_clients == 0


def test_connections_are_reaped_and_capped(model):
    viewer = arti.viz.Viewer(model, port=0)
    port = viewer.port
    for _ in range(100):
        assert get(port, "/")[0] == 200
    time.sleep(0.2)
    # 64 idle connections are served (and wait for their headers); one more is closed at once.
    idle = [socket.create_connection(("127.0.0.1", port)) for _ in range(64)]
    try:
        idle[-1].settimeout(0.5)
        with pytest.raises(socket.timeout):
            idle[-1].recv(1)
        extra = socket.create_connection(("127.0.0.1", port))
        extra.settimeout(5.0)
        assert extra.recv(1) == b""
        extra.close()
    finally:
        for connection in idle:
            connection.close()
    time.sleep(0.2)
    assert get(port, "/")[0] == 200


def test_viewer_shuts_down_with_open_connections(model):
    viewer = arti.viz.Viewer(model, port=0)
    port = viewer.port
    idle = socket.create_connection(("127.0.0.1", port))
    tab, reader, _ = open_tab(viewer)
    start = time.monotonic()
    del viewer
    import gc
    gc.collect()
    assert time.monotonic() - start < 3.0
    idle.settimeout(5.0)
    assert idle.recv(1) == b""
    idle.close()
    tab.close()


def test_scene_numbers_do_not_depend_on_the_locale(model):
    previous = locale.setlocale(locale.LC_NUMERIC)
    for name in ["el_GR.utf8", "el_GR.UTF-8", "de_DE.utf8", "de_DE.UTF-8", "fr_FR.utf8"]:
        try:
            locale.setlocale(locale.LC_NUMERIC, name)
            break
        except locale.Error:
            continue
    else:
        pytest.skip("no comma-decimal locale is installed")
    try:
        pose = np.eye(4)
        pose[0, 3] = 0.5
        box = arti.viz.SceneObject("box", size=np.array([0.25, 0.5, 1.5]), pose=pose)
        viewer = arti.viz.Viewer([arti.viz.ModelInstance(model)], objects=[box], port=0)
        tab, reader, scene = open_tab(viewer)
        tab.close()
    finally:
        locale.setlocale(locale.LC_NUMERIC, previous)
    object_ = scene["objects"][0]
    assert object_["pose"][0] == 0.5
    assert object_["shapes"][0]["size"] == [0.25, 0.5, 1.5]


def test_absolute_and_file_uri_mesh_paths(tmp_path):
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    (meshes / "a.stl").write_bytes(STL)
    (meshes / "b.stl").write_bytes(STL)
    urdf = tmp_path / "robot" / "r.urdf"
    urdf.parent.mkdir()
    urdf.write_text(f"""<robot name="r">
<link name="base"><inertial><mass value="1"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
<visual><geometry><mesh filename="{meshes / 'a.stl'}"/></geometry></visual>
<visual><geometry><mesh filename="file://{meshes / 'b.stl'}"/></geometry></visual></link></robot>""")
    model = arti.load_urdf(str(urdf))
    viewer = arti.viz.Viewer(model, str(urdf), port=0)
    tab, reader, scene = open_tab(viewer)
    tab.close()
    urls = [shape["url"] for body in scene["models"][0]["bodies"] for shape in body["shapes"]]
    assert len(urls) == 2
    for url in urls:
        status, _, body = get(viewer.port, url)
        assert status == 200 and body == STL


def test_three_js_is_served_by_the_viewer(model):
    """The page needs no network: its import map points at the viewer, which serves every module the
    page and the add-ons import."""
    import posixpath
    import re

    viewer = arti.viz.Viewer(model, port=0)
    port = viewer.port
    page = get(port, "/")[2].decode()
    assert re.search(r"https?://", page) is None
    imports = json.loads(re.search(r'<script type="importmap">(.*?)</script>', page, re.S)[1])["imports"]

    def resolve(specifier, base):
        if specifier == "three":
            return imports["three"]
        if specifier.startswith("three/addons/"):
            return imports["three/addons/"] + specifier[len("three/addons/"):]
        if specifier.startswith(("./", "../")):
            return posixpath.normpath(posixpath.join(posixpath.dirname(base), specifier))
        return None

    pending = {resolve(s, "/") for s in re.findall(r'from "(three[^"]*)"', page)}
    served = set()
    while pending:
        path = pending.pop()
        served.add(path)
        status, headers, body = get(port, path)
        assert status == 200, path
        assert "Content-Type: text/javascript; charset=utf-8" in headers
        assert "Cache-Control: public, max-age=31536000, immutable" in headers
        for specifier in re.findall(r"""(?:from|import)\s*["']([^"']+)["']""", body.decode()):
            target = resolve(specifier, path)
            if target is not None and target not in served:
                pending.add(target)
    assert imports["three"] in served
    assert len(served) == 7         # three.js, 4 add-ons and the 2 modules they import
    assert get(port, "/vendor/three-0.160.0/LICENSE")[0] == 404
    assert get(port, "/vendor/missing.js")[0] == 404


def test_only_well_formed_colors_are_used(tmp_path):
    """A URDF color is four finite numbers in [0, 1] and nothing more; any other rgba is ignored
    (the shape keeps no color) instead of reaching the scene."""
    colors = ["1 0 0 1", "0.5 0.5 0.5 1 extra", "2 0 0 1", "nan 0 0 1", "0.1 0.2 0.3"]
    visuals = "".join(f'<visual><geometry><box size="1 1 1"/></geometry>'
                      f'<material name="m{i}"><color rgba="{rgba}"/></material></visual>'
                      for i, rgba in enumerate(colors))
    urdf = tmp_path / "r.urdf"
    urdf.write_text(f"""<robot name="r"><link name="base"><inertial><mass value="1"/>
<inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>{visuals}</link></robot>""")
    viewer = arti.viz.Viewer(arti.load_urdf(str(urdf)), str(urdf), port=0)
    tab, reader, scene = open_tab(viewer)
    tab.close()
    shapes = [shape for body in scene["models"][0]["bodies"] for shape in body["shapes"]]
    assert len(shapes) == len(colors)
    assert shapes[0].get("color") == [1, 0, 0, 1]
    assert all("color" not in shape for shape in shapes[1:])


def test_apply_is_atomic(model):
    """A failing Viewer.apply() leaves earlier staged entries unapplied."""
    box = arti.viz.SceneObject("box", size=np.array([0.5, 0.5, 0.5]))
    viewer = arti.viz.Viewer([arti.viz.ModelInstance(model)], objects=[box], port=0)

    moved = np.eye(4)
    moved[0, 3] = 2.0
    bad_update = arti.viz.Update().object_pose(0, moved).object_pose(99, moved)
    with pytest.raises(IndexError):
        viewer.apply(bad_update)

    tab, reader, status = upgrade(viewer.port)
    assert status == 101
    try:
        assert read_frame(reader)[0] == 1  # scene
        opcode, payload = read_frame(reader)  # initial frame
        assert opcode == 1
        frame = json.loads(payload)
    finally:
        tab.close()
    assert frame["objects"][0]["pose"][0] == 0.0


def test_cone_scene_object_is_serialized(model):
    cone = arti.viz.SceneObject("cone", kind="cone", radius=0.15, length=0.4,
                                color=np.array([0.95, 0.65, 0.05, 0.35]))
    viewer = arti.viz.Viewer([arti.viz.ModelInstance(model)], objects=[cone], port=0)
    tab, reader, scene = open_tab(viewer)
    tab.close()
    shape = scene["objects"][0]["shapes"][0]
    assert shape["kind"] == "cone"
    assert shape["radius"] == pytest.approx(0.15)
    assert shape["length"] == pytest.approx(0.4)
    assert shape["color"] == pytest.approx([0.95, 0.65, 0.05, 0.35])
    with pytest.raises(ValueError):
        arti.viz.SceneObject("bad", kind="cone", radius=-0.1, length=0.4)
    with pytest.raises(ValueError):
        arti.viz.SceneObject("bad", kind="cone", radius=0.1, length=0.0)


def test_websocket_rfc6455_protocol_errors_and_pipelined_frames(model):
    viewer = arti.viz.Viewer(model, port=0)
    # Protocol violations: RSV bit set, fragmented control frame, reserved opcode -> close 1002.
    bad_frames = [
        client_frame(0x1, b"rsv", rsv=1),
        client_frame(0x9, b"frag", fin=False),
        client_frame(0x3, b"reserved"),
    ]
    for frame in bad_frames:
        tab, reader, _ = open_tab(viewer)
        tab.sendall(frame)
        opcode, payload = read_frame(reader)
        assert opcode == 0x8
        assert payload == struct.pack(">H", 1002)
        tab.close()

    # A WebSocket ping pipelined immediately after the HTTP upgrade headers is not dropped.
    key = base64.b64encode(os.urandom(16)).decode()
    ping = client_frame(0x9, b"pipe")
    handshake = (f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{viewer.port}\r\n"
                 f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                 f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode()
    with socket.create_connection(("127.0.0.1", viewer.port), timeout=5.0) as tab:
        tab.sendall(handshake + ping)
        reader = tab.makefile("rb")
        status = int(reader.readline().split()[1])
        assert status == 101
        while reader.readline() not in (b"\r\n", b""):
            pass
        assert read_frame(reader)[0] == 1  # scene
        assert read_frame(reader)[0] == 1  # initial frame
        assert read_frame(reader) == (0xA, b"pipe")


def test_tga_texture_is_served(model, tmp_path):
    (tmp_path / "part.stl").write_bytes(STL)
    (tmp_path / "tex.tga").write_bytes(b"TGA_DATA")
    obj = arti.viz.SceneObject("a", kind="mesh", mesh=str(tmp_path / "part.stl"))
    viewer = arti.viz.Viewer([arti.viz.ModelInstance(model)], objects=[obj], port=0)
    status, headers, body = get(viewer.port, "/mesh/tex.tga")
    assert status == 200
    assert "Content-Type: image/x-tga" in headers
    assert body == b"TGA_DATA"
