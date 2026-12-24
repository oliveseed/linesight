"""TCP bridge to the BeamNG vehicle extension, controlled by the user-mod GE bridge.

The BeamNG side is a vehicle Lua extension (``beamng/linesightVehicle.lua``) that
connects back to a TCP port opened here. Every 100 physics steps (50 ms at the
default 0.5 ms physics step) it streams one fixed-size state struct and blocks
until this process sends the next action, which makes each action cover exactly
100 physics steps.

No ``beamngpy`` is required: vehicle discovery and the connect/disconnect
commands go through the ``linesightBridge`` global extension that lives in the
BeamNG user mod. That extension exposes a small localhost JSON-lines control
socket and an in-simulator ImGui menu. It replaces the MCP control plane; the
legacy ``BeamNGMCP`` client below is kept only for benchmark/debug tooling.

The decision tick is aligned on the global simulation step inside the extension,
so all vehicles in a session block at the same physics tick and their
collector round-trips overlap instead of being serialised (see beamng/README.md).
"""

import json
import socket
import struct
import urllib.error
import urllib.request

HOST = "127.0.0.1"

# Must match STATE_FIELDS in beamng/linesightVehicle.lua.
STATE_FIELDS = [
    ("sim_time", "f"),          # approximately 0.05, 0.10, 0.15, ... (in seconds)
    ("throttle", "f"),          # [0, 1]
    ("brake", "f"),             # [0, 1]
    ("steering", "f"),          # [-1, 1]
    ("gear", "i"),              # gear
    ("rpm", "i"),               # engine rpm
    ("x", "f"),                 # car position in the world (meters)
    ("y", "f"),                 #
    ("z", "f"),                 #
    ("vx", "f"),                # car velocity in the world (meters/sec)
    ("vy", "f"),                #
    ("vz", "f"),                #
    ("roll_angular", "f"),
    ("pitch_angular", "f"),
    ("yaw_angular", "f"),
    ("forward_vector_x", "f"),  # unit vector attached to car and pointing forward
    ("forward_vector_y", "f"),  #
    ("forward_vector_z", "f"),  #
    ("up_vector_x", "f"),       # unit vector attached to car and pointing up (z-up)
    ("up_vector_y", "f"),       #
    ("up_vector_z", "f"),       #
    ("right_vector_x", "f"),    # unit vector attached to car and pointing right
    ("right_vector_y", "f"),    #
    ("right_vector_z", "f"),    #
    ("fl_slip", "f"),           # per-wheel skidding amounts
    ("fr_slip", "f"),           #
    ("rl_slip", "f"),           #
    ("rr_slip", "f"),           #
    ("fl_downforce", "f"),      # per-wheel down forces
    ("fr_downforce", "f"),      #
    ("rl_downforce", "f"),      #
    ("rr_downforce", "f"),      #
    ("fl_material", "i"),       # per-wheel contact materials
    ("fr_material", "i"),       #
    ("rl_material", "i"),       #
    ("rr_material", "i"),       #
    ("fl_braketemp", "i"),      # per-wheel brake temperatures
    ("fr_braketemp", "i"),      #
    ("rl_braketemp", "i"),      #
    ("rr_braketemp", "i"),      #
    ("damage_overall", "f"),
]
STATE_STRUCT = struct.Struct("<" + "".join(fmt for _, fmt in STATE_FIELDS))

DEFAULT_MCP_URL = "http://127.0.0.1:29292/mcp"
DEFAULT_BRIDGE_HOST = "127.0.0.1"
DEFAULT_BRIDGE_PORT = 29293
DEFAULT_EXTENSION = "linesightVehicle"


class Message:
    """Wire protocol message ids, mirrored by ``Message`` in the Lua extension."""

    RESET = 1
    RESET_TELEPORT = 2
    SET_ACTION = 3
    STEP_COMPLETE = 100


class BridgeError(RuntimeError):
    """Raised when the BeamNG user-mod bridge cannot be reached or returns an error."""


class BeamNGBridge:
    """Line-delimited JSON control client for the in-game ``linesightBridge``.

    The bridge extension listens on localhost and accepts short request/response
    connections. This avoids MCP and beamngpy entirely while still allowing the
    collector to discover vehicles and ask a vehicle VM to load/connect the
    vehicle extension.
    """

    def __init__(self, host=DEFAULT_BRIDGE_HOST, port=DEFAULT_BRIDGE_PORT, timeout=5.0):
        self.host = host
        self.port = int(port)
        self.timeout = timeout

    def request(self, cmd, **arguments):
        payload = {"cmd": cmd, **arguments}
        body = json.dumps(payload).encode("utf-8") + b"\n"
        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
                sock.settimeout(self.timeout)
                sock.sendall(body)
                raw = bytearray()
                while b"\n" not in raw:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    raw.extend(chunk)
        except OSError as exc:
            raise BridgeError(
                f"cannot reach Linesight BeamNG bridge at {self.host}:{self.port}: {exc} "
                "(is the linesightBridge extension loaded in BeamNG?)"
            ) from exc

        line = bytes(raw).split(b"\n", 1)[0].strip()
        if not line:
            raise BridgeError(f"empty response from BeamNG bridge at {self.host}:{self.port}")
        try:
            response = json.loads(line.decode("utf-8", "replace"))
        except json.JSONDecodeError as exc:
            raise BridgeError(f"invalid bridge response: {line[:500]!r}") from exc
        if not response.get("ok"):
            raise BridgeError(str(response.get("error", "unknown bridge error")))
        return response

    def ping(self):
        return self.request("ping")

    def list_vehicles(self):
        """Return the spawned vehicles, sorted by id (stable across reconnects)."""
        vehicles = self.request("list_vehicles").get("vehicles", [])
        return sorted(vehicles, key=lambda vehicle: int(vehicle["id"]))

    def connect_vehicle(self, vehicle_id, port, extension_name=DEFAULT_EXTENSION):
        return self.request(
            "connect",
            vehicle_id=int(vehicle_id),
            port=int(port),
            extension=extension_name,
        )

    def disconnect_vehicle(self, vehicle_id=None, all_vehicles=False, extension_name=DEFAULT_EXTENSION):
        arguments = {"extension": extension_name}
        if all_vehicles:
            arguments["all"] = True
        else:
            arguments["vehicle_id"] = int(vehicle_id)
        return self.request("disconnect", **arguments)


class MCPError(RuntimeError):
    """Raised when the BeamNG MCP bridge cannot be reached or returns an error."""


class BeamNGMCP:
    """Legacy MCP JSON-RPC client retained for benchmark/debug scripts.

    The normal Linesight interface no longer uses MCP; see ``BeamNGBridge``.
    """

    def __init__(self, url=DEFAULT_MCP_URL, timeout=20.0):
        self.url = url
        self.timeout = timeout
        self._next_id = 0

    def _rpc(self, method, params):
        self._next_id += 1
        body = json.dumps(
            {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params}
        ).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8", "replace")
        except (urllib.error.URLError, OSError) as exc:
            raise MCPError(f"cannot reach BeamNG MCP server at {self.url}: {exc}") from exc

        # The server may answer with a plain JSON document or an SSE frame.
        if raw.lstrip().startswith(("event:", "data:")):
            payloads = [line[5:].strip() for line in raw.splitlines() if line.startswith("data:")]
            raw = payloads[-1] if payloads else "{}"

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MCPError(f"invalid MCP response: {raw[:500]!r}") from exc

        if "error" in payload:
            raise MCPError(f"MCP error on {method}: {payload['error']}")
        return payload.get("result", {})

    def call_tool(self, name, **arguments):
        """Call an MCP tool and return its textual result."""
        result = self._rpc("tools/call", {"name": name, "arguments": arguments})
        text = "\n".join(item.get("text", "") for item in result.get("content", []))
        if result.get("isError"):
            raise MCPError(f"tool {name} failed: {text}")
        return text

    def list_vehicles(self):
        """Return the spawned vehicles, sorted by id (stable across reconnects)."""
        raw = self.call_tool("get_vehicles")
        try:
            vehicles = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MCPError(f"unexpected get_vehicles payload: {raw[:500]!r}") from exc
        return sorted(vehicles, key=lambda vehicle: vehicle["id"])

    def run_vehicle_lua(self, vehicle_id, code):
        """Execute Lua in one vehicle VM.

        The MCP tool is asynchronous (its reply describes the previous call), so
        results are not read back; callers must observe effects instead.
        """
        return self.call_tool("run_lua_vehicle", id=vehicle_id, code=code)


class VehicleInterface:
    """Collector side of the BeamNG vehicle protocol.

    Parameters
    ----------
    PORT:
        TCP port this collector listens on. The vehicle extension connects to it.
    vehicle_index / vehicle_id:
        Which spawned vehicle to drive. By default the vehicle is chosen by
        position in the id-sorted vehicle list: ``PORT - base_tmi_port``. Passing
        ``vehicle_id`` pins an exact BeamNG vehicle id instead.
    """

    def __init__(
        self,
        PORT,
        vehicle_index=None,
        vehicle_id=None,
        bridge_host=None,
        bridge_port=None,
        extension_name=None,
        connect_timeout_s=30.0,
    ):
        from config_files import config_copy

        base_port = getattr(config_copy, "base_tmi_port", 8478)
        bridge_host = (
            bridge_host
            or getattr(config_copy, "beamng_bridge_host", None)
            or DEFAULT_BRIDGE_HOST
        )
        bridge_port = (
            bridge_port
            or getattr(config_copy, "beamng_bridge_port", None)
            or DEFAULT_BRIDGE_PORT
        )
        extension_name = (
            extension_name
            or getattr(config_copy, "beamng_vehicle_extension", None)
            or DEFAULT_EXTENSION
        )

        self.bridge = BeamNGBridge(bridge_host, bridge_port)
        self.extension_name = extension_name
        self.vehicle_id = self._resolve_vehicle_id(PORT, base_port, vehicle_index, vehicle_id)

        print(PORT, vehicle_index, vehicle_id)

        # Listen *before* asking the game to connect, otherwise the Lua side can
        # race ahead and hit ECONNREFUSED.
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((HOST, PORT))
        self.server.listen(1)
        self.server.settimeout(connect_timeout_s)

        try:
            self._load_extension(PORT)

            print(f"Waiting for Lua on port {PORT} (vehicle {self.vehicle_id})...")
            try:
                self.sock, addr = self.server.accept()
            except socket.timeout as exc:
                raise TimeoutError(
                    f"vehicle {self.vehicle_id} did not connect to port {PORT} within "
                    f"{connect_timeout_s:.0f}s (is the '{self.extension_name}' extension "
                    f"installed in the BeamNG user folder and the linesightBridge mod active?)"
                ) from exc
        finally:
            self.server.close()
        print("Connected:", addr)

        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def _resolve_vehicle_id(self, port, base_port, vehicle_index, vehicle_id):
        if vehicle_id is not None:
            return int(vehicle_id)
        index = vehicle_index if vehicle_index is not None else port - base_port
        vehicles = self.bridge.list_vehicles()
        print(index, vehicles)
        if not 0 <= index < len(vehicles):
            raise RuntimeError(
                f"no vehicle at index {index} for port {port}: only {len(vehicles)} "
                f"vehicle(s) spawned ({[v['id'] for v in vehicles]})"
            )
        return int(vehicles[index]["id"])

    def _load_extension(self, port):
        # The bridge extension reloads linesightVehicle from scratch so every
        # collector starts from a clean socket, then tells it to connect here.
        self.bridge.connect_vehicle(self.vehicle_id, port, self.extension_name)

    def get_visual_input(self, vis_type="color"):
        raise NotImplementedError(
            "camera frames are not available over the Linesight bridge; "
            "the BeamNG policy is visionless"
        )

    def get_state(self):
        values = STATE_STRUCT.unpack(self._recv_exact(STATE_STRUCT.size))
        state = dict(zip((name for name, _ in STATE_FIELDS), values))

        state["position"]           = (state.pop("x"),                  state.pop("y"),                 state.pop("z"))
        state["velocity"]           = (state.pop("vx"),                 state.pop("vy"),                state.pop("vz"))
        state["angular_velocity"]   = (state.pop("roll_angular"),       state.pop("pitch_angular"),     state.pop("yaw_angular"))
        state["forward_vector"]     = (state.pop("forward_vector_x"),   state.pop("forward_vector_y"),  state.pop("forward_vector_z"))
        state["up_vector"]          = (state.pop("up_vector_x"),        state.pop("up_vector_y"),       state.pop("up_vector_z"))
        state["right_vector"]       = (state.pop("right_vector_x"),     state.pop("right_vector_y"),    state.pop("right_vector_z"))
        state["slips"]              = (state.pop("fl_slip"),        state.pop("fr_slip"),       state.pop("rl_slip"),       state.pop("rr_slip"))
        state["downforces"]         = (state.pop("fl_downforce"),   state.pop("fr_downforce"),  state.pop("rl_downforce"),  state.pop("rr_downforce"))
        state["materials"]          = (state.pop("fl_material"),    state.pop("fr_material"),   state.pop("rl_material"),   state.pop("rr_material"))
        state["braketemps"]         = (state.pop("fl_braketemp"),   state.pop("fr_braketemp"),  state.pop("rl_braketemp"),  state.pop("rr_braketemp"))
        return state

    def reset(self):
        self.sock.sendall(
            struct.pack("<I", Message.RESET)
        )

    def reset_and_teleport(self, pos, rot):
        self.sock.sendall(
            struct.pack("<I6f", Message.RESET_TELEPORT, *pos, *rot)
        )

    def send_action(self, left, right, center, throttle, brake, reset_throttle, reset_brake):
        self.sock.sendall(
            struct.pack("<I7B", Message.SET_ACTION, left, right, center, throttle, brake, reset_throttle, reset_brake)
        )

    def step_complete(self):
        self.sock.sendall(
            struct.pack("<I", Message.STEP_COMPLETE)
        )

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass
        try:
            self.bridge.disconnect_vehicle(self.vehicle_id, extension_name=self.extension_name)
        except BridgeError:
            pass

    def _recv_exact(self, n):
        data = bytearray()
        while len(data) < n:
            chunk = self.sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError
            data.extend(chunk)
        return data
