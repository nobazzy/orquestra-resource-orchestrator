"""
telemetry_server.py
────────────────────
Servidor WebSocket que recebe telemetria em push de qualquer processo.
Qualquer aplicação — jogo, Blender, simulador, script Python —
vira cliente com ~10 linhas de código.

Protocolo: JSON simples sobre WebSocket.
  → Cliente envia: { "vram_percent": 85, "gpu_util": 92, ... }
  ← Servidor responde: { "status": "ok", "workload": "gaming", "iteration": 3 }

Porta padrão: 8765

Exemplos de cliente:
  Python:     ver telemetry_client_example.py
  JavaScript: ver abaixo em CLIENTS
"""

import asyncio
import json
import logging
import time
import threading
from dataclasses import dataclass, field, asdict
from typing import Optional, Callable, Set
from datetime import datetime

logger = logging.getLogger(__name__)


# ── Mensagem recebida ─────────────────────────────────────────

@dataclass
class TelemetryMessage:
    vram_used_gb:    float = 0.0
    vram_percent:    float = 0.0
    ram_percent:     float = 0.0
    gpu_util:        float = 0.0
    batch_time:      float = 1.0
    throughput:      float = 0.0
    offload_active:  bool  = False
    temperature_c:   Optional[float] = None
    source:          str   = "unknown"    # quem enviou (nome do processo)
    received_at:     float = field(default_factory=time.time)

    @classmethod
    def from_dict(cls, data: dict) -> "TelemetryMessage":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def to_state_payload(self) -> dict:
        """Converte para o formato que o orquestrador espera."""
        return {
            "vram_used_gb":   self.vram_used_gb,
            "vram_percent":   self.vram_percent,
            "ram_percent":    self.ram_percent,
            "gpu_util":       self.gpu_util,
            "batch_time":     self.batch_time,
            "throughput":     self.throughput,
            "offload_active": self.offload_active,
            "temperature_c":  self.temperature_c,
        }


# ── Servidor WebSocket ────────────────────────────────────────

class TelemetryServer:
    """
    Servidor WebSocket para receber telemetria em tempo real.

    O loop do orquestrador pode ser acionado via push (evento)
    ao invés do polling de 30s — resposta imediata a mudanças.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8765,
        on_telemetry: Optional[Callable[[TelemetryMessage], None]] = None,
    ):
        self._host         = host
        self._port         = port
        self._on_telemetry = on_telemetry
        self._clients: Set = set()
        self._last_message: Optional[TelemetryMessage] = None
        self._message_count = 0
        self._running       = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # ── Start / Stop ──────────────────────────────────────────

    def start_background(self) -> None:
        """Inicia o servidor em thread de background (não bloqueia)."""
        thread = threading.Thread(target=self._run_in_thread, daemon=True)
        thread.start()
        logger.info(f"TelemetryServer iniciado em background: ws://{self._host}:{self._port}")

    def _run_in_thread(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._serve())

    async def _serve(self) -> None:
        try:
            import websockets
            self._running = True
            async with websockets.serve(self._handle_client, self._host, self._port):
                logger.info(f"WebSocket escutando em ws://{self._host}:{self._port}")
                await asyncio.Future()   # roda indefinidamente
        except ImportError:
            logger.error("websockets não instalado. Execute: pip install websockets")
        except Exception as e:
            logger.error(f"Erro no servidor WebSocket: {e}")

    # ── Handler de cliente ────────────────────────────────────

    async def _handle_client(self, websocket, path="") -> None:
        self._clients.add(websocket)
        client_addr = websocket.remote_address
        logger.info(f"Cliente conectado: {client_addr}  (total: {len(self._clients)})")

        try:
            async for raw in websocket:
                await self._process_message(websocket, raw)
        except Exception as e:
            logger.debug(f"Cliente {client_addr} desconectado: {e}")
        finally:
            self._clients.discard(websocket)
            logger.info(f"Cliente desconectado: {client_addr}  (total: {len(self._clients)})")

    async def _process_message(self, websocket, raw: str) -> None:
        try:
            data = json.loads(raw)
            msg  = TelemetryMessage.from_dict(data)
            self._last_message = msg
            self._message_count += 1

            logger.debug(
                f"Telemetria recebida de '{msg.source}': "
                f"VRAM={msg.vram_percent:.0f}%  GPU={msg.gpu_util:.0f}%  RAM={msg.ram_percent:.0f}%"
            )

            # Chama callback do orquestrador
            if self._on_telemetry:
                self._on_telemetry(msg)

            # Responde ao cliente
            response = {
                "status":    "ok",
                "iteration": self._message_count,
                "timestamp": datetime.utcnow().isoformat(),
            }
            await websocket.send(json.dumps(response))

        except json.JSONDecodeError as e:
            logger.warning(f"JSON inválido recebido: {e}")
            await websocket.send(json.dumps({"status": "error", "reason": "invalid json"}))
        except Exception as e:
            logger.error(f"Erro ao processar mensagem: {e}")

    # ── Broadcast ─────────────────────────────────────────────

    async def _broadcast(self, message: dict) -> None:
        """Envia uma mensagem para todos os clientes conectados."""
        if not self._clients:
            return
        raw = json.dumps(message)
        dead = set()
        for ws in self._clients:
            try:
                await ws.send(raw)
            except Exception:
                dead.add(ws)
        self._clients -= dead

    def broadcast_decision(self, decision_summary: dict) -> None:
        """Envia o resultado de uma decisão para todos os clientes (thread-safe)."""
        if self._loop and self._running:
            asyncio.run_coroutine_threadsafe(
                self._broadcast({"type": "decision", **decision_summary}),
                self._loop,
            )

    # ── Getters ───────────────────────────────────────────────

    @property
    def last_message(self) -> Optional[TelemetryMessage]:
        return self._last_message

    @property
    def message_count(self) -> int:
        return self._message_count

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def is_running(self) -> bool:
        return self._running


# ── Cliente de exemplo ────────────────────────────────────────

CLIENT_PYTHON_EXAMPLE = '''
# telemetry_client_example.py
# Envie este código para qualquer processo que você queira monitorar.

import asyncio, json, websockets

async def send_telemetry():
    uri = "ws://localhost:8765"
    async with websockets.connect(uri) as ws:
        # Envie um dict com as métricas disponíveis
        payload = {
            "source":        "meu_jogo",       # identificador do processo
            "vram_percent":  85.0,
            "gpu_util":      92.0,
            "ram_percent":   55.0,
            "batch_time":    0.018,             # tempo de frame (s)
            "throughput":    55.0,              # fps ou samples/s
            "offload_active": False,
            "temperature_c": 78.0,             # temperatura da GPU (opcional)
        }
        await ws.send(json.dumps(payload))
        response = json.loads(await ws.recv())
        print(f"Servidor respondeu: {response}")

asyncio.run(send_telemetry())
'''

CLIENT_JS_EXAMPLE = '''
// Para integrar em um jogo web ou dashboard JS:
const ws = new WebSocket("ws://localhost:8765");

ws.onopen = () => {
  const payload = {
    source: "browser_game",
    vram_percent: 72,
    gpu_util: 88,
    ram_percent: 60,
    batch_time: 0.016,
    throughput: 62,
    offload_active: false,
  };
  ws.send(JSON.stringify(payload));
};

ws.onmessage = (event) => {
  const resp = JSON.parse(event.data);
  console.log("Orquestrador:", resp);
};
'''


# ── Execução direta (demo) ────────────────────────────────────

if __name__ == "__main__":
    import time as _time
    logging.basicConfig(level=logging.INFO)

    received = []

    def on_telemetry(msg: TelemetryMessage):
        received.append(msg)
        print(f"  → Telemetria: VRAM={msg.vram_percent}%  GPU={msg.gpu_util}%  source={msg.source}")

    server = TelemetryServer(port=8765, on_telemetry=on_telemetry)
    server.start_background()

    print(f"Servidor rodando em ws://localhost:8765")
    print(f"Código de cliente Python:\n{CLIENT_PYTHON_EXAMPLE}")
    print("Aguardando conexões... (Ctrl+C para sair)")

    try:
        while True:
            _time.sleep(1)
    except KeyboardInterrupt:
        print(f"\nMensagens recebidas: {server.message_count}")
