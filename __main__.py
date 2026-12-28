import asyncio
import io
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from typing import List, Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Header, Depends, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from PIL import Image
from pydantic import BaseModel

from manager import ChatManager

# ── llama-server subprocess management ──

llama_process: subprocess.Popen | None = None

def load_active_config() -> dict:
    """Read config.json and merge with the selected model configuration in configs/."""
    try:
        with open("config.json", "r", encoding="utf-8") as f:
            main_cfg = json.load(f)
        selected_model = main_cfg.get("selected_model", "")
        cfg = {}
        if selected_model:
            sub_path = os.path.join("configs", f"{selected_model}.json")
            if os.path.exists(sub_path):
                with open(sub_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
        cfg["host"] = main_cfg.get("host", "http://127.0.0.1:11434")
        return cfg
    except Exception as e:
        print(f"[startup] Could not read config: {e}")
        return {}

def load_llama_server_config():
    """Read the llama_server block from the active model configuration."""
    cfg = load_active_config()
    return cfg.get("llama_server", {})

def port_is_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        result = sock.connect_ex((host, port))
        sock.close()
        return result == 0
    except Exception:
        return False

def spawn_llama_server(cfg: dict) -> subprocess.Popen | None:
    """Launch llama-server as a subprocess. Returns None on failure."""
    executable = cfg.get("executable", "llama-server")
    model = cfg.get("model", "")
    if not model:
        print("[startup] No 'model' path in config llama_server section — skipping llama-server")
        return None

    host = cfg.get("host", "127.0.0.1")
    port = cfg.get("port", 11434)
    ctx = cfg.get("context_size", 4096)
    extra = cfg.get("extra_args", [])

    cmd = (
        [executable, "-m", model, "-c", str(ctx), "--host", host, "--port", str(port)]
        + extra
    )

    print(f"[startup] Spawning: {' '.join(cmd)}")
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=os.setsid,          # own process group so killpg works
        )
        return proc
    except FileNotFoundError:
        print(f"[startup] '{executable}' not found on PATH. Is llama-server installed?")
        return None
    except Exception as e:
        print(f"[startup] Failed to start llama-server: {e}")
        return None

async def wait_for_llama(cfg: dict, timeout: int = 30) -> bool:
    """Poll the TCP port until llama-server is listening, up to `timeout` seconds."""
    host = cfg.get("host", "127.0.0.1")
    port = cfg.get("port", 11434)

    if port_is_open(host, port):
        print(f"[startup] llama-server already listening on {host}:{port}")
        return True

    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if port_is_open(host, port):
            elapsed = time.monotonic() - start
            print(f"[startup] llama-server ready on {host}:{port} ({elapsed:.1f}s)")
            return True
        await asyncio.sleep(0.5)

    print(f"[startup] Timed out ({timeout}s) waiting for llama-server on {host}:{port}")
    return False

def kill_llama_server():
    """SIGTERM the process group, escalate to SIGKILL if it doesn't stop."""
    global llama_process
    if llama_process is None:
        return
    print("[shutdown] Stopping llama-server ...")
    try:
        pgid = os.getpgid(llama_process.pid)
        os.killpg(pgid, signal.SIGTERM)
        try:
            llama_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, signal.SIGKILL)
            llama_process.wait(timeout=2)
        print("[shutdown] llama-server stopped")
    except ProcessLookupError:
        pass  # already dead
    except Exception as e:
        print(f"[shutdown] Error stopping llama-server: {e}")
    finally:
        llama_process = None


# ── Lifespan (startup / shutdown hooks) ──

@asynccontextmanager
async def lifespan(app: FastAPI):
    global llama_process
    cfg = load_llama_server_config()

    # Read top-level api_key — if set we're using an external API, no need
    # to waste resources running a local llama-server
    top_cfg = load_active_config()
    using_external_api = bool(top_cfg.get("api_key", ""))

    if using_external_api:
        print("[startup] API key present — skipping local llama-server launch")
    elif cfg:
        # Only spawn if nothing is already listening on the port
        if not port_is_open(cfg.get("host", "127.0.0.1"), cfg.get("port", 11434)):
            llama_process = spawn_llama_server(cfg)
            if llama_process:
                ready = await wait_for_llama(cfg)
                if not ready:
                    print("[startup] WARNING: llama-server may not be ready — requests will fail")
        else:
            print("[startup] Port already occupied — skipping llama-server launch")
    else:
        print("[startup] No llama_server config — skipping backend launch")

    yield  # ← uvicorn runs here

    kill_llama_server()


app = FastAPI(lifespan=lifespan)
chat = ChatManager()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

async def verify_passcode(x_passcode: Optional[str] = Header(None)):
    if x_passcode != chat.get_passcode():
        raise HTTPException(status_code=401, detail="Invalid Neural Key")
    return x_passcode

# --- MODELS ---
class LoginRequest(BaseModel):
    passcode: str

class InitRequest(BaseModel):
    character: str
    user: str

class ChatRequest(BaseModel):
    message: str
    history: List[Dict[str, str]]
    max_tokens: Optional[int] = None

class SaveRequest(BaseModel):
    name: str
    history: List[Dict[str, str]]

class EntityRequest(BaseModel):
    name: str
    data: Dict[str, str]

class DownloadRequest(BaseModel):
    external_id: str

class SelectConfigRequest(BaseModel):
    config_name: str

# --- PAGE ROUTES ---
@app.get("/")
async def serve_home():
    return FileResponse("index.html")

@app.get("/hub")
async def serve_hub():
    return FileResponse("hub.html")

@app.get("/setup")
async def serve_setup():
    return FileResponse("setup.html")

@app.get("/setupsearch")
async def serve_setup_search():
    return FileResponse("setupsearch.html")

@app.get("/chat")
async def serve_chat():
    return FileResponse("chat.html")

@app.get("/manage")
async def serve_manage():
    return FileResponse("manage.html")

# --- AUTH API ---
@app.post("/login")
async def login(req: LoginRequest):
    if req.passcode == chat.get_passcode():
        return {"status": "authorized"}
    raise HTTPException(status_code=401, detail="Access Denied")

@app.get("/favicon.ico")
async def serve_hub():
    return FileResponse("favicon.ico")

# --- CONFIGURATION ENDPOINTS ---
@app.get("/configs")
async def list_configs(auth: str = Depends(verify_passcode)):
    config_dir = "./configs"
    if not os.path.exists(config_dir):
        os.makedirs(config_dir)

    configs_list = []
    for file in sorted(os.listdir(config_dir)):
        if file.endswith(".json"):
            file_path = os.path.join(config_dir, file)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                configs_list.append({
                    "filename": file,
                    "model_name": data.get("model_name", "Unknown"),
                    "model_subtitle": data.get("model_subtitle", "")
                })
            except Exception:
                configs_list.append({
                    "filename": file,
                    "model_name": "Error reading config",
                    "model_subtitle": ""
                })
    return configs_list

@app.post("/config/select")
async def select_config(req: SelectConfigRequest, auth: str = Depends(verify_passcode)):
    global llama_process

    clean_name = req.config_name.removesuffix(".json")
    target_path = os.path.join("configs", f"{clean_name}.json")

    if not os.path.exists(target_path):
        raise HTTPException(status_code=404, detail=f"Config '{clean_name}.json' not found in configs directory.")

    # 1. Update config.json with the new selection
    main_cfg_path = "config.json"
    main_cfg = {}
    if os.path.exists(main_cfg_path):
        try:
            with open(main_cfg_path, "r", encoding="utf-8") as f:
                main_cfg = json.load(f)
        except Exception:
            pass

    main_cfg["selected_model"] = clean_name
    with open(main_cfg_path, "w", encoding="utf-8") as f:
        json.dump(main_cfg, f, indent=4)

    # 2. Terminate running llama-server process
    kill_llama_server()

    # 3. Reload in-memory ChatManager configurations
    chat.reload_config()

    # 4. Relaunch llama-server with newly selected configuration
    cfg = load_llama_server_config()
    top_cfg = load_active_config()
    using_external_api = bool(top_cfg.get("api_key", ""))

    if not using_external_api and cfg:
        if not port_is_open(cfg.get("host", "127.0.0.1"), cfg.get("port", 11434)):
            llama_process = spawn_llama_server(cfg)
            if llama_process:
                ready = await wait_for_llama(cfg)
                if not ready:
                    print("[startup] WARNING: llama-server may not be ready — requests will fail")

    return {"status": "success", "selected_model": clean_name, "message": f"Successfully loaded configuration '{clean_name}'."}

# --- CORE API ---
@app.get("/config")
async def get_config(auth: str = Depends(verify_passcode)):
    char_list = []
    for name in chat.get_available("characters"):
        try:
            data = chat.get_entity("characters", name)
            tagline = data.get("tagline", "No tagline set.")
        except Exception:
            tagline = "No tagline set."
        char_list.append({"name": name, "tagline": tagline})

    user_list = []
    for name in chat.get_available("users"):
        try:
            data = chat.get_entity("users", name)
            tagline = data.get("description", "No tagline set.")[:16] + "..."
        except Exception:
            tagline = "No tagline set."
        user_list.append({"name": name, "tagline": tagline})

    return {
        "characters": char_list,
        "users": chat.get_available("users"),
        "saves": chat.get_available("saves"),
        "theme_color": chat.get_theme_color(),
        "context_window": chat.config.get("context_window", 4096),
        "num_predict": chat.config.get("num_predict", 200)
    }

@app.get("/saves")
async def get_saves(auth: str = Depends(verify_passcode)):
    return chat.get_available("saves")

@app.post("/initialize")
async def initialize(req: InitRequest, auth: str = Depends(verify_passcode)):
    try:
        greeting = chat.initialize_protocol(req.character, req.user)
        initial_messages = chat._build_initial_messages()
        system_tokens = sum(len(msg["content"]) + 60 for msg in initial_messages) // 4
        return {"greeting": greeting, "system_prompt_tokens": system_tokens}
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.post("/chat")
async def chat_endpoint(req: ChatRequest, auth: str = Depends(verify_passcode)):
    try:
        return StreamingResponse(
            chat.stream_chat(req.message, req.history, req.max_tokens),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/save")
async def save_chat(req: SaveRequest, auth: str = Depends(verify_passcode)):
    try:
        msg = chat.save_chat(req.name, req.history)
        return {"status": "success", "message": msg}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/load/{save_name}")
async def load_chat(save_name: str, auth: str = Depends(verify_passcode)):
    try:
        history = chat.load_chat(save_name)
        initial_messages = chat._build_initial_messages()
        system_tokens = sum(len(msg["content"]) + 60 for msg in initial_messages) // 4
        return {
            "char_name": chat.char_name,
            "user_name": chat.user_name,
            "history": history,
            "system_prompt_tokens": system_tokens
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/delete/{save_name}")
async def delete_chat(save_name: str, auth: str = Depends(verify_passcode)):
    try:
        msg = chat.delete_entity("saves", save_name)
        return {"status": "success", "message": msg}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- MANAGEMENT API ---
@app.get("/entities/{category}")
async def list_entities(category: str, auth: str = Depends(verify_passcode)):
    if category not in ["characters", "users"]:
        raise HTTPException(status_code=400, detail="Invalid category")
    return chat.get_available(category)

@app.get("/entities/{category}/{name}")
async def get_entity_details(category: str, name: str, auth: str = Depends(verify_passcode)):
    try:
        return chat.get_entity(category, name)
    except Exception:
        raise HTTPException(status_code=404, detail="Entity not found")

@app.post("/entities/{category}")
async def update_entity(category: str, req: EntityRequest, auth: str = Depends(verify_passcode)):
    if category not in ["characters", "users"]:
        raise HTTPException(status_code=400, detail="Invalid category")
    try:
        msg = chat.save_entity(category, req.name, req.data)
        return {"status": "success", "message": msg}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/entities/{category}/{name}")
async def delete_entity(category: str, name: str, auth: str = Depends(verify_passcode)):
    try:
        msg = chat.delete_entity(category, name)
        # Clean up any trailing profile picture file when character is purged
        if category == "characters":
            for ext in [".png", ".jpg", ".jpeg", ".webp", ".gif"]:
                p = f"./characters/{name}{ext}"
                if os.path.exists(p):
                    os.remove(p)
        return {"status": "success", "message": msg}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/character_img/{name}")
async def get_character_image(name: str):
    extensions = [".png", ".jpg", ".jpeg", ".webp", ".gif"]
    for ext in extensions:
        file_path = f"./characters/{name}{ext}"
        if os.path.exists(file_path):
            return FileResponse(file_path)
    if os.path.exists("Placeholder.png"):
        return FileResponse("Placeholder.png")
    raise HTTPException(status_code=404, detail="Placeholder image missing")

@app.post("/upload_img/{name}")
async def upload_image(name: str, file: UploadFile = File(...), auth: str = Depends(verify_passcode)):
    try:
        img_bytes = await file.read()
        image = Image.open(io.BytesIO(img_bytes))

        # 1. Calculate center square cropping bounds
        w, h = image.size
        min_dim = min(w, h)
        left = (w - min_dim) / 2
        top = (h - min_dim) / 2
        right = (w + min_dim) / 2
        bottom = (h + min_dim) / 2

        image = image.crop((left, top, right, bottom))

        # 2. Resize efficiently to target 1:1 aspect scale matrix
        image = image.resize((512, 512), Image.Resampling.LANCZOS)

        # 3. Clean up any other conflicting formats and save down clean PNG data
        for ext in [".jpg", ".jpeg", ".webp", ".gif"]:
            p = f"./characters/{name}{ext}"
            if os.path.exists(p):
                os.remove(p)

        out_path = f"./characters/{name}.png"
        image.save(out_path, "PNG")
        return {"status": "success", "message": "Image stabilized to 512x512 matrix matrix configuration."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image processing breakdown: {str(e)}")

class PreloadRequest(BaseModel):
    history: List[Dict[str, str]] = []

@app.post("/preload-progress")
async def preload_progress(req: PreloadRequest, auth: str = Depends(verify_passcode)):
    try:
        return StreamingResponse(
            chat.preload_chat_stream(req.history),
            media_type="text/event-stream"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
