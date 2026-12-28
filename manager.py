import json
import os
import requests  # Clean, standard library with no extra overhead


class _ThinkTagFilter:
    """Remove inline <think> blocks without leaking tags split across chunks."""

    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self):
        self.pending = ""
        self.in_think = False

    @staticmethod
    def _suffix_prefix_length(value, marker):
        limit = min(len(value), len(marker) - 1)
        for size in range(limit, 0, -1):
            if value[-size:].lower() == marker[:size]:
                return size
        return 0

    def push(self, text):
        self.pending += text
        output = []
        while self.pending:
            marker = self.CLOSE if self.in_think else self.OPEN
            position = self.pending.lower().find(marker)
            if position >= 0:
                if not self.in_think:
                    output.append(self.pending[:position])
                self.pending = self.pending[position + len(marker):]
                self.in_think = not self.in_think
                continue
            keep = self._suffix_prefix_length(self.pending, marker)
            ready = self.pending[:-keep] if keep else self.pending
            if not self.in_think:
                output.append(ready)
            self.pending = self.pending[-keep:] if keep else ""
            break
        return "".join(output)

    def finish(self):
        result = "" if self.in_think else self.pending
        self.pending = ""
        return result

class ChatManager:
    def __init__(self):
        self.char_name = None
        self.user_name = None
        self.char_data = None
        self.user_data = None
        self.config = self._load_config()

        # Force a proper outbound loopback address if config points to a listening binding
        raw_host = self.config.get("host", "http://127.0.0.1:11434")
        if "0.0.0.0" in raw_host:
            self.host = raw_host.replace("0.0.0.0", "127.0.0.1")
        else:
            self.host = raw_host
        # Ensure directories exist
        for folder in ["characters", "users", "saves", "configs"]:
            if not os.path.exists(f"./{folder}"):
                os.makedirs(f"./{folder}")

    def _load_config(self):
        default_config = {
            "host": "http://127.0.0.1:11434",
            "system_prompt": "You are {char_name}. Stay in character. User is {user_name}.",
            "passcode": "1234",
            "temperature": 0.7,
            "top_p": 0.7,
            "top_k": 40,
            "min_p": 0.4,
            "repeat_penalty": 1.2,
            "presence_penalty": 0.0,
            "num_predict": 200,
            "context_window": 4096,  # Default context window constraint for your 8GB GPU
            "cai_token": ""
        }
        try:
            with open("config.json", "r", encoding="utf-8") as f:
                main_cfg = json.load(f)

            host = main_cfg.get("host", "http://127.0.0.1:11434")
            passcode = main_cfg.get("passcode", default_config["passcode"])
            selected_model = main_cfg.get("selected_model", "")

            sub_cfg = {}
            if selected_model:
                sub_config_path = os.path.join("configs", f"{selected_model}.json")
                if os.path.exists(sub_config_path):
                    with open(sub_config_path, "r", encoding="utf-8") as f:
                        sub_cfg = json.load(f)

            merged_config = {**default_config, **sub_cfg}
            merged_config["host"] = host
            merged_config["passcode"] = passcode
            return merged_config
        except Exception:
            return default_config
    def reload_config(self):
        """Reload configuration settings into memory."""
        self.config = self._load_config()
        raw_host = self.config.get("host", "http://127.0.0.1:11434")
        if "0.0.0.0" in raw_host:
            self.host = raw_host.replace("0.0.0.0", "127.0.0.1")
        else:
            self.host = raw_host

    def get_passcode(self):
        return self.config.get("passcode", "1234")

    def get_available(self, category):
        path = f"./{category}"
        files = [f.replace(".json", "") for f in os.listdir(path) if f.endswith(".json")]
        return sorted(files)

    def get_theme_color(self):
        return self.config.get("theme_color", "#6750A4")

    def load_json(self, category, name):
        with open(f"./{category}/{name}.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def get_entity(self, category, name):
        return self.load_json(category, name)

    def save_entity(self, category, name, data):
        with open(f"./{category}/{name}.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        return f"{category.capitalize()} {name} updated."

    def delete_entity(self, category, name):
        os.remove(f"./{category}/{name}.json")
        return f"{category.capitalize()} {name} purged."

    def initialize_protocol(self, char_name, user_name):
        self.char_name = char_name
        self.user_name = user_name
        self.char_data = self.load_json("characters", char_name)
        self.user_data = self.load_json("users", user_name)
        return self.char_data.get("greeting", "Connection established.").replace("{{user}}", user_name).replace("{{char}}", char_name)

    def _build_system_prompt(self):
        prompt = self.config.get("system_prompt", "")
        finished =  prompt.format(
            char_name=self.char_name,
            user_name=self.user_name,
            char_desc=self.char_data.get('description', ''),
            user_desc=self.user_data.get('description', '')
        )
        #print(finished)
        return finished

    def _build_initial_messages(self):
        """Build opening messages in the format selected by the active config."""
        if self.config.get("system_prompt") is not False:
            system_content = self._build_system_prompt()
            return [
                {
                    "role": "user",
                    "content": f"[System Initialization Instructions]:\n{system_content}",
                },
                {
                    "role": "user",
                    "content": "The first message uses <narrative_hook> to set the scene, once. Every message after this ignores it completely — no recaps, no scenario restatement.",
                },
            ]

        user_desc = self.user_data.get("description", "")
        char_desc = self.char_data.get("description", "")
        return [
            {
                "role": "user",
                "content": f"I will be roleplaying as {self.user_name}: {user_desc}",
            },
            {
                "role": "assistant",
                "content": f"I will be roleplaying as {self.char_name}: {char_desc}",
            },
            {"role": "user", "content": "Let's begin the roleplay."},
        ]

    def _enforce_alternation(self, raw_messages, force_user_start=True, wrap_first_assistant=True):
        """
        Sanitizes and re-balances a message history list to strictly conform to
        alternating user/assistant roles. Automatically handles macro replacements,
        rogue system roles, missing filler messages, and wraps the oldest assistant message in narrative hooks.
        """
        if not raw_messages:
            return []

        user_str = self.user_name or ""
        char_str = self.char_name or ""

        sanitized = []
        for msg in raw_messages:
            role = msg.get("role", "user")
            content = msg.get("content", "") if msg.get("content") is not None else "..."

            # Perform macro substitution for {{user}} and {{char}} across history messages
            content = content.replace("{{user}}", user_str).replace("{{char}}", char_str)

            if role == "system":
                role = "user"
            sanitized.append({
                "role": role,
                "content": content
            })

        processed = []
        for msg in sanitized:
            if not processed:
                # Only prepend a user message if we are actively forcing a user-first sequence (e.g., during transmission)
                if force_user_start and msg["role"] != "user":
                    processed.append({"role": "user", "content": "..."})
                processed.append(msg)
            else:
                last_role = processed[-1]["role"]
                current_role = msg["role"]

                # Prevent adjacent role duplicates by injecting a dummy filler
                if last_role == current_role:
                    filler_role = "assistant" if last_role == "user" else "user"
                    processed.append({"role": filler_role, "content": "..."})
                processed.append(msg)

        # Locate and wrap the oldest assistant message in <narrative_hook> tags
        if wrap_first_assistant:
            for msg in processed:
                if msg["role"] == "assistant":
                    content = msg["content"]
                    if not (content.startswith("<narrative_hook>") and content.endswith("</narrative_hook>")):
                        msg["content"] = f"<narrative_hook>{content}</narrative_hook>"
                    break

        return processed

    def preload_chat_stream(self, history: list):
        """Precomputes context in llama-server using identical parameters to stream_chat."""
        import json, requests

        initial_messages = self._build_initial_messages()

        payload_history = list(history)
        if not payload_history and self.char_data:
            greeting = self.char_data.get("greeting", "").replace("{{user}}", self.user_name or "").replace("{{char}}", self.char_name or "")
            if greeting:
                payload_history.append({"role": "assistant", "content": greeting})

        raw_messages = initial_messages + payload_history
        # Force identical structure to stream_chat
        processed_payload = self._enforce_alternation(
            raw_messages,
            force_user_start=True,
            wrap_first_assistant=self.config.get("system_prompt") is not False,
        )

        total_chars = sum(len(m.get("content", "")) for m in processed_payload)
        estimated_tokens = max(1, total_chars // 4)

        yield f"data: {json.dumps({'progress': 10, 'tokens': estimated_tokens, 'done': False})}\n\n"

        # EXACT SAME payload structure as stream_chat to prevent KV cache invalidation
        payload = {
            "messages": processed_payload,
            "stream": True,
            "max_tokens": 1,
            "model": self.config.get("model_name", ""),
            "temperature": float(self.config.get("temperature", 0.7)),
            "top_p": float(self.config.get("top_p", 0.7)),
        }

        api_key = self.config.get("api_key", "")
        if not api_key:
            payload["top_k"] = int(self.config.get("top_k", 40))
            payload["min_p"] = float(self.config.get("min_p", 0.4))
            payload["repeat_penalty"] = float(self.config.get("repeat_penalty", 1.2))
            payload["presence_penalty"] = float(self.config.get("presence_penalty", 0.0))

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        url = f"{self.host.rstrip('/')}/v1/chat/completions"

        try:
            response = requests.post(url, json=payload, headers=headers, stream=True, timeout=None)
            response.raise_for_status()

            yield f"data: {json.dumps({'progress': 50, 'tokens': estimated_tokens, 'done': False})}\n\n"

            for line in response.iter_lines():
                pass

            yield f"data: {json.dumps({'progress': 100, 'tokens': estimated_tokens, 'done': True})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e), 'done': True})}\n\n"

    def stream_chat(self, user_message, history, max_tokens=None):
        # Define token approximation helper (4 chars ≈ 1 token)
        def estimate_tokens(msg_list):
            total_chars = 0
            for msg in msg_list:
                total_chars += len(msg.get("content", "")) + 60  # Include a safety overhead margin per message
            return total_chars // 4

        # Draft critical payloads first
        initial_messages = self._build_initial_messages()
        user_msg_dict = {"role": "user", "content": user_message if user_message else "..."}

        # Resolve context and output budgets safely
        max_context = int(self.config.get("context_window", 4096))
        max_predict = int(max_tokens) if max_tokens is not None else int(self.config.get("num_predict", 200))
        budget = max_context - max_predict - 150  # Keep 150 tokens as a safety margin buffer

        # Sanity check to avoid catastrophic infinite loops on tiny budgets
        if budget < 500:
            budget = 2000

        # Duplicate the history to prevent modifying the actual saved file structure
        pruned_history = list(history)

        # Slice the oldest messages until our total structure fits nicely inside our allocated budget
        while pruned_history and (estimate_tokens(initial_messages + [user_msg_dict] + pruned_history) > budget):
            pruned_history.pop(0)

        # Re-assemble the system-safe stack
        raw_messages = list(initial_messages)
        raw_messages.extend(pruned_history)

        # Handle consecutive AI triggers: if user_message is empty but we need to push a turn
        #if user_message:
        #    raw_messages.append(user_msg_dict)

        # Process the final outgoing array to enforce perfect alternation compatibility
        processed_payload = self._enforce_alternation(
            raw_messages,
            force_user_start=True,
            wrap_first_assistant=self.config.get("system_prompt") is not False,
        )

        print(processed_payload)

        payload = {
            "messages": processed_payload,
            "stream": True,
            "model": self.config.get("model_name", ""),
            "temperature": float(self.config.get("temperature", 0.7)),
            "top_p": float(self.config.get("top_p", 0.7)),
        }
        if max_predict > 0:
            payload["max_tokens"] = max_predict

        # Only send llama-specific params to llama-server (OpenAI-compatible
        # APIs reject unknown fields like top_k, min_p, repeat_penalty)
        api_key = self.config.get("api_key", "")
        if not api_key:
            payload["top_k"] = int(self.config.get("top_k", 40))
            payload["min_p"] = float(self.config.get("min_p", 0.4))
            payload["repeat_penalty"] = float(self.config.get("repeat_penalty", 1.2))
            payload["presence_penalty"] = float(self.config.get("presence_penalty", 0.0))

        url = f"{self.host.rstrip('/')}/v1/chat/completions"

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            # Crucial Fix: Setting timeout=None kills the timeout restriction completely
            response = requests.post(url, json=payload, headers=headers, stream=True, timeout=None)
            response.raise_for_status()
            think_filter = _ThinkTagFilter()

            # requests defaults to 512-byte chunks, which buffers short token
            # streams and makes the client appear not to stream at all.
            for line in response.iter_lines(chunk_size=1):
                if not line:
                    continue

                decoded_line = line.decode("utf-8").strip()
                if decoded_line.startswith("data: "):
                    data_str = decoded_line[6:]
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk_json = json.loads(data_str)
                        delta = chunk_json["choices"][0]["delta"]

                        # llama-server exposes model thoughts separately as
                        # reasoning_content. Only forward user-facing content.
                        # Some server modes leave <think> blocks inline, so
                        # filter those incrementally as well.
                        content_val = delta.get("content")
                        if isinstance(content_val, str):
                            visible = think_filter.push(content_val)
                            if visible:
                                yield visible
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue

            trailing = think_filter.finish()
            if trailing:
                yield trailing

        except Exception as e:
            yield f"\n[Backend link failure: {str(e)}]\n"

    def save_chat(self, name, history):
        save_data = {"char_name": self.char_name, "user_name": self.user_name, "history": history}
        with open(f"./saves/{name}.json", "w", encoding="utf-8") as f:
            json.dump(save_data, f, indent=4)
        return f"Protocol saved as {name}"

    def load_chat(self, name):
        data = self.load_json("saves", name)
        self.char_name, self.user_name = data["char_name"], data["user_name"]
        self.char_data = self.load_json("characters", self.char_name)
        self.user_data = self.load_json("users", self.user_name)

        # Balance internal duplicates but allow raw history to naturally begin with the assistant's greeting
        raw_history = data.get("history", [])
        return self._enforce_alternation(raw_history, force_user_start=False)
