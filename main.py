"""
Nova — a local AI desktop chat app powered by Ollama.

A clean, modern desktop chatbot UI built with CustomTkinter.
Talks to a local Ollama server, keeps multiple chat sessions on disk,
and streams responses token-by-token like a real chat app.

Run:
    pip install -r requirements.txt
    ollama serve                # if not already running
    python app.py
"""

import json
import os
import threading
import time
import uuid
from datetime import datetime

import customtkinter as ctk

try:
    import ollama
except ImportError:
    ollama = None

# ----------------------------------------------------------------------
# Design tokens — one place to tune the whole look
# ----------------------------------------------------------------------
# Light & airy, sharp/technical: cool off-white surfaces, ink-navy text,
# a precise indigo accent for actions, and a teal "signal" accent used
# the way a terminal uses status color — sparingly, for state.
COLOR = {
    "bg":            "#F6F7FA",   # app background, cool off-white
    "sidebar":       "#FFFFFF",   # sidebar surface
    "sidebar_hover": "#EEF1F6",   # hover / active row fill, input fill
    "surface":       "#FAFBFC",   # chat area background
    "bubble_user":   "#3654E0",   # precise indigo — the person
    "bubble_bot":    "#FFFFFF",   # assistant surface
    "accent":        "#3654E0",   # primary action color
    "accent_hover":  "#2C46C4",
    "signal":        "#0FB6A6",   # technical teal — status / assistant marker
    "signal_soft":   "#E4F7F4",   # tint for status pill background
    "text":          "#161A22",   # near-black ink
    "text_dim":      "#5B6270",
    "text_faint":    "#9AA1AF",
    "danger":        "#E23F5D",
    "border":        "#E2E6ED",
}

FONT_DISPLAY = ("Cascadia Mono", 17, "bold")
FONT_BODY    = ("Segoe UI", 13)
FONT_SMALL   = ("Segoe UI", 11)
FONT_MONO    = ("Cascadia Mono", 11)
FONT_MONO_SM = ("Cascadia Mono", 10)

DATA_DIR = os.path.join(os.path.expanduser("~"), ".nova_chat")
SESSIONS_FILE = os.path.join(DATA_DIR, "sessions.json")

ctk.set_appearance_mode("light")


# ----------------------------------------------------------------------
# Persistence
# ----------------------------------------------------------------------
def load_sessions():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(SESSIONS_FILE):
        return {}
    try:
        with open(SESSIONS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_sessions(sessions):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(SESSIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(sessions, f, indent=2, ensure_ascii=False)


# ----------------------------------------------------------------------
# A single chat bubble
# ----------------------------------------------------------------------
class Bubble(ctk.CTkFrame):
    def __init__(self, master, role, text, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        is_user = role == "user"

        # column that pushes the bubble left/right
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)
        self.grid_columnconfigure(2, weight=1)

        wrap = ctk.CTkFrame(self, fg_color="transparent")
        wrap.grid(row=0, column=1 if is_user else 0, sticky="e" if is_user else "w",
                  padx=(60, 12) if is_user else (12, 60), pady=6)

        # mono tag above the bubble — the technical touch, reads like a log line
        tag_text = "you" if is_user else "nova ·"
        tag = ctk.CTkLabel(wrap, text=tag_text, font=FONT_MONO_SM,
                            text_color=COLOR["text_faint"], anchor="e" if is_user else "w")
        tag.pack(side="top", anchor="e" if is_user else "w", padx=4)

        bubble = ctk.CTkFrame(
            wrap,
            fg_color=COLOR["bubble_user"] if is_user else COLOR["bubble_bot"],
            corner_radius=10,
            border_width=0 if is_user else 1,
            border_color=COLOR["border"] if not is_user else None,
        )
        bubble.pack(side="top", fill="x")

        # thin teal "signal" marker on assistant bubbles
        if not is_user:
            marker = ctk.CTkFrame(bubble, width=3, fg_color=COLOR["signal"], corner_radius=0)
            marker.grid(row=0, column=0, sticky="ns", padx=(0, 0), pady=0)

        label = ctk.CTkLabel(
            bubble,
            text=text,
            font=FONT_BODY,
            text_color="#FFFFFF" if is_user else COLOR["text"],
            justify="left",
            wraplength=460,
        )
        label.grid(row=0, column=1 if not is_user else 0, padx=14, pady=10, sticky="w")
        self.label = label
        self.bubble = bubble

    def set_text(self, text):
        self.label.configure(text=text)


# ----------------------------------------------------------------------
# Sidebar session row
# ----------------------------------------------------------------------
class SessionRow(ctk.CTkFrame):
    def __init__(self, master, title, active, on_click, on_delete, **kwargs):
        super().__init__(master, fg_color=COLOR["sidebar_hover"] if active else "transparent",
                          corner_radius=8, **kwargs)
        self.grid_columnconfigure(0, weight=1)

        label = ctk.CTkLabel(self, text=title, font=FONT_SMALL,
                              text_color=COLOR["text"] if active else COLOR["text_dim"],
                              anchor="w")
        label.grid(row=0, column=0, sticky="ew", padx=(10, 4), pady=8)

        close = ctk.CTkButton(self, text="×", width=22, height=22, fg_color="transparent",
                               hover_color=COLOR["danger"], text_color=COLOR["text_faint"],
                               font=("Segoe UI", 13), corner_radius=6, command=on_delete)
        close.grid(row=0, column=1, padx=(0, 6))

        for widget in (self, label):
            widget.bind("<Button-1>", lambda e: on_click())


# ----------------------------------------------------------------------
# Main application
# ----------------------------------------------------------------------
class NovaApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Nova")
        self.geometry("1080x720")
        self.minsize(820, 560)
        self.configure(fg_color=COLOR["bg"])

        self.sessions = load_sessions()
        self.active_id = None
        self.available_models = self._fetch_models()
        self.selected_model = ctk.StringVar(
            value=self.available_models[0] if self.available_models else "no model found"
        )
        self.streaming = False
        self._awaiting_first_token = False

        self._build_layout()
        self._ensure_session()
        self._refresh_session_list()
        self._render_messages()

    # -- Ollama -----------------------------------------------------
    def _fetch_models(self):
        if ollama is None:
            return []
        try:
            resp = ollama.list()
            models = resp.get("models", []) if isinstance(resp, dict) else resp.models
            names = []
            for m in models:
                name = m.get("name") if isinstance(m, dict) else getattr(m, "model", None)
                if name:
                    names.append(name)
            return names
        except Exception:
            return []

    # -- Layout -------------------------------------------------------
    def _build_layout(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ---------------- Sidebar ----------------
        sidebar = ctk.CTkFrame(self, fg_color=COLOR["sidebar"], corner_radius=0, width=240,
                                border_width=0)
        sidebar.grid(row=0, column=0, sticky="nsw")
        sidebar.grid_propagate(False)
        sidebar.grid_rowconfigure(2, weight=1)

        # hairline divider between sidebar and main column
        divider = ctk.CTkFrame(self, fg_color=COLOR["border"], width=1)
        divider.place(x=240, y=0, relheight=1)

        brand = ctk.CTkLabel(sidebar, text="nova_", font=FONT_DISPLAY,
                              text_color=COLOR["text"])
        brand.grid(row=0, column=0, sticky="w", padx=18, pady=(20, 4))

        subtitle = ctk.CTkLabel(sidebar, text="local · private · ollama",
                                 font=FONT_MONO_SM, text_color=COLOR["text_faint"])
        subtitle.grid(row=1, column=0, sticky="w", padx=18, pady=(0, 16))

        self.session_list = ctk.CTkScrollableFrame(sidebar, fg_color="transparent")
        self.session_list.grid(row=2, column=0, sticky="nsew", padx=10)
        self.session_list.grid_columnconfigure(0, weight=1)

        new_chat_btn = ctk.CTkButton(
            sidebar, text="+  New chat", font=FONT_BODY, fg_color=COLOR["accent"],
            hover_color=COLOR["accent_hover"], text_color="#FFFFFF",
            corner_radius=8, height=38, command=self._new_session,
        )
        new_chat_btn.grid(row=3, column=0, sticky="ew", padx=16, pady=(10, 16))

        # ---------------- Main column ----------------
        # Uses pack (not grid) so the input bar always reserves its space at
        # the bottom, even when the scrollable chat frame above it grows.
        main = ctk.CTkFrame(self, fg_color=COLOR["surface"], corner_radius=0)
        main.grid(row=0, column=1, sticky="nsew")
        self.grid_columnconfigure(1, weight=1)

        # header
        header = ctk.CTkFrame(main, fg_color="transparent", height=56)
        header.pack(side="top", fill="x", padx=20, pady=(16, 4))
        header.grid_columnconfigure(1, weight=1)

        status_wrap = ctk.CTkFrame(header, fg_color=COLOR["signal_soft"] if self.available_models
                                    else "#FBE9EC", corner_radius=20)
        status_wrap.grid(row=0, column=0, sticky="w")

        self.status_dot = ctk.CTkLabel(status_wrap, text="●", font=("Segoe UI", 9),
                                        text_color=COLOR["signal"] if self.available_models else COLOR["danger"])
        self.status_dot.grid(row=0, column=0, padx=(10, 4), pady=4)

        status_text = "connected" if self.available_models else "ollama offline"
        self.status_label = ctk.CTkLabel(status_wrap, text=status_text, font=FONT_MONO_SM,
                                          text_color=COLOR["text_dim"])
        self.status_label.grid(row=0, column=1, padx=(0, 12), pady=4)

        header.grid_columnconfigure(1, weight=1)

        model_menu = ctk.CTkOptionMenu(
            header, values=self.available_models or ["no models"],
            variable=self.selected_model, font=FONT_MONO,
            fg_color=COLOR["sidebar_hover"], button_color=COLOR["border"],
            button_hover_color=COLOR["accent"], dropdown_fg_color=COLOR["sidebar"],
            text_color=COLOR["text"], corner_radius=8, width=190,
        )
        model_menu.grid(row=0, column=2, sticky="e")

        # input row — packed BEFORE the chat frame so it always keeps its
        # spot at the bottom, regardless of how tall the chat frame grows.
        input_row = ctk.CTkFrame(main, fg_color="transparent")
        input_row.pack(side="bottom", fill="x", padx=20, pady=18)
        input_row.grid_columnconfigure(0, weight=1)

        self.entry = ctk.CTkTextbox(
            input_row, height=44, fg_color=COLOR["sidebar_hover"], corner_radius=10,
            border_width=1, border_color=COLOR["border"], font=FONT_BODY,
            text_color=COLOR["text"], wrap="word",
        )
        self.entry.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.entry.bind("<Return>", self._on_enter)
        self.entry.bind("<Shift-Return>", lambda e: None)

        self.send_btn = ctk.CTkButton(
            input_row, text="Send", width=84, height=44, corner_radius=10,
            fg_color=COLOR["accent"], hover_color=COLOR["accent_hover"],
            text_color="#FFFFFF", font=("Segoe UI Semibold", 13),
            command=self._send_message,
        )
        self.send_btn.grid(row=0, column=1)

        # scrollable chat area — packed last so it fills whatever space
        # remains above the input bar
        self.chat_frame = ctk.CTkScrollableFrame(main, fg_color="transparent")
        self.chat_frame.pack(side="top", fill="both", expand=True, padx=8, pady=4)
        self.chat_frame.grid_columnconfigure(0, weight=1)

    # -- Sessions -------------------------------------------------------
    def _ensure_session(self):
        if not self.sessions:
            self._new_session(silent=True)
        else:
            self.active_id = next(iter(self.sessions))

    def _new_session(self, silent=False):
        sid = str(uuid.uuid4())[:8]
        self.sessions[sid] = {
            "title": "New chat",
            "created": datetime.now().isoformat(timespec="seconds"),
            "messages": [],
        }
        self.active_id = sid
        save_sessions(self.sessions)
        if not silent:
            self._refresh_session_list()
            self._render_messages()

    def _switch_session(self, sid):
        self.active_id = sid
        self._refresh_session_list()
        self._render_messages()

    def _delete_session(self, sid):
        self.sessions.pop(sid, None)
        if not self.sessions:
            self._new_session(silent=True)
        elif self.active_id == sid:
            self.active_id = next(iter(self.sessions))
        save_sessions(self.sessions)
        self._refresh_session_list()
        self._render_messages()

    def _refresh_session_list(self):
        for w in self.session_list.winfo_children():
            w.destroy()
        # newest first
        ordered = sorted(self.sessions.items(), key=lambda kv: kv[1]["created"], reverse=True)
        for sid, data in ordered:
            row = SessionRow(
                self.session_list, data["title"], sid == self.active_id,
                on_click=lambda s=sid: self._switch_session(s),
                on_delete=lambda s=sid: self._delete_session(s),
            )
            row.grid(sticky="ew", pady=2)

    # -- Rendering --------------------------------------------------
    def _render_messages(self):
        for w in self.chat_frame.winfo_children():
            w.destroy()
        messages = self.sessions[self.active_id]["messages"]
        if not messages:
            empty = ctk.CTkLabel(
                self.chat_frame,
                text="// say something to start the conversation",
                font=FONT_MONO, text_color=COLOR["text_faint"],
            )
            empty.grid(row=0, column=0, pady=40)
            return
        for i, msg in enumerate(messages):
            b = Bubble(self.chat_frame, msg["role"], msg["content"])
            b.grid(row=i, column=0, sticky="ew")
        self.after(50, self._scroll_to_bottom)

    def _scroll_to_bottom(self):
        self.chat_frame._parent_canvas.yview_moveto(1.0)

    # -- Sending ------------------------------------------------------
    def _on_enter(self, event):
        self._send_message()
        return "break"

    def _send_message(self):
        if self.streaming:
            return
        text = self.entry.get("1.0", "end").strip()
        if not text:
            return
        self.entry.delete("1.0", "end")

        session = self.sessions[self.active_id]
        session["messages"].append({"role": "user", "content": text})
        if session["title"] == "New chat":
            session["title"] = text[:32] + ("…" if len(text) > 32 else "")
        save_sessions(self.sessions)
        self._refresh_session_list()
        self._render_messages()

        # placeholder assistant bubble that we stream text into
        placeholder = Bubble(self.chat_frame, "assistant", "▍")
        placeholder.grid(row=len(session["messages"]), column=0, sticky="ew")
        self.after(50, self._scroll_to_bottom)

        self.streaming = True
        self._awaiting_first_token = True
        self._animate_cursor(placeholder)
        self.send_btn.configure(state="disabled", text="…")
        threading.Thread(target=self._stream_reply, args=(session, placeholder), daemon=True).start()

    def _animate_cursor(self, placeholder):
        if not self._awaiting_first_token:
            return
        current = placeholder.label.cget("text")
        placeholder.set_text("▍" if current != "▍" else " ")
        self.after(450, self._animate_cursor, placeholder)

    def _stream_reply(self, session, placeholder):
        model = self.selected_model.get()
        if ollama is None or not self.available_models:
            self._finish_reply(session, placeholder, "Ollama isn't reachable. Run `ollama serve` and pick a model.")
            return
        try:
            full_text = ""
            stream = ollama.chat(
                model=model,
                messages=[{"role": m["role"], "content": m["content"]} for m in session["messages"]],
                stream=True,
            )
            for chunk in stream:
                piece = chunk.get("message", {}).get("content", "") if isinstance(chunk, dict) \
                    else chunk.message.content
                full_text += piece
                self._awaiting_first_token = False
                self.after(0, placeholder.set_text, full_text or "▍")
            self._finish_reply(session, placeholder, full_text or "(no response)")
        except Exception as e:
            self._finish_reply(session, placeholder, f"Something went wrong talking to Ollama: {e}")

    def _finish_reply(self, session, placeholder, final_text):
        self._awaiting_first_token = False
        session["messages"].append({"role": "assistant", "content": final_text})
        save_sessions(self.sessions)
        self.after(0, placeholder.set_text, final_text)
        self.after(0, self._on_stream_done)

    def _on_stream_done(self):
        self.streaming = False
        self.send_btn.configure(state="normal", text="Send")
        self._scroll_to_bottom()


if __name__ == "__main__":
    app = NovaApp()
    app.mainloop()