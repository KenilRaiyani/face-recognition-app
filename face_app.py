import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import json
import os
import threading
import time
from PIL import Image, ImageTk
import pickle



FACES_DB   = "faces_db.pkl"   # stores {label_id: name}
MODEL_FILE = "face_model.yml" # trained LBPH model

def load_db():
    if os.path.exists(FACES_DB):
        with open(FACES_DB, "rb") as f:
            return pickle.load(f)
    return {}          # {id: name}

def save_db(db):
    with open(FACES_DB, "wb") as f:
        pickle.dump(db, f)


class FaceRecogApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition System")
        self.root.geometry("1000x700")
        self.root.configure(bg="#A05959")
        self.root.resizable(True, True)

        # State
        self.cap            = None
        self.running        = False
        self.label_db       = load_db()          # {id: name}
        self.recognizer     = cv2.face.LBPHFaceRecognizer_create()
        self.detector       = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.model_loaded   = False
        self.capturing_new  = False   # capture mode for new face
        self.new_face_name  = ""
        self.new_face_imgs  = []
        self.capture_count  = 0
        self.CAPTURE_TARGET = 40      # frames to capture per new person

        if os.path.exists(MODEL_FILE) and self.label_db:
            try:
                self.recognizer.read(MODEL_FILE)
                self.model_loaded = True
            except Exception:
                pass

        self._build_ui()


    def _build_ui(self):
        # ── Header ──
        hdr = tk.Frame(self.root, bg="#0d0d1a", pady=12)
        hdr.pack(fill="x")

        tk.Label(
            hdr, text="◈  FACE·ID", font=("Courier New", 22, "bold"),
            fg="#00ffe0", bg="#0d0d1a"
        ).pack(side="left", padx=24)

        self.status_var = tk.StringVar(value="● IDLE")
        tk.Label(
            hdr, textvariable=self.status_var,
            font=("Courier New", 11), fg="#555577", bg="#0d0d1a"
        ).pack(side="right", padx=24)

        # ── Main canvas ──
        body = tk.Frame(self.root, bg="#0d0d1a")
        body.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        # Camera feed
        cam_frame = tk.Frame(body, bg="#111127", bd=2, relief="flat",
                             highlightbackground="#00ffe0", highlightthickness=1)
        cam_frame.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Label(cam_frame, bg="#111127", text="Camera feed will appear here",
                               fg="#333355", font=("Courier New", 13))
        self.canvas.pack(fill="both", expand=True, padx=2, pady=2)

        # Right panel
        panel = tk.Frame(body, bg="#0d0d1a", width=240)
        panel.pack(side="right", fill="y", padx=(14, 0))
        panel.pack_propagate(False)

        # Name tag display
        self.name_var = tk.StringVar(value="—")
        tk.Label(panel, text="DETECTED", font=("Courier New", 9),
                 fg="#444466", bg="#0d0d1a").pack(pady=(0, 2))
        self.name_label = tk.Label(
            panel, textvariable=self.name_var,
            font=("Courier New", 26, "bold"), fg="#00ffe0", bg="#0d0d1a",
            wraplength=200, justify="center"
        )
        self.name_label.pack(pady=(0, 18))

        # Confidence bar
        tk.Label(panel, text="CONFIDENCE", font=("Courier New", 9),
                 fg="#444466", bg="#0d0d1a").pack()
        self.conf_var = tk.DoubleVar(value=0)
        self.conf_bar = ttk.Progressbar(panel, variable=self.conf_var,
                                        maximum=100, length=200, mode="determinate")
        self.conf_bar.pack(pady=(4, 20))

        # Known faces list
        tk.Label(panel, text="KNOWN FACES", font=("Courier New", 9),
                 fg="#444466", bg="#0d0d1a").pack()
        self.faces_listbox = tk.Listbox(
            panel, bg="#111127", fg="#00ffe0", font=("Courier New", 10),
            selectbackground="#00554d", bd=0, highlightthickness=1,
            highlightbackground="#222244", height=8
        )
        self.faces_listbox.pack(fill="x", pady=(4, 14))
        self._refresh_list()

        # Capture progress (hidden until needed)
        self.progress_frame = tk.Frame(panel, bg="#0d0d1a")
        tk.Label(self.progress_frame, text="CAPTURING NEW FACE",
                 font=("Courier New", 8), fg="#ffaa00", bg="#0d0d1a").pack()
        self.cap_progress_var = tk.DoubleVar(value=0)
        self.cap_bar = ttk.Progressbar(self.progress_frame,
                                       variable=self.cap_progress_var,
                                       maximum=self.CAPTURE_TARGET, length=200)
        self.cap_bar.pack()
        self.cap_label_var = tk.StringVar(value="")
        tk.Label(self.progress_frame, textvariable=self.cap_label_var,
                 font=("Courier New", 9), fg="#ffaa00", bg="#0d0d1a").pack()

        # Buttons
        btn_cfg = dict(font=("Courier New", 11, "bold"), bd=0,
                       cursor="hand2", pady=8, padx=12)

        self.start_btn = tk.Button(
            panel, text="▶  START", bg="#00ffe0", fg="#0d0d1a",
            command=self.start_camera, activebackground="#00ccb8",
            activeforeground="#0d0d1a", **btn_cfg
        )
        self.start_btn.pack(fill="x", pady=(0, 6))

        self.stop_btn = tk.Button(
            panel, text="■  STOP", bg="#1a1a33", fg="#00ffe0",
            command=self.stop_camera, state="disabled",
            activebackground="#2a2a44", activeforeground="#00ffe0", **btn_cfg
        )
        self.stop_btn.pack(fill="x", pady=(0, 6))

        self.add_btn = tk.Button(
            panel, text="＋  ADD NEW FACE", bg="#1a1a33", fg="#ffaa00",
            command=self.add_new_face, activebackground="#2a2a44",
            activeforeground="#ffaa00", **btn_cfg
        )
        self.add_btn.pack(fill="x", pady=(0, 6))

        self.del_btn = tk.Button(
            panel, text="✕  REMOVE SELECTED", bg="#1a1a33", fg="#ff4466",
            command=self.remove_face, activebackground="#2a2a44",
            activeforeground="#ff4466", **btn_cfg
        )
        self.del_btn.pack(fill="x")

        # Style progress bars
        style = ttk.Style()
        style.theme_use("default")
        style.configure("Horizontal.TProgressbar",
                        troughcolor="#111127", background="#00ffe0",
                        thickness=8)

    def _refresh_list(self):
        self.faces_listbox.delete(0, "end")
        for lid, name in self.label_db.items():
            self.faces_listbox.insert("end", f"  {name}")

    # ── Camera control ───────────────────────────

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open camera.\nCheck that no other app is using it.")
            return
        self.running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_var.set("● LIVE")
        threading.Thread(target=self._video_loop, daemon=True).start()

    def stop_camera(self):
        self.running = False
        self.capturing_new = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_var.set("● IDLE")
        self.canvas.config(image="", text="Camera feed will appear here")
        self.name_var.set("—")
        self.conf_var.set(0)
        self.progress_frame.pack_forget()

    # ── Video loop (background thread) ───────────

    def _video_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.03)
                continue

            frame = cv2.flip(frame, 1)
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.detector.detectMultiScale(gray, 1.3, 5, minSize=(80, 80))

            # detectMultiScale returns empty tuple () when no face found,
            # or a numpy array — len() works safely on both
            face_count = len(faces)

            for (x, y, w, h) in (faces if face_count > 0 else []):
                face_roi = gray[y:y+h, x:x+w]
                if self.capturing_new:
                    self._collect_face(face_roi, frame, x, y, w, h)
                else:
                    self._identify_face(face_roi, frame, x, y, w, h)

            if face_count == 0 and not self.capturing_new:
                self.root.after(0, lambda: self.name_var.set("—"))
                self.root.after(0, lambda: self.conf_var.set(0))

            # Convert to Tkinter image
            try:
                rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img   = Image.fromarray(rgb)
                img.thumbnail((720, 500))
                imgtk = ImageTk.PhotoImage(image=img)
                self.root.after(0, self._update_canvas, imgtk)
            except Exception:
                pass

            time.sleep(0.03)

    def _update_canvas(self, imgtk):
        self.canvas.config(image=imgtk, text="")
        self.canvas.image = imgtk   # keep reference

    # ── Face identification ───────────────────────

    def _identify_face(self, face_roi, frame, x, y, w, h):
        if not self.model_loaded or not self.label_db:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 224), 2)
            cv2.putText(frame, "No faces trained yet", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 224), 1)
            self.root.after(0, lambda: self.name_var.set("Unknown"))
            return

        face_resized = cv2.resize(face_roi, (100, 100))
        try:
            label_id, confidence = self.recognizer.predict(face_resized)
        except Exception:
            return

        # LBPH: lower confidence = better match; threshold ~80
        THRESHOLD = 85
        if confidence < THRESHOLD and label_id in self.label_db:
            name = self.label_db[label_id]
            pct  = max(0, 100 - confidence)   # invert for progress bar
            color = (0, 255, 224)
            text  = f"{name}  ({int(pct)}%)"
        else:
            name  = "Unknown"
            pct   = 0
            color = (80, 80, 255)
            text  = "Unknown"

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.rectangle(frame, (x, y-30), (x+w, y), color, -1)
        cv2.putText(frame, text, (x+4, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (13, 13, 26), 2)

        _name = name
        _pct  = pct
        self.root.after(0, lambda: self.name_var.set(_name))
        self.root.after(0, lambda: self.conf_var.set(_pct))

        # Prompt to add unknown face
        if name == "Unknown":
            self.root.after(0, self._prompt_unknown)

    # ── Capture new face ─────────────────────────

    def _collect_face(self, face_roi, frame, x, y, w, h):
        face_resized = cv2.resize(face_roi, (100, 100))
        self.new_face_imgs.append(face_resized)
        self.capture_count += 1

        pct = int((self.capture_count / self.CAPTURE_TARGET) * 100)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 170, 0), 2)
        cv2.rectangle(frame, (x, y-30), (x+w, y), (255, 170, 0), -1)
        cv2.putText(frame, f"Capturing {self.capture_count}/{self.CAPTURE_TARGET}",
                    (x+4, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (13, 13, 26), 2)

        _cnt = self.capture_count
        _tgt = self.CAPTURE_TARGET
        self.root.after(0, lambda: self.cap_progress_var.set(_cnt))
        self.root.after(0, lambda: self.cap_label_var.set(f"{_cnt} / {_tgt} frames"))

        if self.capture_count >= self.CAPTURE_TARGET:
            self.capturing_new = False
            self.root.after(0, self._finish_capture)

    def _finish_capture(self):
        self.progress_frame.pack_forget()
        self.status_var.set("● LIVE")
        if not self.new_face_imgs:
            messagebox.showwarning("Capture failed", "No face frames captured. Try again.")
            return

        # Assign next available label id
        new_id = max(self.label_db.keys(), default=-1) + 1
        self.label_db[new_id] = self.new_face_name
        save_db(self.label_db)

        # Re-train with ALL existing data
        self._retrain(new_id, self.new_face_imgs)
        self._refresh_list()
        self.name_var.set(self.new_face_name)
        messagebox.showinfo("Done!", f"✓  '{self.new_face_name}' has been saved and trained.")

    def _retrain(self, new_id, new_imgs):
        """Add new person's images and retrain model."""
        labels, faces_data = [], []

        # Load existing model data if available
        if os.path.exists("raw_faces.pkl"):
            with open("raw_faces.pkl", "rb") as f:
                labels, faces_data = pickle.load(f)

        for img in new_imgs:
            faces_data.append(img)
            labels.append(new_id)

        with open("raw_faces.pkl", "wb") as f:
            pickle.dump((labels, faces_data), f)

        self.recognizer.train(faces_data, np.array(labels))
        self.recognizer.save(MODEL_FILE)
        self.model_loaded = True

    # ── UI Actions ───────────────────────────────

    _unknown_prompted = False   # debounce flag

    def _prompt_unknown(self):
        if self._unknown_prompted or self.capturing_new:
            return
        self._unknown_prompted = True
        answer = messagebox.askyesno(
            "Unknown face",
            "An unrecognised face was detected.\nWould you like to add this person?"
        )
        self._unknown_prompted = False
        if answer:
            self.add_new_face()

    def add_new_face(self):
        if not self.running:
            messagebox.showinfo("Info", "Please start the camera first.")
            return
        if self.capturing_new:
            return
        name = simpledialog.askstring(
            "Add new face",
            "Enter the person's name:",
            parent=self.root
        )
        if not name or not name.strip():
            return
        self.new_face_name  = name.strip().title()
        self.new_face_imgs  = []
        self.capture_count  = 0
        self.capturing_new  = True
        self.cap_progress_var.set(0)
        self.cap_label_var.set(f"0 / {self.CAPTURE_TARGET} frames")
        self.progress_frame.pack(fill="x", pady=(0, 10))
        self.status_var.set(f"● CAPTURING  {self.new_face_name}")

    def remove_face(self):
        sel = self.faces_listbox.curselection()
        if not sel:
            messagebox.showinfo("Info", "Select a face from the list first.")
            return
        idx   = sel[0]
        keys  = list(self.label_db.keys())
        lid   = keys[idx]
        name  = self.label_db[lid]
        if not messagebox.askyesno("Remove", f"Remove '{name}' from the database?"):
            return
        del self.label_db[lid]
        save_db(self.label_db)

        # Retrain without this person
        if os.path.exists("raw_faces.pkl"):
            with open("raw_faces.pkl", "rb") as f:
                labels, faces_data = pickle.load(f)
            filtered = [(l, f) for l, f in zip(labels, faces_data) if l != lid]
            if filtered:
                labels2, faces2 = zip(*filtered)
                with open("raw_faces.pkl", "wb") as f:
                    pickle.dump((list(labels2), list(faces2)), f)
                self.recognizer.train(list(faces2), np.array(list(labels2)))
                self.recognizer.save(MODEL_FILE)
            else:
                for fn in ("raw_faces.pkl", MODEL_FILE):
                    if os.path.exists(fn):
                        os.remove(fn)
                self.model_loaded = False

        self._refresh_list()
        messagebox.showinfo("Removed", f"'{name}' has been removed.")

    def on_close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app  = FaceRecogApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()