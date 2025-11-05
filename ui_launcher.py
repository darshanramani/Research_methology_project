# ui_launcher.py — Upgraded with theme, colors, and project title
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
from collections import Counter
from pathlib import Path
import sys


# Make local packages importable (src/, tools/)
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT / "tools"))

from enhance import apply_gamma, apply_clahe
from run_eval_pipeline import detect_single
from ai_enhance import apply_ai_enhance

# ----------------- Theme Colors -----------------
BG_COLOR = "#a4caf0"         # soft white background
ACCENT = "#145DA0"           # deep blue
BUTTON_COLOR = "#2E8BC0"     # medium blue
TEXT_COLOR = "#0d1b2a"
FRAME_BG = "#e8b638"         # very light blue
FONT_MAIN = ("Segoe UI", 10)
FONT_BOLD = ("Segoe UI Semibold", 10)

import cv2

def open_camera_fast(pref_index=0):
    """Try multiple indices/backends and return an opened VideoCapture or None."""
    trials = [
        (pref_index, cv2.CAP_DSHOW),
        (pref_index, cv2.CAP_MSMF),
        (pref_index, cv2.CAP_ANY),
        (1, cv2.CAP_DSHOW),
        (1, cv2.CAP_MSMF),
        (1, cv2.CAP_ANY),
        (2, cv2.CAP_DSHOW),
        (2, cv2.CAP_MSMF),
    ]
    for idx, backend in trials:
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            # Optional: try common settings
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None

from PIL import Image, ImageTk

def _fit_on_canvas(canvas, bgr_img, key, photo_cache: dict):
    # Get canvas size
    cw = int(canvas.cget("width"))
    ch = int(canvas.cget("height"))
    ih, iw = bgr_img.shape[:2]
    scale = min(cw / iw, ch / ih)
    nw, nh = int(iw * scale), int(ih * scale)

    import cv2
    resized = cv2.resize(bgr_img, (nw, nh), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    photo = ImageTk.PhotoImage(Image.fromarray(rgb))
    photo_cache[key] = photo  # keep ref

    canvas.delete("all")
    # center the image
    canvas.create_image(cw//2, ch//2, image=photo, anchor="center")



class LowLightUI(tk.Tk):

    import cv2

    # def open_camera_fast(pref_index=0):
    #     """Try multiple device indices/backends and return an opened VideoCapture or None."""
    #     trials = [
    #         (pref_index, cv2.CAP_DSHOW),
    #         (pref_index, cv2.CAP_MSMF),
    #         (pref_index, cv2.CAP_ANY),
    #         (1, cv2.CAP_DSHOW),
    #         (1, cv2.CAP_MSMF),
    #         (1, cv2.CAP_ANY),
    #         (2, cv2.CAP_DSHOW),
    #         (2, cv2.CAP_MSMF),
    #     ]
    #     for idx, backend in trials:
    #         cap = cv2.VideoCapture(idx, backend)
    #         if cap.isOpened():
    #             # set sane defaults
    #             cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    #             cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    #             cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    #             # warm up a few frames
    #             ok, _ = cap.read()
    #             if ok:
    #                 return cap
    #         cap.release()
    #     return None


    def __init__(self):
        super().__init__()
        # Window styling
        self.title("Evaluating Object Detection Performance in Low-Light Conditions with AI-Based Image Enhancement")
        self.geometry("1200x780")
        self.configure(bg=BG_COLOR)
        self.minsize(1000, 700)

        self.image_path = None
        self.img_bgr = None
        self.photo_cache = {}
        self.out_images = {"Baseline": None, "Gamma": None, "CLAHE": None}
        self.out_counts = {"Baseline": Counter(), "Gamma": Counter(), "CLAHE": Counter()}

        # Load YOLO
        try:
            self.yolo = YOLO("yolo11n.pt")
        except Exception as e:
            messagebox.showerror("YOLO Load Error", str(e))
            raise

        self._build_ui()

    # ----------------- Build UI Layout -----------------
    def _build_ui(self):
        # Title Frame
        title_frame = tk.Frame(self, bg=ACCENT, pady=8)
        title_frame.pack(fill=tk.X)
        tk.Label(
            title_frame,
            text="Evaluating Object Detection Performance in Low-Light Conditions with AI-Based Image Enhancement",
            bg=ACCENT,
            fg="white",
            font=("Segoe UI Semibold", 13)
        ).pack()

        # Top Control Panel
        top = tk.Frame(self, bg=BG_COLOR, pady=10)
        top.pack(side=tk.TOP, fill=tk.X)
        style = ttk.Style()
        style.configure("Accent.TButton", font=FONT_BOLD, background=BUTTON_COLOR, foreground="red")
        style.map("Accent.TButton", background=[("active", "#1b4f72")])

        ttk.Button(top, text="📂 Open Image", style="Accent.TButton", command=self.pick_image).pack(side=tk.LEFT, padx=10)
        ttk.Button(top, text="📷 Capture from Camera", style="Accent.TButton", command=self.open_camera).pack(side=tk.LEFT, padx=10)

        ttk.Label(top, text="Confidence:", font=FONT_MAIN, background=BG_COLOR, foreground=TEXT_COLOR).pack(side=tk.LEFT, padx=(20, 5))
        self.conf_var = tk.StringVar(value="0.25")
        ttk.Entry(top, textvariable=self.conf_var, width=6).pack(side=tk.LEFT)
        ttk.Button(top, text="▶ Run Detection", style="Accent.TButton", command=self.run_pipeline).pack(side=tk.LEFT, padx=10)
        ttk.Button(top, text="💾 Save Outputs", style="Accent.TButton", command=self.save_outputs).pack(side=tk.LEFT, padx=10)
        ttk.Button(top, text="❌ Exit", style="Accent.TButton", command=self.destroy).pack(side=tk.RIGHT, padx=15)

        # Main Pane
        main = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)

        # Left: Input image (centered)
        left = ttk.Labelframe(main, text="Input Image", padding=10)
        left.configure(style="Custom.TLabelframe")

        input_frame = ttk.Frame(left)
        input_frame.pack(fill=tk.BOTH, expand=True)
        input_frame.grid_rowconfigure(0, weight=1)
        input_frame.grid_columnconfigure(0, weight=1)

        self.lbl_input = ttk.Label(input_frame, anchor="center")
        self.lbl_input.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        main.add(left, weight=1)

        # Right: Detection results in tabs (centered images)
        right = ttk.Labelframe(main, text="Detection Results", padding=10)
        self.tabs = ttk.Notebook(right)

        # Create three centered frames for each tab
        self.frm_base = ttk.Frame(self.tabs); self.tabs.add(self.frm_base, text="Baseline")
        self.frm_gamma = ttk.Frame(self.tabs); self.tabs.add(self.frm_gamma, text="Gamma")
        self.frm_clahe = ttk.Frame(self.tabs); self.tabs.add(self.frm_clahe, text="CLAHE")

        # AI Enhancement tab
        self.frm_ai = ttk.Frame(self.tabs); self.tabs.add(self.frm_ai, text="AI Enhancement")
        self.frm_ai.grid_rowconfigure(0, weight=1); self.frm_ai.grid_columnconfigure(0, weight=1)
        self.lbl_ai = ttk.Label(self.frm_ai, anchor="center")
        self.lbl_ai.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)


        for frame in [self.frm_base, self.frm_gamma, self.frm_clahe]:
            frame.grid_rowconfigure(0, weight=1)
            frame.grid_columnconfigure(0, weight=1)

        self.lbl_base = ttk.Label(self.frm_base, anchor="center")
        self.lbl_base.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

        self.lbl_gamma = ttk.Label(self.frm_gamma, anchor="center")
        self.lbl_gamma.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

        self.lbl_clahe = ttk.Label(self.frm_clahe, anchor="center")
        self.lbl_clahe.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

        self.tabs.pack(fill=tk.BOTH, expand=True)
        main.add(right, weight=2)


        # Bottom table
        bottom = ttk.Labelframe(self, text="Detection Counts Summary", padding=10)
        bottom.pack(side=tk.BOTTOM, fill=tk.BOTH, padx=12, pady=(0, 12))
        cols = ("variant", "class", "count")
        self.tree = ttk.Treeview(bottom, columns=cols, show="headings", height=8)
        for c, w in zip(cols, (140, 300, 120)):
            self.tree.heading(c, text=c.title())
            self.tree.column(c, width=w, stretch=True)
        self.tree.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

    # ----------------- Functional Buttons -----------------
    def pick_image(self):
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("All files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")]
        )
        if not path:
            return
        self.image_path = path
        self.img_bgr = cv2.imread(path)
        if self.img_bgr is None:
            messagebox.showerror("Error", "Could not read image file.")
            return
        self._show_image(self.lbl_input, self.img_bgr, key="input")

    def open_camera(self):
        if getattr(self, "_cam_running", False):
            return
        self._cam_running = True

        if hasattr(self, "_cap") and self._cap:
            try: self._cap.release()
            except: pass

        self._cap = open_camera_fast(pref_index=0)
        if self._cap is None:
            self._cam_running = False
            messagebox.showerror("Camera", "Couldn’t open camera.")
            return

        # Fixed-size preview window
        self.cam_win = tk.Toplevel(self)
        self.cam_win.title("Camera Preview")
        self.cam_win.resizable(False, False)   # <- stop auto-resizing
        self.cam_win.protocol("WM_DELETE_WINDOW", self.close_camera)

        # Fixed canvas (no geometry propagation)
        PRE_W, PRE_H = 640, 480
        self.cam_canvas = tk.Canvas(self.cam_win, width=PRE_W, height=PRE_H, bg="#111")
        self.cam_canvas.pack(padx=10, pady=10)

        btn_bar = ttk.Frame(self.cam_win); btn_bar.pack(pady=(0,10))
        ttk.Button(btn_bar, text="📸 Capture", command=self.capture_frame).pack(side=tk.LEFT, padx=8)
        ttk.Button(btn_bar, text="Close", command=self.close_camera).pack(side=tk.LEFT, padx=8)

        self._last_cam_frame = None
        self._update_camera_preview()



    def _update_camera_preview(self):
        if not getattr(self, "_cam_running", False) or self._cap is None:
            return
        ok, frame = self._cap.read()
        if not ok or frame is None:
            ok, frame = self._cap.read()
        if ok and frame is not None:
            self._last_cam_frame = frame
            _fit_on_canvas(self.cam_canvas, frame, key="cam_preview", photo_cache=self.photo_cache)
        else:
            self.close_camera()
            messagebox.showwarning("Camera", "Camera feed unavailable.")
            return
        self.cam_win.after(30, self._update_camera_preview)




    def capture_frame(self):
        """Use the last preview frame as the app's input image."""
        if getattr(self, "_last_cam_frame", None) is None:
            return
        # Set as current input and show on main input panel
        self.img_bgr = self._last_cam_frame.copy()
        self.image_path = None  # no file path (captured)
        self._show_image(self.lbl_input, self.img_bgr, key="input")
        # close camera window
        self.close_camera()

    def close_camera(self):
        """Stop camera preview and destroy the window."""
        if hasattr(self, "_cap") and self._cap:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cam_running = False
        if hasattr(self, "cam_win") and self.cam_win.winfo_exists():
            try:
                self.cam_win.destroy()
            except Exception:
                pass


    def run_pipeline(self):
        if self.img_bgr is None:
            messagebox.showinfo("Info", "Please open an image first.")
            return
        try:
            conf = float(self.conf_var.get())
        except:
            conf = 0.25

        # Baseline
        base_annot, base_counts = detect_single(self.yolo, self.img_bgr, imgsz=640, conf=conf, device="cpu")
        self._show_image(self.lbl_base, base_annot, key="baseline")
        self.out_images["Baseline"] = base_annot
        self.out_counts["Baseline"] = base_counts

        # Gamma
        g = apply_gamma(self.img_bgr, gamma=1.6)
        g_annot, g_counts = detect_single(self.yolo, g, imgsz=640, conf=conf, device="cpu")
        self._show_image(self.lbl_gamma, g_annot, key="gamma")
        self.out_images["Gamma"] = g_annot
        self.out_counts["Gamma"] = g_counts

        # CLAHE
        c = apply_clahe(self.img_bgr, clip_limit=2.0, tile_grid_size=(8, 8))
        c_annot, c_counts = detect_single(self.yolo, c, imgsz=640, conf=conf, device="cpu")
        self._show_image(self.lbl_clahe, c_annot, key="clahe")
        self.out_images["CLAHE"] = c_annot
        self.out_counts["CLAHE"] = c_counts

        # AI enhancement (currently placeholder)
        ai = apply_ai_enhance(self.img_bgr)
        ai_annot, ai_counts = detect_single(self.yolo, ai, imgsz=640, conf=conf, device="cpu")
        self._show_image(self.lbl_ai, ai_annot, key="ai")
        self.out_images["AI_Enhance"] = ai_annot
        self.out_counts["AI_Enhance"] = ai_counts


        self._fill_table(self.out_counts)

    def save_outputs(self):
        from csv import writer
        if self.out_images["Baseline"] is None:
            messagebox.showinfo("Info", "Run detection first.")
            return
        outdir = filedialog.askdirectory(title="Select output folder")
        if not outdir:
            return

        name = "image" if not self.image_path else Path(self.image_path).stem
        cv2.imwrite(str(Path(outdir) / f"{name}_baseline.jpg"), self.out_images["Baseline"])
        cv2.imwrite(str(Path(outdir) / f"{name}_gamma.jpg"), self.out_images["Gamma"])
        cv2.imwrite(str(Path(outdir) / f"{name}_clahe.jpg"), self.out_images["CLAHE"])

        csv_path = Path(outdir) / f"{name}_counts.csv"
        rows = []
        for variant, counter in self.out_counts.items():
            total = sum(counter.values())
            if total == 0:
                rows.append([variant, "(no detections)", 0])
            else:
                rows.append([variant, "<TOTAL>", total])
                for cls, cnt in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
                    rows.append([variant, cls, cnt])
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = writer(f)
            w.writerow(["variant", "class", "count"])
            w.writerows(rows)
        messagebox.showinfo("Saved", f"Outputs saved to:\n{outdir}")

    # ----------------- Helpers -----------------
    def _fill_table(self, variant_counts):
        self.tree.delete(*self.tree.get_children())
        for variant in ["Baseline", "Gamma", "CLAHE"]:
            counter = variant_counts.get(variant, Counter())
            total = sum(counter.values())
            if total == 0:
                self.tree.insert("", tk.END, values=(variant, "(no detections)", 0))
            else:
                self.tree.insert("", tk.END, values=(variant, "<TOTAL>", total))
                for cls, cnt in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
                    self.tree.insert("", tk.END, values=(variant, cls, cnt))

    def _show_image(self, label_widget, bgr_img, key="img"):

        import cv2
        from PIL import Image, ImageTk

        # if the widget hasn't been laid out yet, wait a tick and retry
        w = label_widget.winfo_width()
        h = label_widget.winfo_height()
        if w <= 2 or h <= 2:
            self.after(50, lambda: self._show_image(label_widget, bgr_img, key))
            return

        ih, iw = bgr_img.shape[:2]
        scale = min(w / max(1, iw), h / max(1, ih))
        new_w, new_h = max(1, int(iw * scale)), max(1, int(ih * scale))
        resized = cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        label_widget.configure(image=photo, anchor="center")
        self.photo_cache[key] = photo  # keep ref


if __name__ == "__main__":
    LowLightUI().mainloop()
