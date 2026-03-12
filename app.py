"""
app.py  —  Watermark Remover Pro  v3.0
══════════════════════════════════════════════════════════════════════════════
Features:
  • Multiple selections  (draw as many boxes as you need)
  • Brush tool           (paint freehand over the watermark)
  • Undo / Redo          (Ctrl+Z / Ctrl+Y, or buttons)
  • Clear all            (start over)
  • Remove all selections in one pass
  • Before / After comparison window
  • Save result as PNG/JPEG

RUN:      python app.py
INSTALL:  pip install opencv-python numpy Pillow
REQUIRES: inpaint.py in the same folder
"""

import os, sys, threading, copy
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inpaint import BackgroundPrefiller, InpaintingEngine, PostProcessor, SpeckCleaner


# ══════════════════════════════════════════════════════════════════════════════
#  DESIGN TOKENS
# ══════════════════════════════════════════════════════════════════════════════
DARK    = "#0D0F18"
PANEL   = "#131520"
CARD    = "#1A1D2E"
BORDER  = "#252840"
ACCENT  = "#5B8BF5"
PURPLE  = "#8B5CF6"
TEAL    = "#14B8A6"
GREEN   = "#22C55E"
AMBER   = "#F59E0B"
RED     = "#EF4444"
TEXT    = "#F0F2FF"
TEXTM   = "#9BA3C0"
TEXTD   = "#555A7A"
CANVBG  = "#0A0C14"
FUI     = "Segoe UI"
FMONO   = "Consolas"

# Selection colours per index (cycles)
SEL_COLORS = ["#5B8BF5","#22C55E","#F59E0B","#EF4444","#8B5CF6",
               "#14B8A6","#F97316","#EC4899"]


# ══════════════════════════════════════════════════════════════════════════════
#  REMOVAL ENGINE
# ══════════════════════════════════════════════════════════════════════════════
class Engine:
    """
    Removes ALL marked regions (boxes + brush strokes) in one combined pass.
    Accepts a binary mask (uint8, 255=remove) from any source.
    """
    def __init__(self):
        self.pre  = BackgroundPrefiller(
            above_weight=0.55, side_weight=0.45,
            above_min_gap=10,  above_max_gap=220,
            side_offset=8,     side_sample_w=180)
        self.inp  = InpaintingEngine(radius_large=40, radius_small=22)
        self.post = PostProcessor(
            alpha_ramp_px=7.0, alpha_sigma=2.5,
            denoise_h=3, denoise_patch=7, denoise_search=15, denoise_pad=35)
        self.cln  = SpeckCleaner(heal_radius=20, dilation_px=8)

    def run(self, img: np.ndarray, mask: np.ndarray, prog=None):
        """
        img  : BGR uint8 ndarray
        mask : uint8 ndarray same HxW, 255=remove 0=keep
        prog : callable(pct:int, msg:str) | None
        """
        def P(p, m):
            if prog: prog(p, m)

        P(5,  "Pre-filling background colours …")
        seeded = self.pre.prefill(img, mask)

        P(22, "Inpainting pass 1 — Telea …")
        t1 = cv2.inpaint(seeded, mask, 40, cv2.INPAINT_TELEA)

        P(40, "Inpainting pass 2 — Navier-Stokes …")
        t2 = cv2.inpaint(seeded, mask, 40, cv2.INPAINT_NS)

        P(56, "Inpainting pass 3 — multi-scale …")
        h, w = img.shape[:2]
        s2   = cv2.resize(seeded,(w//2,h//2))
        m2   = cv2.resize(mask,  (w//2,h//2),interpolation=cv2.INTER_NEAREST)
        _, m2= cv2.threshold(m2,127,255,cv2.THRESH_BINARY)
        t3   = cv2.resize(cv2.inpaint(s2,m2,28,cv2.INPAINT_TELEA),
                          (w,h), interpolation=cv2.INTER_LANCZOS4)

        P(68, "Selecting best fill per pixel …")
        blur = cv2.GaussianBlur(seeded,(31,31),0).astype(np.float32)
        e0   = np.abs(t1.astype(np.float32)-blur).mean(axis=2)
        e1   = np.abs(t2.astype(np.float32)-blur).mean(axis=2)
        e2   = np.abs(t3.astype(np.float32)-blur).mean(axis=2)
        best = np.argmin(np.stack([e0,e1,e2],axis=2),axis=2)
        inp  = np.where(np.stack([best==0]*3,axis=2),t1.astype(np.float32),
               np.where(np.stack([best==1]*3,axis=2),t2.astype(np.float32),
                        t3.astype(np.float32))).clip(0,255).astype(np.uint8)

        P(78, "Colour-matching to background …")
        inp = self._colour_match(inp, img, mask)

        P(87, "Soft-alpha compositing …")
        res = self.post.composite(img, inp, mask)

        P(94, "Final cleanup …")
        res = self.cln.clean(res, mask)

        P(100, "Done!")
        return res

    def _colour_match(self, filled, orig, mask):
        h, w   = filled.shape[:2]
        ys, xs = np.where(mask > 0)
        if len(ys) == 0: return filled
        pad    = 30
        y1b,y2b= max(0,int(ys.min())-pad), min(h,int(ys.max())+pad)
        x1b,x2b= max(0,int(xs.min())-pad), min(w,int(xs.max())+pad)
        rz     = np.zeros((h,w),dtype=np.uint8)
        rz[y1b:y2b,x1b:x2b]=255; rz[mask>0]=0
        rp = orig[rz>0].astype(np.float32)
        if len(rp) < 20: return filled
        rm,rs = rp.mean(axis=0), rp.std(axis=0)+1e-6
        fp    = filled[mask>0].astype(np.float32)
        fm,fs = fp.mean(axis=0), fp.std(axis=0)+1e-6
        cor   = filled.copy().astype(np.float32)
        for c in range(3):
            cor[:,:,c][mask>0] = (cor[:,:,c][mask>0]-fm[c])/fs[c]*rs[c]+rm[c]
        out   = filled.astype(np.float32).copy()
        out[mask>0] = 0.65*cor[mask>0]+0.35*filled.astype(np.float32)[mask>0]
        return out.clip(0,255).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════════
#  FLAT BUTTON
# ══════════════════════════════════════════════════════════════════════════════
class FlatBtn(tk.Frame):
    def __init__(self, parent, text, cmd, bg=ACCENT, fg=TEXT,
                 fsize=10, fbold=True, pady=10, width=None, **kw):
        super().__init__(parent, bg=bg, cursor="hand2", **kw)
        self._bg=bg; self._cmd=cmd; self._on=True
        sty=(FUI,fsize,"bold") if fbold else (FUI,fsize)
        kw2 = dict(font=sty, bg=bg, fg=fg, pady=pady, padx=16, cursor="hand2")
        if width: kw2["width"]=width
        self._lbl=tk.Label(self, text=text, **kw2)
        self._lbl.pack(fill=tk.X)
        for w in (self,self._lbl):
            w.bind("<Button-1>",lambda e:self._click())
            w.bind("<Enter>",   lambda e:self._glow(True))
            w.bind("<Leave>",   lambda e:self._glow(False))

    def _click(self):
        if self._on: self._cmd()

    def _glow(self, on):
        try:
            r,g,b=int(self._bg[1:3],16),int(self._bg[3:5],16),int(self._bg[5:7],16)
            if on: r=min(255,r+28);g=min(255,g+28);b=min(255,b+28)
            c=f"#{r:02x}{g:02x}{b:02x}"
        except: c=self._bg
        self.config(bg=c); self._lbl.config(bg=c)

    def enable(self, yes=True):
        self._on=yes
        bg=self._bg if yes else "#22253A"
        fg=TEXT if yes else TEXTD
        self.config(bg=bg); self._lbl.config(bg=bg,fg=fg)
        self.config(cursor="hand2" if yes else "arrow")
        self._lbl.config(cursor="hand2" if yes else "arrow")

    def set_text(self, t):
        self._lbl.config(text=t)


# ══════════════════════════════════════════════════════════════════════════════
#  PROGRESS RING
# ══════════════════════════════════════════════════════════════════════════════
class ProgressRing(tk.Canvas):
    def __init__(self, parent, size=60, **kw):
        super().__init__(parent,width=size,height=size,
                         bg=PANEL,highlightthickness=0,**kw)
        self._sz=size; self._p=0; self._draw()

    def _draw(self):
        self.delete("all")
        m,s=7,self._sz
        self.create_arc(m,m,s-m,s-m,start=0,extent=359.9,
                        style=tk.ARC,outline=BORDER,width=5)
        if self._p>0:
            self.create_arc(m,m,s-m,s-m,start=90,
                            extent=-(self._p/100*359.9),
                            style=tk.ARC,outline=ACCENT,width=5)
        self.create_text(s//2,s//2,text=f"{self._p}%",
                         font=(FUI,9,"bold"),fill=TEXT)

    def set(self, p):
        self._p=max(0,min(100,int(p))); self._draw()


# ══════════════════════════════════════════════════════════════════════════════
#  TOOL RADIO BUTTON
# ══════════════════════════════════════════════════════════════════════════════
class ToolBtn(tk.Frame):
    """Toggleable tool selector button."""
    def __init__(self, parent, text, tip, cmd, **kw):
        super().__init__(parent, bg=CARD, cursor="hand2",
                         relief=tk.FLAT, bd=0, **kw)
        self._cmd=cmd; self._active=False
        self._lbl=tk.Label(self,text=text,font=(FUI,10),
                           bg=CARD,fg=TEXTM,pady=8,padx=12,cursor="hand2")
        self._lbl.pack()
        self._tip=tk.Label(self,text=tip,font=(FUI,7),
                           bg=CARD,fg=TEXTD,pady=0,padx=4)
        self._tip.pack()
        for w in (self,self._lbl,self._tip):
            w.bind("<Button-1>",lambda e:self._click())
            w.bind("<Enter>",   lambda e:self._hover(True))
            w.bind("<Leave>",   lambda e:self._hover(False))

    def _click(self): self._cmd()

    def _hover(self, on):
        if self._active: return
        c=HOVER if on else CARD
        self.config(bg=c); self._lbl.config(bg=c); self._tip.config(bg=c)

    def activate(self):
        self._active=True
        self.config(bg="#1E2A4A")
        self._lbl.config(bg="#1E2A4A",fg=ACCENT)
        self._tip.config(bg="#1E2A4A",fg=TEXTM)
        self.config(relief=tk.FLAT,
                    highlightthickness=2,highlightbackground=ACCENT)

    def deactivate(self):
        self._active=False
        self.config(bg=CARD,highlightthickness=0)
        self._lbl.config(bg=CARD,fg=TEXTM)
        self._tip.config(bg=CARD,fg=TEXTD)

    HOVER = "#1A1D2E"


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════
class App(tk.Tk):

    TOOL_BOX    = "box"
    TOOL_BRUSH  = "brush"
    TOOL_ERASE  = "erase"

    def __init__(self):
        super().__init__()
        self.title("Watermark Remover Pro")
        self.configure(bg=DARK)
        self.minsize(1100,700)
        self._center(1360,860)

        # ── image state ───────────────────────────────────────────────
        self.orig_img   = None          # original BGR ndarray
        self.result_img = None          # result BGR ndarray
        self.img_path   = None

        # ── display state ─────────────────────────────────────────────
        self.disp_scale = 1.0
        self.disp_ox    = 0
        self.disp_oy    = 0
        self._tkimg     = None

        # ── selection state ───────────────────────────────────────────
        # selections: list of dicts  {type:'box'|'brush', data:...}
        #   box  → data=(x1,y1,x2,y2)
        #   brush→ data=np.ndarray mask (uint8, image coords)
        self.selections  = []           # committed selections
        self.undo_stack  = []           # for undo  (list of snapshots)
        self.redo_stack  = []           # for redo

        # ── tool state ────────────────────────────────────────────────
        self.active_tool = self.TOOL_BOX
        self.brush_size  = 20           # radius in image pixels
        self.drag_start  = None         # for box tool
        self.brush_mask  = None         # accumulating brush stroke (image mask)
        self.last_brush_pt = None       # for continuous line between points

        # ── processing ────────────────────────────────────────────────
        self.is_busy     = False
        self.show_result = False
        self.engine      = Engine()

        self.sv_status   = tk.StringVar(value="Open an image to begin")
        self.sv_coords   = tk.StringVar(value="")

        self._build_ui()

        # keyboard shortcuts
        self.bind("<Control-z>", lambda e: self.cmd_undo())
        self.bind("<Control-y>", lambda e: self.cmd_redo())
        self.bind("<Control-Z>", lambda e: self.cmd_undo())
        self.bind("<Control-Y>", lambda e: self.cmd_redo())
        self.bind("<Configure>", self._on_resize)

    # ──────────────────────────────────────────────────────────────────
    def _center(self, w, h):
        self.update_idletasks()
        sw,sh=self.winfo_screenwidth(),self.winfo_screenheight()
        self.geometry(f"{min(w,sw)}x{min(h,sh)}+{(sw-w)//2}+{(sh-h)//2}")

    # ══════════════════════════════════════════════════════════════════
    #  BUILD UI
    # ══════════════════════════════════════════════════════════════════
    def _build_ui(self):
        # top bar
        top=tk.Frame(self,bg=PANEL,height=56); top.pack(fill=tk.X)
        top.pack_propagate(False)
        tk.Frame(self,bg=BORDER,height=1).pack(fill=tk.X)
        tk.Label(top,text="✦",font=(FUI,18),bg=PANEL,fg=ACCENT
                 ).pack(side=tk.LEFT,padx=(20,4),pady=10)
        tk.Label(top,text="Watermark Remover Pro",
                 font=(FUI,15,"bold"),bg=PANEL,fg=TEXT
                 ).pack(side=tk.LEFT,pady=10)
        tk.Label(top,text="   multi-select  ·  brush tool  ·  undo/redo  ·  perfect background match",
                 font=(FUI,10),bg=PANEL,fg=TEXTD).pack(side=tk.LEFT)

        # keyboard shortcut hints in top-right
        tk.Label(top,text="Ctrl+Z  Undo    Ctrl+Y  Redo",
                 font=(FMONO,8),bg=PANEL,fg=TEXTD
                 ).pack(side=tk.RIGHT,padx=20)

        # body
        body=tk.Frame(self,bg=DARK); body.pack(fill=tk.BOTH,expand=True)
        self._build_sidebar(body)
        tk.Frame(body,bg=BORDER,width=1).pack(side=tk.LEFT,fill=tk.Y)
        self._build_canvas_area(body)

        # status bar
        tk.Frame(self,bg=BORDER,height=1).pack(fill=tk.X)
        sbar=tk.Frame(self,bg=PANEL,height=30); sbar.pack(fill=tk.X)
        sbar.pack_propagate(False)
        tk.Label(sbar,textvariable=self.sv_status,font=(FUI,9),
                 bg=PANEL,fg=TEXTD,anchor=tk.W).pack(side=tk.LEFT,padx=14,pady=5)
        tk.Label(sbar,textvariable=self.sv_coords,font=(FMONO,9),
                 bg=PANEL,fg=TEXTD,anchor=tk.E).pack(side=tk.RIGHT,padx=14,pady=5)

    # ──────────────────────────────────────────────────────────────────
    def _build_sidebar(self, parent):
        sb=tk.Frame(parent,bg=PANEL,width=256)
        sb.pack(side=tk.LEFT,fill=tk.Y); sb.pack_propagate(False)

        def sec(num,title,col=ACCENT):
            row=tk.Frame(sb,bg=PANEL); row.pack(fill=tk.X,padx=18,pady=(18,5))
            tk.Label(row,text=f" {num} ",font=(FUI,8,"bold"),
                     bg=col,fg="white").pack(side=tk.LEFT)
            tk.Label(row,text=f"  {title}",font=(FUI,10,"bold"),
                     bg=PANEL,fg=TEXT).pack(side=tk.LEFT)

        def div():
            tk.Frame(sb,bg=BORDER,height=1).pack(fill=tk.X,padx=18,pady=6)

        def note(t):
            tk.Label(sb,text=t,font=(FUI,8),bg=PANEL,fg=TEXTD,
                     justify=tk.LEFT,anchor=tk.W,wraplength=210
                     ).pack(anchor=tk.W,padx=22,pady=(0,2))

        # ── 1. Open ───────────────────────────────────────────────────
        sec("1","Open Image")
        self.btn_open=FlatBtn(sb,"📂  Open Image",self.cmd_open,bg=ACCENT)
        self.btn_open.pack(fill=tk.X,padx=18,pady=2)
        self.lbl_file=tk.Label(sb,text="No image loaded",font=(FMONO,8),
                                bg=PANEL,fg=TEXTD,wraplength=210,anchor=tk.W)
        self.lbl_file.pack(anchor=tk.W,padx=22,pady=(2,0))
        div()

        # ── 2. Tools ──────────────────────────────────────────────────
        sec("2","Selection Tools",PURPLE)

        tools_row=tk.Frame(sb,bg=PANEL)
        tools_row.pack(fill=tk.X,padx=18,pady=(0,6))

        self.tool_btns = {}
        tools=[
            (self.TOOL_BOX,   "⬜",  "Box"),
            (self.TOOL_BRUSH, "🖌",   "Brush"),
            (self.TOOL_ERASE, "⬛",  "Erase"),
        ]
        for tool_id, icon, label in tools:
            tb=ToolBtn(tools_row, f"{icon}\n{label}", "",
                       lambda t=tool_id: self._set_tool(t))
            tb.pack(side=tk.LEFT,padx=3)
            self.tool_btns[tool_id]=tb

        # Brush size slider (shown only for brush/erase)
        self.brush_row=tk.Frame(sb,bg=PANEL)
        self.brush_row.pack(fill=tk.X,padx=18,pady=(0,4))
        tk.Label(self.brush_row,text="Brush size:",font=(FUI,8),
                 bg=PANEL,fg=TEXTM).pack(side=tk.LEFT)
        self.brush_var=tk.IntVar(value=20)
        self.brush_slider=tk.Scale(
            self.brush_row, variable=self.brush_var,
            from_=3, to=80, orient=tk.HORIZONTAL,
            bg=PANEL, fg=TEXT, troughcolor=BORDER,
            highlightthickness=0, bd=0, length=130,
            command=lambda v: setattr(self,'brush_size',int(v)))
        self.brush_slider.pack(side=tk.LEFT,padx=6)

        div()

        # ── 3. Selections list + undo/redo ────────────────────────────
        sec("3","Selections",TEAL)

        # Count badge
        badge_row=tk.Frame(sb,bg=PANEL); badge_row.pack(fill=tk.X,padx=18,pady=(0,4))
        self.lbl_count=tk.Label(badge_row,text="0 selections",
                                 font=(FMONO,9),bg=PANEL,fg=TEXTD)
        self.lbl_count.pack(side=tk.LEFT)

        # Undo/Redo row
        ur_row=tk.Frame(sb,bg=PANEL); ur_row.pack(fill=tk.X,padx=18,pady=2)
        self.btn_undo=FlatBtn(ur_row,"↩ Undo",self.cmd_undo,
                               bg=CARD,fg=TEXTM,fsize=9,fbold=False,pady=7,width=8)
        self.btn_undo.pack(side=tk.LEFT,padx=(0,4))
        self.btn_redo=FlatBtn(ur_row,"↪ Redo",self.cmd_redo,
                               bg=CARD,fg=TEXTM,fsize=9,fbold=False,pady=7,width=8)
        self.btn_redo.pack(side=tk.LEFT)
        self.btn_undo.enable(False)
        self.btn_redo.enable(False)

        self.btn_clearall=FlatBtn(sb,"✕  Clear All Selections",self.cmd_clear_all,
                                   bg=CARD,fg=RED,fsize=9,fbold=False,pady=7)
        self.btn_clearall.pack(fill=tk.X,padx=18,pady=2)
        div()

        # ── 4. Remove ─────────────────────────────────────────────────
        sec("4","Remove Watermark",PURPLE)
        self.btn_remove=FlatBtn(sb,"✦  Remove Watermark",self.cmd_remove,
                                 bg=PURPLE,fsize=11,pady=13)
        self.btn_remove.pack(fill=tk.X,padx=18,pady=2)
        self.btn_remove.enable(False)

        prow=tk.Frame(sb,bg=PANEL); prow.pack(fill=tk.X,padx=18,pady=(8,0))
        self.ring=ProgressRing(prow,size=56); self.ring.pack(side=tk.LEFT,pady=4)
        pi=tk.Frame(prow,bg=PANEL); pi.pack(side=tk.LEFT,padx=10)
        self.lbl_pct=tk.Label(pi,text="",font=(FUI,11,"bold"),bg=PANEL,fg=TEXT)
        self.lbl_pct.pack(anchor=tk.W)
        self.lbl_msg=tk.Label(pi,text="",font=(FUI,8),bg=PANEL,fg=TEXTD,
                               wraplength=140,justify=tk.LEFT)
        self.lbl_msg.pack(anchor=tk.W)
        div()

        # ── 5. Save ───────────────────────────────────────────────────
        sec("5","Save & Compare",GREEN)
        self.btn_save=FlatBtn(sb,"💾  Save Result",self.cmd_save,bg=GREEN)
        self.btn_save.pack(fill=tk.X,padx=18,pady=2)
        self.btn_save.enable(False)
        self.btn_cmp=FlatBtn(sb,"⟺  Before / After",self.cmd_compare,
                              bg=CARD,fg=TEXTM,fsize=9,fbold=False,pady=7)
        self.btn_cmp.pack(fill=tk.X,padx=18,pady=2)
        self.btn_cmp.enable(False)

        # tips
        div()
        tip=tk.Frame(sb,bg=CARD); tip.pack(fill=tk.X,padx=18,pady=(0,16))
        tk.Label(tip,text="  Shortcuts",font=(FUI,9,"bold"),
                 bg=CARD,fg=ACCENT).pack(anchor=tk.W,pady=(8,4),padx=8)
        for k,v in [("Ctrl+Z","Undo"),("Ctrl+Y","Redo"),
                    ("[ / ]","Brush size"),("B","Brush tool"),
                    ("R","Box (Rect) tool"),("E","Erase tool")]:
            row=tk.Frame(tip,bg=CARD); row.pack(fill=tk.X,padx=8,pady=1)
            tk.Label(row,text=k,font=(FMONO,8),bg=CARD,fg=ACCENT,
                     width=8,anchor=tk.W).pack(side=tk.LEFT)
            tk.Label(row,text=v,font=(FUI,8),bg=CARD,fg=TEXTD).pack(side=tk.LEFT)
        tk.Frame(tip,bg=CARD,height=6).pack()

        # activate default tool
        self._set_tool(self.TOOL_BOX)

    # ──────────────────────────────────────────────────────────────────
    def _build_canvas_area(self, parent):
        frame=tk.Frame(parent,bg=CANVBG); frame.pack(fill=tk.BOTH,expand=True)
        self.canvas=tk.Canvas(frame,bg=CANVBG,highlightthickness=0,
                              cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH,expand=True)
        self._ph1=self.canvas.create_text(500,320,
            text="📂  Open an image to begin",
            font=(FUI,18),fill=TEXTD,anchor=tk.CENTER)
        self._ph2=self.canvas.create_text(500,362,
            text="Supports  JPG  PNG  BMP  TIFF  WEBP",
            font=(FUI,11),fill=TEXTD,anchor=tk.CENTER)
        self.canvas.bind("<ButtonPress-1>",   self._on_mouse_down)
        self.canvas.bind("<B1-Motion>",        self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>",  self._on_mouse_up)
        self.canvas.bind("<Motion>",           self._on_mouse_move)
        # keyboard tool shortcuts
        self.bind("b", lambda e: self._set_tool(self.TOOL_BRUSH))
        self.bind("B", lambda e: self._set_tool(self.TOOL_BRUSH))
        self.bind("r", lambda e: self._set_tool(self.TOOL_BOX))
        self.bind("R", lambda e: self._set_tool(self.TOOL_BOX))
        self.bind("e", lambda e: self._set_tool(self.TOOL_ERASE))
        self.bind("E", lambda e: self._set_tool(self.TOOL_ERASE))
        self.bind("[", lambda e: self._change_brush(-3))
        self.bind("]", lambda e: self._change_brush(+3))

    # ══════════════════════════════════════════════════════════════════
    #  DISPLAY
    # ══════════════════════════════════════════════════════════════════
    def _display(self, bgr, redraw_selections=True):
        self.canvas.update_idletasks()
        cw=self.canvas.winfo_width() or 900
        ch=self.canvas.winfo_height() or 600
        ih,iw=bgr.shape[:2]
        sc=min(cw/iw,ch/ih,1.0)
        nw,nh=max(1,int(iw*sc)),max(1,int(ih*sc))
        self.disp_scale=sc; self.disp_ox=(cw-nw)//2; self.disp_oy=(ch-nh)//2

        # Compose image with translucent mask overlay
        vis=bgr.copy()
        combined=self._combined_mask()
        if combined is not None and np.any(combined>0):
            overlay=vis.copy()
            overlay[combined>0]=[0,120,255]        # BGR teal-blue
            vis=cv2.addWeighted(vis,0.65,overlay,0.35,0)

        rgb=cv2.cvtColor(vis,cv2.COLOR_BGR2RGB)
        pil=Image.fromarray(rgb).resize((nw,nh),Image.LANCZOS)
        self._tkimg=ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.create_image(self.disp_ox,self.disp_oy,
                                  anchor=tk.NW,image=self._tkimg)
        if redraw_selections:
            self._draw_all_selections()

    def _i2c(self,ix,iy):
        return ix*self.disp_scale+self.disp_ox, iy*self.disp_scale+self.disp_oy

    def _c2i(self,cx,cy):
        return (cx-self.disp_ox)/self.disp_scale, (cy-self.disp_oy)/self.disp_scale

    # ══════════════════════════════════════════════════════════════════
    #  MASK HELPERS
    # ══════════════════════════════════════════════════════════════════
    def _new_mask(self):
        """Blank mask in image coordinates."""
        if self.orig_img is None: return None
        h,w=self.orig_img.shape[:2]
        return np.zeros((h,w),dtype=np.uint8)

    def _combined_mask(self):
        """Merge all committed selections into one binary mask."""
        if not self.orig_img is None and self.selections:
            h,w=self.orig_img.shape[:2]
            out=np.zeros((h,w),dtype=np.uint8)
            for sel in self.selections:
                if sel['type']=='box':
                    x1,y1,x2,y2=sel['data']
                    out[y1:y2,x1:x2]=255
                else:
                    out=cv2.bitwise_or(out,sel['data'])
            return out
        return None

    def _push_undo(self):
        self.undo_stack.append(copy.deepcopy(self.selections))
        self.redo_stack.clear()
        self._update_undo_btns()

    def _update_undo_btns(self):
        self.btn_undo.enable(len(self.undo_stack)>0)
        self.btn_redo.enable(len(self.redo_stack)>0)

    # ══════════════════════════════════════════════════════════════════
    #  TOOL MANAGEMENT
    # ══════════════════════════════════════════════════════════════════
    def _set_tool(self, tool_id):
        self.active_tool=tool_id
        for tid,tb in self.tool_btns.items():
            if tid==tool_id: tb.activate()
            else: tb.deactivate()
        # cursor (canvas may not exist yet during initial sidebar build)
        cursors={self.TOOL_BOX:"crosshair",
                 self.TOOL_BRUSH:"circle",
                 self.TOOL_ERASE:"circle"}
        if hasattr(self, "canvas"):
            self.canvas.config(cursor=cursors.get(tool_id,"crosshair"))
        self.sv_status.set({
            self.TOOL_BOX:   "Box tool — click & drag to draw a selection rectangle",
            self.TOOL_BRUSH: "Brush tool — click & drag to paint over the watermark",
            self.TOOL_ERASE: "Erase tool — click & drag to erase parts of the mask",
        }.get(tool_id,""))

    def _change_brush(self, delta):
        new=max(2,min(100,self.brush_size+delta))
        self.brush_size=new
        self.brush_var.set(new)

    # ══════════════════════════════════════════════════════════════════
    #  MOUSE EVENTS
    # ══════════════════════════════════════════════════════════════════
    def _on_mouse_down(self, event):
        if self.orig_img is None or self.is_busy: return

        if self.active_tool==self.TOOL_BOX:
            self.drag_start=(event.x,event.y)
            self.canvas.delete("dragrect")

        elif self.active_tool in (self.TOOL_BRUSH,self.TOOL_ERASE):
            self._push_undo()
            self.brush_mask=self._new_mask()
            self.last_brush_pt=self._c2i(event.x,event.y)
            self._apply_brush(event.x,event.y)

    def _on_mouse_drag(self, event):
        if self.orig_img is None or self.is_busy: return

        if self.active_tool==self.TOOL_BOX and self.drag_start:
            self._draw_drag_rect(self.drag_start,(event.x,event.y))

        elif self.active_tool in (self.TOOL_BRUSH,self.TOOL_ERASE):
            if self.brush_mask is not None:
                # draw a line of circles from last point to current
                if self.last_brush_pt:
                    ix0,iy0=self.last_brush_pt
                    ix1,iy1=self._c2i(event.x,event.y)
                    steps=max(1,int(((ix1-ix0)**2+(iy1-iy0)**2)**0.5/2))
                    for i in range(steps+1):
                        t=i/steps
                        mx=int(ix0+t*(ix1-ix0)); my=int(iy0+t*(iy1-iy0))
                        cv2.circle(self.brush_mask,(mx,my),
                                   self.brush_size,255,-1)
                self.last_brush_pt=self._c2i(event.x,event.y)
                self._apply_brush(event.x,event.y)
                self._refresh_display()

    def _on_mouse_up(self, event):
        if self.orig_img is None or self.is_busy: return

        if self.active_tool==self.TOOL_BOX and self.drag_start:
            self.canvas.delete("dragrect")
            ix0,iy0=self._c2i(*self.drag_start)
            ix1,iy1=self._c2i(event.x,event.y)
            x1,x2=int(min(ix0,ix1)),int(max(ix0,ix1))
            y1,y2=int(min(iy0,iy1)),int(max(iy0,iy1))
            h,w=self.orig_img.shape[:2]
            x1=max(0,x1);y1=max(0,y1);x2=min(w,x2);y2=min(h,y2)
            if (x2-x1)>=5 and (y2-y1)>=5:
                self._push_undo()
                self.selections.append({'type':'box','data':(x1,y1,x2,y2)})
                self._update_sel_ui()
                self._refresh_display()
            self.drag_start=None

        elif self.active_tool in (self.TOOL_BRUSH,self.TOOL_ERASE):
            if self.brush_mask is not None and np.any(self.brush_mask>0):
                if self.active_tool==self.TOOL_BRUSH:
                    self.selections.append({'type':'brush','data':self.brush_mask.copy()})
                else:
                    # ERASE: subtract this mask from all existing brush selections
                    erase=self.brush_mask.copy()
                    new_sels=[]
                    for sel in self.selections:
                        if sel['type']=='brush':
                            m=cv2.bitwise_and(sel['data'],cv2.bitwise_not(erase))
                            if np.any(m>0):
                                new_sels.append({'type':'brush','data':m})
                        elif sel['type']=='box':
                            # convert box to mask, erase, keep residual
                            bm=self._new_mask()
                            x1,y1,x2,y2=sel['data']
                            bm[y1:y2,x1:x2]=255
                            m=cv2.bitwise_and(bm,cv2.bitwise_not(erase))
                            if np.any(m>0):
                                new_sels.append({'type':'brush','data':m})
                    self.selections=new_sels
                self.brush_mask=None
                self.last_brush_pt=None
                self._update_sel_ui()
                self._refresh_display()

    def _apply_brush(self, cx, cy):
        """Draw one brush circle on self.brush_mask at canvas coords cx,cy."""
        ix,iy=self._c2i(cx,cy)
        cv2.circle(self.brush_mask,(int(ix),int(iy)),self.brush_size,255,-1)

    def _on_mouse_move(self, event):
        if self.orig_img is None: return
        ix,iy=self._c2i(event.x,event.y)
        h,w=self.orig_img.shape[:2]
        if 0<=ix<w and 0<=iy<h:
            self.sv_coords.set(f"x={int(ix)}  y={int(iy)}")
        else:
            self.sv_coords.set("")
        # draw brush cursor preview
        if self.active_tool in (self.TOOL_BRUSH,self.TOOL_ERASE):
            self.canvas.delete("brushcursor")
            r=max(1,int(self.brush_size*self.disp_scale))
            col=ACCENT if self.active_tool==self.TOOL_BRUSH else RED
            self.canvas.create_oval(
                event.x-r,event.y-r,event.x+r,event.y+r,
                outline=col,width=2,dash=(4,3),tags="brushcursor")

    # ══════════════════════════════════════════════════════════════════
    #  CANVAS DRAW HELPERS
    # ══════════════════════════════════════════════════════════════════
    def _draw_drag_rect(self, start, end):
        self.canvas.delete("dragrect")
        x0,y0=start; x1,y1=end
        # glow
        self.canvas.create_rectangle(x0-2,y0-2,x1+2,y1+2,
                                      outline="#1E3A7A",width=4,tags="dragrect")
        self.canvas.create_rectangle(x0,y0,x1,y1,
                                      outline=ACCENT,width=2,dash=(8,4),tags="dragrect")
        # handles
        for hx,hy in [(x0,y0),(x1,y0),(x0,y1),(x1,y1)]:
            self.canvas.create_rectangle(hx-4,hy-4,hx+4,hy+4,
                                          fill=ACCENT,outline="",tags="dragrect")
        # size
        ix0,iy0=self._c2i(x0,y0); ix1,iy1=self._c2i(x1,y1)
        bw,bh=abs(int(ix1-ix0)),abs(int(iy1-iy0))
        mx=(x0+x1)//2
        ly=min(y0,y1)-20 if min(y0,y1)>30 else max(y0,y1)+8
        self.canvas.create_text(mx+1,ly+1,text=f"{bw}×{bh}px",
                                 font=(FMONO,9),fill="#000",tags="dragrect")
        self.canvas.create_text(mx,ly,text=f"{bw}×{bh}px",
                                 font=(FMONO,9),fill=ACCENT,tags="dragrect")

    def _draw_all_selections(self):
        """Draw outlines for all committed box selections."""
        self.canvas.delete("seloverlay")
        for i,sel in enumerate(self.selections):
            col=SEL_COLORS[i % len(SEL_COLORS)]
            if sel['type']=='box':
                x1,y1,x2,y2=sel['data']
                cx1,cy1=self._i2c(x1,y1); cx2,cy2=self._i2c(x2,y2)
                self.canvas.create_rectangle(
                    cx1-1,cy1-1,cx2+1,cy2+1,
                    outline=col,width=2,dash=(6,3),tags="seloverlay")
                # number badge
                self.canvas.create_rectangle(
                    cx1,cy1,cx1+22,cy1+18,
                    fill=col,outline="",tags="seloverlay")
                self.canvas.create_text(
                    cx1+11,cy1+9,text=str(i+1),
                    font=(FUI,8,"bold"),fill="white",tags="seloverlay")

    def _refresh_display(self):
        img=self.result_img if self.show_result else self.orig_img
        if img is not None:
            self._display(img)

    # ══════════════════════════════════════════════════════════════════
    #  SELECTION UI UPDATE
    # ══════════════════════════════════════════════════════════════════
    def _update_sel_ui(self):
        n=len(self.selections)
        self.lbl_count.config(
            text=f"{n} selection{'s' if n!=1 else ''}",
            fg=ACCENT if n>0 else TEXTD)
        has_sel=n>0
        self.btn_remove.enable(has_sel)
        self.sv_status.set(
            f"{n} selection{'s' if n!=1 else ''} — click ✦ Remove Watermark"
            if has_sel else "No selections — draw boxes or use the brush tool")

    # ══════════════════════════════════════════════════════════════════
    #  COMMANDS
    # ══════════════════════════════════════════════════════════════════
    def cmd_open(self):
        path=filedialog.askopenfilename(
            title="Open Image",
            filetypes=[("Images","*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp"),
                       ("All files","*.*")])
        if not path: return
        img=cv2.imread(path)
        if img is None:
            messagebox.showerror("Error",f"Cannot open:\n{path}"); return
        self.orig_img=img; self.result_img=None; self.img_path=path
        self.selections=[]; self.undo_stack=[]; self.redo_stack=[]
        self.show_result=False
        self._display(img)
        self.ring.set(0); self.lbl_pct.config(text=""); self.lbl_msg.config(text="")
        self.btn_remove.enable(False); self.btn_save.enable(False)
        self.btn_cmp.enable(False); self._update_undo_btns()
        h,w=img.shape[:2]
        self.lbl_file.config(text=f"{os.path.basename(path)}\n{w}×{h} px")
        self._update_sel_ui()
        self.sv_status.set(
            f"Opened {os.path.basename(path)} ({w}×{h}) — draw boxes or use brush to mark watermark")

    def cmd_undo(self):
        if not self.undo_stack: return
        self.redo_stack.append(copy.deepcopy(self.selections))
        self.selections=self.undo_stack.pop()
        self._update_undo_btns(); self._update_sel_ui(); self._refresh_display()

    def cmd_redo(self):
        if not self.redo_stack: return
        self.undo_stack.append(copy.deepcopy(self.selections))
        self.selections=self.redo_stack.pop()
        self._update_undo_btns(); self._update_sel_ui(); self._refresh_display()

    def cmd_clear_all(self):
        if not self.selections: return
        self._push_undo()
        self.selections=[]
        self._update_sel_ui(); self._refresh_display()

    def cmd_save(self):
        if self.result_img is None:
            messagebox.showinfo("Nothing to save","Remove a watermark first."); return
        base=os.path.splitext(os.path.basename(self.img_path))[0]
        path=filedialog.asksaveasfilename(
            title="Save Result",defaultextension=".png",
            initialfile=f"{base}_clean.png",
            filetypes=[("PNG","*.png"),("JPEG","*.jpg"),("All","*.*")])
        if not path: return
        cv2.imwrite(path,self.result_img)
        self.sv_status.set(f"✓ Saved: {os.path.basename(path)}")
        messagebox.showinfo("Saved ✓",f"Clean image saved:\n{path}")

    # ── remove ────────────────────────────────────────────────────────
    def cmd_remove(self):
        if self.orig_img is None:
            messagebox.showinfo("No image","Open an image first."); return
        combined=self._combined_mask()
        if combined is None or not np.any(combined>0):
            messagebox.showinfo("No selection","Mark the watermark area first."); return
        if self.is_busy: return

        self.is_busy=True
        self.btn_remove.enable(False); self.btn_save.enable(False)
        self.btn_cmp.enable(False)
        self.ring.set(0); self.lbl_pct.config(text="0%",fg=TEXT)
        self.lbl_msg.config(text="Starting …",fg=TEXTD)
        self.sv_status.set("Processing …")
        threading.Thread(target=self._removal_worker,
                         args=(combined,), daemon=True).start()

    def _removal_worker(self, mask):
        try:
            def prog(p,m): self.after(0,self._on_prog,p,m)
            res=self.engine.run(self.orig_img.copy(),mask,prog=prog)
            self.after(0,self._on_done,res)
        except Exception as ex:
            self.after(0,self._on_err,str(ex))

    def _on_prog(self,p,m):
        self.ring.set(p); self.lbl_pct.config(text=f"{p}%")
        self.lbl_msg.config(text=m)
        self.sv_status.set(f"Processing  {p}%  —  {m}")

    def _on_done(self,res):
        self.result_img=res; self.is_busy=False; self.show_result=True
        self._display(res)
        self.ring.set(100); self.lbl_pct.config(text="100%",fg=GREEN)
        self.lbl_msg.config(text="✓ Done!",fg=GREEN)
        self.btn_save.enable(True); self.btn_cmp.enable(True)
        self.btn_remove.enable(True)
        self.sv_status.set("✓ Watermark removed — save your image or compare Before / After")

    def _on_err(self,err):
        self.is_busy=False; self.btn_remove.enable(True)
        self.lbl_msg.config(text="Error",fg=RED)
        messagebox.showerror("Error",f"Removal failed:\n{err}")

    # ── compare ───────────────────────────────────────────────────────
    def cmd_compare(self):
        if self.orig_img is None or self.result_img is None:
            messagebox.showinfo("Nothing to compare","Remove watermark first."); return
        ih,iw=self.orig_img.shape[:2]
        sep=6
        comp=np.full((ih,iw*2+sep,3),15,dtype=np.uint8)
        comp[:,:iw]=self.orig_img; comp[:,iw+sep:]=self.result_img
        comp[:,iw:iw+sep]=[40,40,40]
        # draw selection overlays on original side
        m=self._combined_mask()
        if m is not None and np.any(m>0):
            ov=comp[:,:iw].copy(); ov[m>0]=[0,120,255]
            comp[:,:iw]=cv2.addWeighted(comp[:,:iw],0.65,ov,0.35,0)

        lh=50; lbl=np.full((lh,iw*2+sep,3),18,dtype=np.uint8)
        f=cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(lbl,"BEFORE",(max(0,iw//2-55),34),f,1.0,(130,130,130),1,cv2.LINE_AA)
        cv2.putText(lbl,"AFTER", (iw+sep+max(0,iw//2-44),34),f,1.0,(46,204,113),1,cv2.LINE_AA)
        full=np.vstack([lbl,comp])

        win=tk.Toplevel(self); win.title("Before / After")
        win.configure(bg=DARK); win.geometry("1200x700")
        mw,mh=1160,640
        sc=min(mw/full.shape[1],mh/full.shape[0],1.0)
        nw,nh=int(full.shape[1]*sc),int(full.shape[0]*sc)
        rgb=cv2.cvtColor(full,cv2.COLOR_BGR2RGB)
        pil=Image.fromarray(rgb).resize((nw,nh),Image.LANCZOS)
        tki=ImageTk.PhotoImage(pil)
        cv=tk.Canvas(win,width=nw,height=nh,bg=DARK,highlightthickness=0)
        cv.pack(padx=20,pady=14)
        cv.create_image(0,0,anchor=tk.NW,image=tki)
        cv._img=tki
        tk.Label(win,text="Highlighted area = selections applied",
                 font=(FUI,9),bg=DARK,fg=TEXTD).pack()
        tk.Button(win,text="  Close  ",command=win.destroy,
                  font=(FUI,10),bg=CARD,fg=TEXT,relief=tk.FLAT,
                  padx=14,pady=7,cursor="hand2").pack(pady=10)

    # ── resize ────────────────────────────────────────────────────────
    def _on_resize(self, event):
        if self.orig_img is not None:
            self._refresh_display()


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
if __name__=="__main__":
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    App().mainloop()