"""Reusable Modern UI Components for Clinical Research Workstation.

Built using CustomTkinter and Tkinter canvas rendering:
- Windows 11 7-step horizontal pipeline stepper
- Invariant verification chips
- Collapsible stage panels (12px rounded corners)
- Accessible Segmented Button (guaranteed high-contrast white text on selection)
- Unified Image Inspector Card (single preview, no duplicate captions)
- Dual-color probability bar
- Batch Results Table Dialog
- Hex / Raw Payload Inspector Dialog
"""

from __future__ import annotations

import io
import json
import tkinter as tk
from tkinter import ttk
import customtkinter as ctk
from PIL import Image, ImageTk

from theme_tokens import LIGHT_THEME, DARK_THEME, ThemeTokens


class AccessibleSegmentedButton(ctk.CTkSegmentedButton):
    """Segmented button that enforces pure white text on the selected button
    and dark text on unselected buttons, resolving the low-contrast defect.
    """

    def __init__(
        self,
        master,
        tokens: ThemeTokens,
        selected_text_color: str = "#FFFFFF",
        unselected_text_color: str | None = None,
        **kwargs,
    ):
        self.tokens = tokens
        self._sel_text_color = selected_text_color
        self._unsel_text_color = unselected_text_color or tokens.text_primary

        kwargs.setdefault("corner_radius", tokens.radius_control)
        kwargs.setdefault("selected_color", tokens.accent_primary)
        kwargs.setdefault("selected_hover_color", tokens.accent_primary_hover)
        kwargs.setdefault("unselected_color", tokens.bg_surface_subtle)
        kwargs.setdefault("unselected_hover_color", tokens.bg_hover)
        kwargs["text_color"] = self._unsel_text_color

        super().__init__(master, **kwargs)
        self._refresh_button_text_colors()

    def _refresh_button_text_colors(self):
        for val, btn in self._buttons_dict.items():
            if val == self._current_value:
                btn.configure(text_color=self._sel_text_color)
            else:
                btn.configure(text_color=self._unsel_text_color)

    def _select_button_by_value(self, value: str):
        super()._select_button_by_value(value)
        if value in self._buttons_dict:
            self._buttons_dict[value].configure(text_color=self._sel_text_color)

    def _unselect_button_by_value(self, value: str):
        super()._unselect_button_by_value(value)
        if value in self._buttons_dict:
            self._buttons_dict[value].configure(text_color=self._unsel_text_color)

    def set(self, value: str, *args, **kwargs):
        super().set(value, *args, **kwargs)
        self._refresh_button_text_colors()

    def configure(self, require_redraw=False, **kwargs):
        super().configure(require_redraw=require_redraw, **kwargs)
        if "values" in kwargs:
            self._refresh_button_text_colors()

    def update_theme(self, tokens: ThemeTokens):
        self.tokens = tokens
        self._unsel_text_color = tokens.text_primary
        self.configure(
            selected_color=tokens.accent_primary,
            selected_hover_color=tokens.accent_primary_hover,
            unselected_color=tokens.bg_surface_subtle,
            unselected_hover_color=tokens.bg_hover,
        )
        self._refresh_button_text_colors()


class PipelineStepper(ctk.CTkFrame):
    """Windows 11 modern circular stepper connected by horizontal lines."""

    def __init__(self, master, tokens: ThemeTokens, **kwargs):
        super().__init__(master, fg_color="transparent", height=54, **kwargs)
        self.tokens = tokens
        self.steps = [
            ("Image loaded", "loaded"),
            ("Security verification", "sec_gate"),
            ("DIP preprocessing", "dip_prep"),
            ("U-Net segmentation", "unet_seg"),
            ("Mask cleanup", "mask_gen"),
            ("ResNet50 inference", "inference"),
            ("Results complete", "complete"),
        ]
        self.step_states: dict[str, str] = {key: "Pending" for _, key in self.steps}

        self.canvas = tk.Canvas(self, height=52, bd=0, highlightthickness=0, bg=self.tokens.bg_surface)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda e: self.redraw())

    def update_theme(self, tokens: ThemeTokens):
        self.tokens = tokens
        self.canvas.config(bg=self.tokens.bg_surface)
        self.redraw()

    def set_step_state(self, step_key: str, state: str):
        if step_key in self.step_states:
            self.step_states[step_key] = state
            self.redraw()

    def reset_all(self):
        for k in self.step_states:
            self.step_states[k] = "Pending"
        self.redraw()

    def redraw(self):
        self.canvas.delete("all")
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w < 100:
            return

        n = len(self.steps)
        step_spacing = w / n
        cy = 18
        radius = 11

        # 1. Connecting horizontal lines
        for i in range(n - 1):
            x1 = (i + 0.5) * step_spacing + radius + 4
            x2 = (i + 1.5) * step_spacing - radius - 4
            next_state = self.step_states[self.steps[i + 1][1]]
            line_color = self.tokens.success if next_state == "Completed" else self.tokens.border
            self.canvas.create_line(x1, cy, x2, cy, fill=line_color, width=2)

        # 2. Step circles & labels
        for i, (title, key) in enumerate(self.steps):
            cx = (i + 0.5) * step_spacing
            state = self.step_states[key]

            if state == "Completed":
                circle_bg = self.tokens.success
                text_color = self.tokens.text_inverse
                symbol = "✓"
                lbl_color = self.tokens.text_primary
            elif state == "Running":
                circle_bg = self.tokens.accent_primary
                text_color = self.tokens.text_inverse
                symbol = "●"
                lbl_color = self.tokens.accent_primary
            elif state == "Rejected":
                circle_bg = self.tokens.danger
                text_color = self.tokens.text_inverse
                symbol = "✕"
                lbl_color = self.tokens.danger
            elif state == "Skipped":
                circle_bg = self.tokens.bg_hover
                text_color = self.tokens.text_secondary
                symbol = "-"
                lbl_color = self.tokens.text_tertiary
            else:  # Pending
                circle_bg = self.tokens.bg_surface_subtle
                text_color = self.tokens.text_secondary
                symbol = str(i + 1)
                lbl_color = self.tokens.text_secondary

            border_col = self.tokens.border if state == "Pending" else circle_bg
            self.canvas.create_oval(
                cx - radius, cy - radius, cx + radius, cy + radius,
                fill=circle_bg, outline=border_col, width=1.5
            )

            self.canvas.create_text(
                cx, cy, text=symbol,
                font=("Segoe UI", 8, "bold"),
                fill=text_color
            )

            self.canvas.create_text(
                cx, cy + 18, text=title,
                font=("Segoe UI", 8),
                fill=lbl_color
            )


class InvariantChip(ctk.CTkFrame):
    """Compact chip displaying invariant name and verification state."""

    def __init__(self, master, title: str, tokens: ThemeTokens, **kwargs):
        super().__init__(master, corner_radius=tokens.radius_badge, fg_color=tokens.bg_surface_subtle,
                         border_width=1, border_color=tokens.border, height=32, **kwargs)
        self.tokens = tokens
        self.title_text = title

        self.icon_lbl = ctk.CTkLabel(self, text="○", font=("Segoe UI", 10), text_color=tokens.text_tertiary, width=16)
        self.icon_lbl.pack(side=tk.LEFT, padx=(8, 2), pady=4)

        self.name_lbl = ctk.CTkLabel(self, text=title, font=("Segoe UI", 9, "bold"), text_color=tokens.text_primary)
        self.name_lbl.pack(side=tk.LEFT, padx=(0, 4), pady=4)

        self.status_lbl = ctk.CTkLabel(self, text="Pending", font=("Segoe UI", 8), text_color=tokens.text_secondary)
        self.status_lbl.pack(side=tk.LEFT, padx=(0, 8), pady=4)

    def set_result(self, is_pass: bool | None, text: str = ""):
        if is_pass is True:
            self.configure(fg_color=self.tokens.success_bg, border_color=self.tokens.success)
            self.icon_lbl.configure(text="✓", text_color=self.tokens.success)
            self.status_lbl.configure(text=text or "Pass", text_color=self.tokens.success)
        elif is_pass is False:
            self.configure(fg_color=self.tokens.danger_bg, border_color=self.tokens.danger)
            self.icon_lbl.configure(text="✕", text_color=self.tokens.danger)
            self.status_lbl.configure(text=text or "Fail", text_color=self.tokens.danger)
        else:
            self.configure(fg_color=self.tokens.bg_surface_subtle, border_color=self.tokens.border)
            self.icon_lbl.configure(text="○", text_color=self.tokens.text_tertiary)
            self.status_lbl.configure(text="Pending", text_color=self.tokens.text_secondary)


class DecisionBanner(ctk.CTkFrame):
    """Authoritative Security Gate decision banner."""

    def __init__(self, master, tokens: ThemeTokens, **kwargs):
        super().__init__(master, corner_radius=tokens.radius_control, fg_color=tokens.bg_surface_subtle,
                         border_width=1, border_color=tokens.border, **kwargs)
        self.tokens = tokens

        self.icon_lbl = ctk.CTkLabel(self, text="🛡️", font=("Segoe UI", 16))
        self.icon_lbl.pack(side=tk.LEFT, padx=(14, 8), pady=10)

        info_f = ctk.CTkFrame(self, fg_color="transparent")
        info_f.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=8)

        self.decision_lbl = ctk.CTkLabel(
            info_f, text="Security gate: Ready for transmission",
            font=("Segoe UI", 11, "bold"), text_color=tokens.text_primary, anchor="w"
        )
        self.decision_lbl.pack(fill=tk.X)

        self.reason_lbl = ctk.CTkLabel(
            info_f, text="Awaiting transmission verification over hospital network.",
            font=("Segoe UI", 9), text_color=tokens.text_secondary, anchor="w"
        )
        self.reason_lbl.pack(fill=tk.X)

    def set_accepted(self, reason: str):
        self.configure(fg_color=self.tokens.success_bg, border_color=self.tokens.success)
        self.icon_lbl.configure(text="✓", text_color=self.tokens.success)
        self.decision_lbl.configure(text="Transmission accepted — All 5 security invariants verified", text_color=self.tokens.success)
        self.reason_lbl.configure(text=f"Integrity & authenticity proven: {reason}", text_color=self.tokens.text_primary)

    def set_rejected(self, reason_code: str, detail: str):
        self.configure(fg_color=self.tokens.danger_bg, border_color=self.tokens.danger)
        self.icon_lbl.configure(text="✕", text_color=self.tokens.danger)
        self.decision_lbl.configure(text=f"Transmission rejected — {reason_code}", text_color=self.tokens.danger)
        self.reason_lbl.configure(text=f"Adversarial tampering detected: {detail} (Isolated to quarantine)", text_color=self.tokens.danger)

    def reset(self):
        self.configure(fg_color=self.tokens.bg_surface_subtle, border_color=self.tokens.border)
        self.icon_lbl.configure(text="🛡️", text_color=self.tokens.text_secondary)
        self.decision_lbl.configure(text="Security gate: Ready for transmission", text_color=self.tokens.text_primary)
        self.reason_lbl.configure(text="Awaiting transmission verification over hospital network.", text_color=self.tokens.text_secondary)


class CollapsibleStageCard(ctk.CTkFrame):
    """Modern 12px rounded collapsible card for each DIP processing stage."""

    def __init__(self, master, stage_num: int, title: str, tokens: ThemeTokens, is_open: bool = True, **kwargs):
        super().__init__(master, corner_radius=tokens.radius_panel, fg_color=tokens.bg_surface,
                         border_width=1, border_color=tokens.border, **kwargs)
        self.tokens = tokens
        self.is_open = is_open

        # Header click bar
        self.header = ctk.CTkFrame(self, corner_radius=tokens.radius_panel, fg_color=tokens.bg_surface_subtle, height=38)
        self.header.pack(fill=tk.X, padx=2, pady=2)

        self.toggle_btn = ctk.CTkLabel(self.header, text="▼" if is_open else "▶", font=("Segoe UI", 9, "bold"),
                                       text_color=tokens.text_secondary, width=20)
        self.toggle_btn.pack(side=tk.LEFT, padx=(10, 4), pady=6)

        self.title_lbl = ctk.CTkLabel(self.header, text=f"Stage {stage_num}: {title}", font=("Segoe UI", 11, "bold"),
                                      text_color=tokens.text_primary)
        self.title_lbl.pack(side=tk.LEFT, pady=6)

        self.badge_lbl = ctk.CTkLabel(self.header, text="Pending", font=("Segoe UI", 8),
                                      fg_color=tokens.bg_surface, corner_radius=tokens.radius_badge,
                                      text_color=tokens.text_secondary, padx=8, pady=2)
        self.badge_lbl.pack(side=tk.RIGHT, padx=10, pady=6)

        # Body container
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        if is_open:
            self.body.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)

        # Click event binding
        for w in (self.header, self.toggle_btn, self.title_lbl):
            w.bind("<Button-1>", lambda e: self.toggle())

    def toggle(self):
        if self.is_open:
            self.body.pack_forget()
            self.toggle_btn.configure(text="▶")
            self.is_open = False
        else:
            self.body.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)
            self.toggle_btn.configure(text="▼")
            self.is_open = True

    def set_badge(self, text: str, state: str = "normal"):
        if state == "success":
            self.badge_lbl.configure(text=text, fg_color=self.tokens.success_bg, text_color=self.tokens.success)
        elif state == "danger":
            self.badge_lbl.configure(text=text, fg_color=self.tokens.danger_bg, text_color=self.tokens.danger)
        elif state == "skipped":
            self.badge_lbl.configure(text=text, fg_color=self.tokens.bg_hover, text_color=self.tokens.text_tertiary)
        else:
            self.badge_lbl.configure(text=text, fg_color=self.tokens.bg_surface_subtle, text_color=self.tokens.text_secondary)


class UnifiedImageInspectorCard(ctk.CTkFrame):
    """Merged single preview card for the sidebar, eliminating duplicate thumbnails

    and duplicate size captions.
    """

    def __init__(self, master, tokens: ThemeTokens, **kwargs):
        super().__init__(
            master,
            corner_radius=tokens.radius_panel,
            fg_color=tokens.bg_surface_subtle,
            border_width=1,
            border_color=tokens.border,
            **kwargs,
        )
        self.tokens = tokens

        # Header with filename & format badge
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill=tk.X, padx=10, pady=(8, 4))

        self.fn_lbl = ctk.CTkLabel(
            hdr, text="No image loaded", font=("Segoe UI", 9, "bold"),
            text_color=tokens.text_primary, anchor="w",
        )
        self.fn_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.fmt_badge = ctk.CTkLabel(
            hdr, text="--", font=("Segoe UI", 8),
            fg_color=tokens.bg_surface, corner_radius=tokens.radius_badge,
            text_color=tokens.text_secondary, padx=6, pady=1,
        )
        self.fmt_badge.pack(side=tk.RIGHT)

        # Single Image Preview Box
        self.img_lbl = ctk.CTkLabel(
            self, text="[No active image]", font=("Segoe UI", 9),
            text_color=tokens.text_tertiary, fg_color=tokens.bg_surface,
            corner_radius=tokens.radius_control, height=140,
        )
        self.img_lbl.pack(fill=tk.X, padx=8, pady=(2, 6))

        # Integrated Metadata Strip (Dimensions, Channels, Size)
        info_strip = ctk.CTkFrame(self, fg_color="transparent")
        info_strip.pack(fill=tk.X, padx=10, pady=(0, 8))

        self.dim_lbl = ctk.CTkLabel(
            info_strip, text="Dimensions: -- × -- px", font=("Segoe UI", 8),
            text_color=tokens.text_secondary, anchor="w",
        )
        self.dim_lbl.pack(side=tk.LEFT)

        self.size_lbl = ctk.CTkLabel(
            info_strip, text="Size: -- KB", font=("Segoe UI", 8),
            text_color=tokens.text_secondary, anchor="e",
        )
        self.size_lbl.pack(side=tk.RIGHT)

        self.ctk_img = None

    def set_image(self, pil_img: Image.Image, filename: str, dims: tuple[int, int], fmt: str, fsize_kb: float):
        w, h = dims
        self.fn_lbl.configure(text=filename)
        self.fmt_badge.configure(text=f"{fmt.upper()} (uint8)")
        self.dim_lbl.configure(text=f"{w} × {h} px")
        self.size_lbl.configure(text=f"{fsize_kb:.1f} KB")

        thumb = pil_img.copy()
        thumb.thumbnail((280, 140), Image.Resampling.LANCZOS)
        self.ctk_img = ctk.CTkImage(light_image=thumb, dark_image=thumb, size=thumb.size)
        self.img_lbl.configure(image=self.ctk_img, text="")

    def clear(self):
        self.fn_lbl.configure(text="No image loaded")
        self.fmt_badge.configure(text="--")
        self.dim_lbl.configure(text="Dimensions: -- × -- px")
        self.size_lbl.configure(text="Size: -- KB")
        self.img_lbl.configure(image="", text="[No active image]")
        self.ctk_img = None


class ImageViewerCard(ctk.CTkFrame):
    """Aspect-preserving image display card with pixel dimension badge."""

    def __init__(self, master, label_text: str, tokens: ThemeTokens, width: int = 210, height: int = 150, **kwargs):
        super().__init__(master, corner_radius=tokens.radius_control, fg_color=tokens.bg_surface_subtle,
                         border_width=1, border_color=tokens.border, width=width, height=height, **kwargs)
        self.tokens = tokens
        self.target_w = width
        self.target_h = height

        self.caption = ctk.CTkLabel(self, text=label_text, font=("Segoe UI", 9, "bold"),
                                    text_color=tokens.text_secondary, anchor="w")
        self.caption.pack(fill=tk.X, padx=8, pady=(6, 2))

        self.img_lbl = ctk.CTkLabel(self, text="[No image]", font=("Segoe UI", 8),
                                    text_color=tokens.text_tertiary, fg_color=tokens.bg_surface,
                                    corner_radius=tokens.radius_control)
        self.img_lbl.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 4))

        self.dim_badge = ctk.CTkLabel(self, text="-- x -- px", font=("Segoe UI", 8),
                                      text_color=tokens.text_tertiary, anchor="e")
        self.dim_badge.pack(fill=tk.X, padx=8, pady=(0, 4))

    def set_image(self, pil_img: Image.Image, orig_dims: tuple[int, int] | None = None):
        w, h = orig_dims if orig_dims else pil_img.size
        self.dim_badge.configure(text=f"{w} × {h} px")

        thumb = pil_img.copy()
        thumb.thumbnail((self.target_w, self.target_h), Image.Resampling.LANCZOS)
        self.ctk_img = ctk.CTkImage(light_image=thumb, dark_image=thumb, size=thumb.size)
        self.img_lbl.configure(image=self.ctk_img, text="")

    def clear(self, placeholder: str = "[Pending]"):
        self.img_lbl.configure(image="", text=placeholder)
        self.dim_badge.configure(text="-- x -- px")


class DualProbabilityBar(ctk.CTkFrame):
    """Clean horizontal probability distribution bar."""

    def __init__(self, master, tokens: ThemeTokens, **kwargs):
        super().__init__(master, height=18, corner_radius=tokens.radius_badge, fg_color=tokens.bg_surface_subtle,
                         border_width=1, border_color=tokens.border, **kwargs)
        self.tokens = tokens

        self.canvas = tk.Canvas(self, height=16, bd=0, highlightthickness=0, bg=self.tokens.bg_surface_subtle)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.p_norm = 0.5
        self.p_pneu = 0.5
        self.canvas.bind("<Configure>", lambda e: self.redraw())

    def set_probabilities(self, p_normal: float, p_pneumonia: float):
        total = p_normal + p_pneumonia
        if total > 0:
            self.p_norm = p_normal / total
            self.p_pneu = p_pneumonia / total
        else:
            self.p_norm = 0.5
            self.p_pneu = 0.5
        self.redraw()

    def redraw(self):
        self.canvas.delete("all")
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w < 10:
            return

        w_norm = int(w * self.p_norm)
        if w_norm > 0:
            self.canvas.create_rectangle(0, 0, w_norm, h, fill=self.tokens.success, outline="")
        if w - w_norm > 0:
            self.canvas.create_rectangle(w_norm, 0, w, h, fill=self.tokens.danger, outline="")

        mid_x = int(w * 0.5)
        self.canvas.create_line(mid_x, 0, mid_x, h, fill="#FFFFFF", width=2)


class BatchResultsDialog(ctk.CTkToplevel):
    """Clinical audit modal showing complete batch attack verification results."""

    def __init__(self, master, results: list[dict], tokens: ThemeTokens):
        super().__init__(master)
        self.title("Batch Attack Verification Audit — CIA Triad Gate Telemetry")
        self.geometry("980x560")
        self.minsize(800, 400)
        self.configure(fg_color=tokens.bg_window)

        # Header
        hdr = ctk.CTkFrame(self, corner_radius=tokens.radius_panel, fg_color=tokens.bg_surface)
        hdr.pack(fill=tk.X, padx=16, pady=(16, 10))

        ctk.CTkLabel(
            hdr, text="Batch Security Verification Results", font=("Segoe UI Variable", 14, "bold"),
            text_color=tokens.text_primary,
        ).pack(side=tk.LEFT, padx=14, pady=10)

        n_attacks = len(results)
        n_quar = sum(1 for r in results if r["decision"] == "REJECTED")
        summary_txt = f"{n_quar}/{n_attacks} adversarial attacks detected & quarantined"
        ctk.CTkLabel(
            hdr, text=summary_txt, font=("Segoe UI", 10, "bold"),
            fg_color=tokens.success_bg if n_quar == n_attacks else tokens.warning_bg,
            text_color=tokens.success if n_quar == n_attacks else tokens.warning,
            corner_radius=tokens.radius_badge, padx=8, pady=3,
        ).pack(side=tk.RIGHT, padx=14, pady=10)

        # Scrollable table
        tbl_frame = ctk.CTkScrollableFrame(self, fg_color=tokens.bg_surface, corner_radius=tokens.radius_panel)
        tbl_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=4)

        # Table header row
        cols = [
            ("Attack Vector", 230),
            ("CIA", 60),
            ("Expected Invariant", 180),
            ("Actual Invariant", 180),
            ("Decision", 90),
            ("Tampered Blocks", 110),
        ]
        hdr_row = ctk.CTkFrame(tbl_frame, fg_color=tokens.bg_surface_subtle, height=32, corner_radius=tokens.radius_control)
        hdr_row.pack(fill=tk.X, pady=(0, 4))
        for col_name, col_w in cols:
            lbl = ctk.CTkLabel(hdr_row, text=col_name, font=("Segoe UI", 9, "bold"),
                               text_color=tokens.text_secondary, width=col_w, anchor="w")
            lbl.pack(side=tk.LEFT, padx=6, pady=4)

        # Data rows
        for r in results:
            row = ctk.CTkFrame(tbl_frame, fg_color=tokens.bg_window, corner_radius=tokens.radius_control, height=30)
            row.pack(fill=tk.X, pady=2)

            # Attack name
            ctk.CTkLabel(row, text=r["attack_name"], font=("Segoe UI", 9),
                         text_color=tokens.text_primary, width=230, anchor="w").pack(side=tk.LEFT, padx=6)

            # CIA
            cia_color = tokens.danger if r["cia"] == "Integrity" else (tokens.info if r["cia"] == "Confidentiality" else tokens.warning)
            ctk.CTkLabel(row, text=r["cia"], font=("Segoe UI", 8, "bold"),
                         text_color=cia_color, width=60, anchor="w").pack(side=tk.LEFT, padx=6)

            # Expected
            ctk.CTkLabel(row, text=r["expected_inv"], font=("Segoe UI", 8),
                         text_color=tokens.text_secondary, width=180, anchor="w").pack(side=tk.LEFT, padx=6)

            # Actual
            is_match = (r["expected_inv"] == r["actual_inv"])
            act_color = tokens.success if is_match else tokens.danger
            ctk.CTkLabel(row, text=r["actual_inv"], font=("Segoe UI", 8, "bold"),
                         text_color=act_color, width=180, anchor="w").pack(side=tk.LEFT, padx=6)

            # Decision
            dec = r["decision"]
            dec_bg = tokens.danger_bg if dec == "REJECTED" else tokens.success_bg
            dec_fg = tokens.danger if dec == "REJECTED" else tokens.success
            dec_lbl = ctk.CTkLabel(row, text=dec, font=("Segoe UI", 8, "bold"),
                                   fg_color=dec_bg, text_color=dec_fg, corner_radius=tokens.radius_badge,
                                   width=80, padx=4, pady=1)
            dec_lbl.pack(side=tk.LEFT, padx=6)

            # Blocks
            tb = r.get("tampered_blocks", 0)
            tot = r.get("total_blocks", 0)
            blk_txt = f"{tb} / {tot}" if tot > 0 else "--"
            ctk.CTkLabel(row, text=blk_txt, font=("Cascadia Mono", 8),
                         text_color=tokens.text_primary, width=110, anchor="w").pack(side=tk.LEFT, padx=6)

        # Footer button
        close_btn = ctk.CTkButton(
            self, text="Close Audit Window", font=("Segoe UI", 10, "bold"), height=32,
            fg_color=tokens.accent_primary, hover_color=tokens.accent_primary_hover,
            text_color=tokens.text_inverse, corner_radius=tokens.radius_control,
            command=self.destroy,
        )
        close_btn.pack(pady=12)


class HexDumpViewerDialog(ctk.CTkToplevel):
    """Clinical forensic payload inspector showing magic frame, headers & hex bytes."""

    def __init__(self, master, file_path: str, raw_bytes: bytes, tokens: ThemeTokens):
        super().__init__(master)
        self.title(f"Forensic Payload Inspector — {file_path}")
        self.geometry("780x500")
        self.configure(fg_color=tokens.bg_window)

        hdr = ctk.CTkFrame(self, fg_color=tokens.bg_surface, corner_radius=tokens.radius_panel)
        hdr.pack(fill=tk.X, padx=14, pady=(14, 8))

        ctk.CTkLabel(
            hdr, text=f"Payload File: {file_path}", font=("Segoe UI Variable", 11, "bold"),
            text_color=tokens.text_primary,
        ).pack(side=tk.LEFT, padx=12, pady=10)

        ctk.CTkLabel(
            hdr, text=f"{len(raw_bytes):,} bytes", font=("Cascadia Mono", 9),
            text_color=tokens.text_secondary,
        ).pack(side=tk.RIGHT, padx=12, pady=10)

        # Hex Dump Text Box
        txt = ctk.CTkTextbox(
            self, font=("Cascadia Mono", 9), fg_color=tokens.bg_surface,
            text_color=tokens.text_primary, corner_radius=tokens.radius_panel,
        )
        txt.pack(fill=tk.BOTH, expand=True, padx=14, pady=4)

        # Format hex dump (first 2048 bytes)
        dump_len = min(len(raw_bytes), 2048)
        lines = []
        for i in range(0, dump_len, 16):
            chunk = raw_bytes[i:i+16]
            hex_part = " ".join(f"{b:02X}" for b in chunk)
            ascii_part = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
            lines.append(f"{i:06X}  {hex_part:<48}  |{ascii_part}|")

        if len(raw_bytes) > 2048:
            lines.append(f"\n... [{len(raw_bytes) - 2048} bytes truncated for display] ...")

        txt.insert("1.0", "\n".join(lines))
        txt.configure(state="disabled")

        close_btn = ctk.CTkButton(
            self, text="Close", width=100, height=28,
            fg_color=tokens.bg_hover, hover_color=tokens.bg_active,
            text_color=tokens.text_primary, corner_radius=tokens.radius_control,
            command=self.destroy,
        )
        close_btn.pack(pady=10)
