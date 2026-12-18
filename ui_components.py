"""Reusable Projector-Ready UI Components for Clinical Research Workstation v2.

Features >= 11pt minimum readable typography across all widgets, generous padding,
high-contrast risk-tier pill badges, and the 7-step CN -> DIP -> U-Net -> DenseNet stepper.
"""

from __future__ import annotations

import tkinter as tk
import customtkinter as ctk
from PIL import Image

from theme_tokens import ThemeTokens


def tier_colors(tier: str, t: ThemeTokens) -> tuple[str, str]:
    up = tier.upper()
    if up == "LOW":
        return t.success, t.success_bg
    if up == "MEDIUM":
        return t.amber, t.amber_bg
    if up == "HIGH":
        return t.warning, t.warning_bg
    if up == "CRITICAL":
        return t.danger, t.danger_bg
    return t.text_secondary, t.bg_surface_subtle


class AccessibleSegmentedButton(ctk.CTkSegmentedButton):
    """High-contrast segmented control with pure white text on selected items."""

    def __init__(self, master, tokens: ThemeTokens, selected_text_color: str = "#FFFFFF", **kwargs):
        self.tokens = tokens
        self._sel_text_color = selected_text_color
        self._unsel_text_color = tokens.text_primary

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
            btn.configure(text_color=self._sel_text_color if val == self._current_value else self._unsel_text_color)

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
    """Projector-ready 7-step horizontal pipeline stepper for CN -> DIP -> AI."""

    def __init__(self, master, tokens: ThemeTokens, **kwargs):
        super().__init__(master, fg_color="transparent", height=66, **kwargs)
        self.tokens = tokens
        self.steps = [
            ("Image Loaded", "loaded"),
            ("SXTV2 & Crypto Gate", "crypto_gate"),
            ("2-Stage Risk & Routing", "risk_routing"),
            ("DIP Adaptive-M1 v2", "dip_prep"),
            ("U-Net & Morph Masks", "unet_seg"),
            ("EfficientNet-B0 (AI)", "inference"),
            ("Clinical Verdict", "complete"),
        ]
        self.step_states: dict[str, str] = {key: "Pending" for _, key in self.steps}

        self.canvas = tk.Canvas(self, height=64, bd=0, highlightthickness=0, bg=self.tokens.bg_surface)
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
        if w < 120:
            return

        n = len(self.steps)
        step_spacing = w / n
        cy = 20
        radius = 13

        for i in range(n - 1):
            x1 = (i + 0.5) * step_spacing + radius + 5
            x2 = (i + 1.5) * step_spacing - radius - 5
            next_state = self.step_states[self.steps[i + 1][1]]
            line_color = self.tokens.success if next_state == "Completed" else self.tokens.border
            self.canvas.create_line(x1, cy, x2, cy, fill=line_color, width=2.5)

        for i, (title, key) in enumerate(self.steps):
            cx = (i + 0.5) * step_spacing
            state = self.step_states[key]

            if state == "Completed":
                circle_bg, text_color, symbol, lbl_color = self.tokens.success, "#FFFFFF", "✓", self.tokens.text_primary
            elif state == "Running":
                circle_bg, text_color, symbol, lbl_color = self.tokens.accent_primary, "#FFFFFF", "●", self.tokens.accent_primary
            elif state in ("Rejected", "Blocked"):
                circle_bg, text_color, symbol, lbl_color = self.tokens.danger, "#FFFFFF", "✕", self.tokens.danger
            elif state == "Held":
                circle_bg, text_color, symbol, lbl_color = self.tokens.warning, "#FFFFFF", "!", self.tokens.warning
            elif state == "Skipped":
                circle_bg, text_color, symbol, lbl_color = self.tokens.bg_hover, self.tokens.text_secondary, "-", self.tokens.text_tertiary
            else:
                circle_bg, text_color, symbol, lbl_color = self.tokens.bg_surface_subtle, self.tokens.text_secondary, str(i + 1), self.tokens.text_secondary

            border_col = self.tokens.border if state == "Pending" else circle_bg
            self.canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius, fill=circle_bg, outline=border_col, width=1.5)
            self.canvas.create_text(cx, cy, text=symbol, font=(self.tokens.font_family_main, 11, "bold"), fill=text_color)
            self.canvas.create_text(cx, cy + 25, text=title, font=(self.tokens.font_family_main, 11), fill=lbl_color)


class InvariantChip(ctk.CTkFrame):
    """Readable invariant chip (>= 11pt font)."""

    def __init__(self, master, title: str, tokens: ThemeTokens, **kwargs):
        super().__init__(
            master, corner_radius=tokens.radius_badge, fg_color=tokens.bg_surface_subtle,
            border_width=1, border_color=tokens.border, height=40, **kwargs
        )
        self.tokens = tokens
        self.icon_lbl = ctk.CTkLabel(self, text="○", font=(tokens.font_family_main, 12, "bold"), text_color=tokens.text_tertiary, width=18)
        self.icon_lbl.pack(side=tk.LEFT, padx=(10, 4), pady=6)

        self.name_lbl = ctk.CTkLabel(self, text=title, font=(tokens.font_family_main, 11, "bold"), text_color=tokens.text_primary)
        self.name_lbl.pack(side=tk.LEFT, padx=(0, 6), pady=6)

        self.status_lbl = ctk.CTkLabel(self, text="Pending", font=(tokens.font_family_main, 11), text_color=tokens.text_secondary)
        self.status_lbl.pack(side=tk.LEFT, padx=(0, 10), pady=6)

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
    """Authoritative Security Gate & 4-Tier Risk Decision Banner."""

    def __init__(self, master, tokens: ThemeTokens, **kwargs):
        super().__init__(
            master, corner_radius=tokens.radius_panel, fg_color=tokens.bg_surface_subtle,
            border_width=1, border_color=tokens.border, **kwargs
        )
        self.tokens = tokens

        self.icon_lbl = ctk.CTkLabel(self, text="🛡️", font=(tokens.font_family_main, 20))
        self.icon_lbl.pack(side=tk.LEFT, padx=(16, 10), pady=12)

        info_f = ctk.CTkFrame(self, fg_color="transparent")
        info_f.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=10)

        self.decision_lbl = ctk.CTkLabel(
            info_f, text="CN Risk-Adaptive Gate: Ready for SXTV2 Transmission",
            font=(tokens.font_family_main, 14, "bold"), text_color=tokens.text_primary, anchor="w"
        )
        self.decision_lbl.pack(fill=tk.X)

        self.reason_lbl = ctk.CTkLabel(
            info_f, text="Select a clinical preset or upload any radiograph, then choose a CN Context/Attack scenario.",
            font=(tokens.font_family_main, 11), text_color=tokens.text_secondary, anchor="w"
        )
        self.reason_lbl.pack(fill=tk.X, pady=(2, 0))

        self.tier_pill = ctk.CTkLabel(
            self, text="TIER: PENDING", font=(tokens.font_family_main, 12, "bold"),
            fg_color=tokens.bg_surface, text_color=tokens.text_secondary,
            corner_radius=12, padx=14, pady=6
        )
        self.tier_pill.pack(side=tk.RIGHT, padx=16, pady=12)

    def set_decision(self, tier: str, headline: str, detail: str, folder: str):
        fg, bg = tier_colors(tier, self.tokens)
        self.configure(fg_color=bg, border_color=fg)
        icon = "✓" if tier in ("LOW", "MEDIUM") else ("!" if tier == "HIGH" else "✕")
        self.icon_lbl.configure(text=icon, text_color=fg)
        self.decision_lbl.configure(text=headline, text_color=fg)
        self.reason_lbl.configure(text=detail, text_color=self.tokens.text_primary)
        self.tier_pill.configure(text=f"{tier} → {folder}/", fg_color=fg, text_color="#FFFFFF")

    def reset(self):
        self.configure(fg_color=self.tokens.bg_surface_subtle, border_color=self.tokens.border)
        self.icon_lbl.configure(text="🛡️", text_color=self.tokens.text_secondary)
        self.decision_lbl.configure(text="CN Risk-Adaptive Gate: Ready for SXTV2 Transmission", text_color=self.tokens.text_primary)
        self.reason_lbl.configure(text="Select a clinical preset or upload any radiograph, then choose a CN Context/Attack scenario.", text_color=self.tokens.text_secondary)
        self.tier_pill.configure(text="TIER: PENDING", fg_color=self.tokens.bg_surface, text_color=self.tokens.text_secondary)


class CollapsibleStageCard(ctk.CTkFrame):
    """Collapsible card for DIP/Segmentation/Classifier stages (>= 13pt header)."""

    def __init__(self, master, stage_num: int, title: str, tokens: ThemeTokens, is_open: bool = True, **kwargs):
        super().__init__(
            master, corner_radius=tokens.radius_panel, fg_color=tokens.bg_surface,
            border_width=1, border_color=tokens.border, **kwargs
        )
        self.tokens = tokens
        self.is_open = is_open

        self.header = ctk.CTkFrame(self, corner_radius=tokens.radius_panel, fg_color=tokens.bg_surface_subtle, height=44)
        self.header.pack(fill=tk.X, padx=4, pady=4)

        self.toggle_btn = ctk.CTkLabel(
            self.header, text="▼" if is_open else "▶",
            font=(tokens.font_family_main, 12, "bold"), text_color=tokens.text_secondary, width=24
        )
        self.toggle_btn.pack(side=tk.LEFT, padx=(12, 6), pady=8)

        self.title_lbl = ctk.CTkLabel(
            self.header, text=f"Stage {stage_num}: {title}",
            font=(tokens.font_family_main, 13, "bold"), text_color=tokens.text_primary
        )
        self.title_lbl.pack(side=tk.LEFT, pady=8)

        self.badge_lbl = ctk.CTkLabel(
            self.header, text="Pending", font=(tokens.font_family_main, 11, "bold"),
            fg_color=tokens.bg_surface, corner_radius=tokens.radius_badge,
            text_color=tokens.text_secondary, padx=10, pady=4
        )
        self.badge_lbl.pack(side=tk.RIGHT, padx=12, pady=8)

        self.body = ctk.CTkFrame(self, fg_color="transparent")
        if is_open:
            self.body.pack(fill=tk.BOTH, expand=True, padx=14, pady=12)

        for w in (self.header, self.toggle_btn, self.title_lbl):
            w.bind("<Button-1>", lambda e: self.toggle())

    def toggle(self):
        if self.is_open:
            self.body.pack_forget()
            self.toggle_btn.configure(text="▶")
            self.is_open = False
        else:
            self.body.pack(fill=tk.BOTH, expand=True, padx=14, pady=12)
            self.toggle_btn.configure(text="▼")
            self.is_open = True

    def set_badge(self, text: str, state: str = "normal"):
        if state == "success":
            self.badge_lbl.configure(text=text, fg_color=self.tokens.success_bg, text_color=self.tokens.success)
        elif state == "warning":
            self.badge_lbl.configure(text=text, fg_color=self.tokens.warning_bg, text_color=self.tokens.warning)
        elif state == "danger":
            self.badge_lbl.configure(text=text, fg_color=self.tokens.danger_bg, text_color=self.tokens.danger)
        elif state == "skipped":
            self.badge_lbl.configure(text=text, fg_color=self.tokens.bg_hover, text_color=self.tokens.text_tertiary)
        else:
            self.badge_lbl.configure(text=text, fg_color=self.tokens.bg_surface_subtle, text_color=self.tokens.text_secondary)


class UnifiedImageInspectorCard(ctk.CTkFrame):
    """Sidebar X-Ray thumbnail and native resolution/size card."""

    def __init__(self, master, tokens: ThemeTokens, thumb_height: int = 150, **kwargs):
        super().__init__(
            master, corner_radius=tokens.radius_panel, fg_color=tokens.bg_surface_subtle,
            border_width=1, border_color=tokens.border, **kwargs
        )
        self.tokens = tokens
        self.thumb_height = thumb_height
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill=tk.X, padx=10, pady=(6, 4))

        self.fn_lbl = ctk.CTkLabel(hdr, text="No image loaded", font=(tokens.font_family_main, 12, "bold"), text_color=tokens.text_primary, anchor="w")
        self.fn_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.fmt_badge = ctk.CTkLabel(hdr, text="--", font=(tokens.font_family_main, 11), fg_color=tokens.bg_surface, corner_radius=tokens.radius_badge, text_color=tokens.text_secondary, padx=8, pady=2)
        self.fmt_badge.pack(side=tk.RIGHT)

        self.img_lbl = ctk.CTkLabel(self, text="[No active image]", font=(tokens.font_family_main, 11), text_color=tokens.text_tertiary, fg_color=tokens.bg_surface, corner_radius=tokens.radius_control, height=thumb_height)
        self.img_lbl.pack(fill=tk.X, padx=10, pady=(2, 6))

        info_strip = ctk.CTkFrame(self, fg_color="transparent")
        info_strip.pack(fill=tk.X, padx=10, pady=(0, 6))

        self.dim_lbl = ctk.CTkLabel(info_strip, text="-- × -- px", font=(tokens.font_family_main, 11), text_color=tokens.text_secondary, anchor="w")
        self.dim_lbl.pack(side=tk.LEFT)

        self.size_lbl = ctk.CTkLabel(info_strip, text="-- KB", font=(tokens.font_family_main, 11), text_color=tokens.text_secondary, anchor="e")
        self.size_lbl.pack(side=tk.RIGHT)
        self.ctk_img = None

    def set_image(self, pil_img: Image.Image, filename: str, dims: tuple[int, int], fmt: str, fsize_kb: float):
        w, h = dims
        self.fn_lbl.configure(text=filename[:28] + ("…" if len(filename) > 28 else ""))
        self.fmt_badge.configure(text=f"{fmt.upper()} u8")
        self.dim_lbl.configure(text=f"{w} × {h} px")
        self.size_lbl.configure(text=f"{fsize_kb:.1f} KB")

        thumb = pil_img.copy()
        thumb.thumbnail((320, self.thumb_height), Image.Resampling.LANCZOS)
        self.ctk_img = ctk.CTkImage(light_image=thumb, dark_image=thumb, size=thumb.size)
        self.img_lbl.configure(image=self.ctk_img, text="")

    def clear(self):
        self.fn_lbl.configure(text="No image loaded")
        self.fmt_badge.configure(text="--")
        self.dim_lbl.configure(text="-- × -- px")
        self.size_lbl.configure(text="-- KB")
        self.img_lbl.configure(image="", text="[No active image]")
        self.ctk_img = None


class ImageViewerCard(ctk.CTkFrame):
    """Aspect-preserving image card with readable caption & dimension badge."""

    def __init__(self, master, label_text: str, tokens: ThemeTokens, width: int = 230, height: int = 165, **kwargs):
        super().__init__(
            master, corner_radius=tokens.radius_control, fg_color=tokens.bg_surface_subtle,
            border_width=1, border_color=tokens.border, width=width, height=height + 48, **kwargs
        )
        self.tokens = tokens
        self.target_w = width - 16
        self.target_h = height

        self.caption = ctk.CTkLabel(self, text=label_text, font=(tokens.font_family_main, 11, "bold"), text_color=tokens.text_primary, anchor="w")
        self.caption.pack(fill=tk.X, padx=10, pady=(8, 4))

        self.img_lbl = ctk.CTkLabel(self, text="[Pending]", font=(tokens.font_family_main, 11), text_color=tokens.text_tertiary, fg_color=tokens.bg_surface, corner_radius=tokens.radius_control, height=height)
        self.img_lbl.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 4))

        self.dim_badge = ctk.CTkLabel(self, text="-- × -- px", font=(tokens.font_family_main, 11), text_color=tokens.text_secondary, anchor="e")
        self.dim_badge.pack(fill=tk.X, padx=10, pady=(0, 6))
        self.ctk_img = None

    def set_image(self, pil_img: Image.Image, orig_dims: tuple[int, int] | None = None):
        w, h = orig_dims if orig_dims else pil_img.size
        self.dim_badge.configure(text=f"{w} × {h} px")
        thumb = pil_img.copy()
        thumb.thumbnail((self.target_w, self.target_h), Image.Resampling.LANCZOS)
        self.ctk_img = ctk.CTkImage(light_image=thumb, dark_image=thumb, size=thumb.size)
        self.img_lbl.configure(image=self.ctk_img, text="")

    def clear(self, placeholder: str = "[Pending]"):
        self.img_lbl.configure(image="", text=placeholder)
        self.dim_badge.configure(text="-- × -- px")
        self.ctk_img = None


class DualProbabilityBar(ctk.CTkFrame):
    """Horizontal confidence bar with 0.50 decision threshold marker."""

    def __init__(self, master, tokens: ThemeTokens, **kwargs):
        super().__init__(master, height=22, corner_radius=tokens.radius_badge, fg_color=tokens.bg_surface_subtle, border_width=1, border_color=tokens.border, **kwargs)
        self.tokens = tokens
        self.canvas = tk.Canvas(self, height=20, bd=0, highlightthickness=0, bg=self.tokens.bg_surface_subtle)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.p_norm = 0.5
        self.p_pneu = 0.5
        self.canvas.bind("<Configure>", lambda e: self.redraw())

    def set_probabilities(self, p_normal: float, p_pneumonia: float):
        tot = p_normal + p_pneumonia
        if tot > 0:
            self.p_norm, self.p_pneu = p_normal / tot, p_pneumonia / tot
        else:
            self.p_norm, self.p_pneu = 0.5, 0.5
        self.redraw()

    def redraw(self):
        self.canvas.delete("all")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 10:
            return
        w_norm = int(w * self.p_norm)
        if w_norm > 0:
            self.canvas.create_rectangle(0, 0, w_norm, h, fill=self.tokens.success, outline="")
        if w - w_norm > 0:
            self.canvas.create_rectangle(w_norm, 0, w, h, fill=self.tokens.danger, outline="")
        mid_x = int(w * 0.5)
        self.canvas.create_line(mid_x, 0, mid_x, h, fill="#FFFFFF", width=2)


class HexDumpViewerDialog(ctk.CTkToplevel):
    """Readable 11pt monospace hex/byte inspector dialog."""

    def __init__(self, master, file_path: str, raw_bytes: bytes, tokens: ThemeTokens):
        super().__init__(master)
        self.title(f"SXTV2 Wire / File Inspector — {file_path}")
        self.geometry("860x560")
        self.configure(fg_color=tokens.bg_window)

        hdr = ctk.CTkFrame(self, fg_color=tokens.bg_surface, corner_radius=tokens.radius_panel)
        hdr.pack(fill=tk.X, padx=16, pady=(16, 10))
        ctk.CTkLabel(hdr, text=f"File: {file_path}", font=(tokens.font_family_main, 13, "bold"), text_color=tokens.text_primary).pack(side=tk.LEFT, padx=14, pady=12)
        ctk.CTkLabel(hdr, text=f"{len(raw_bytes):,} bytes", font=(tokens.font_family_mono, 11), text_color=tokens.text_secondary).pack(side=tk.RIGHT, padx=14, pady=12)

        txt = ctk.CTkTextbox(self, font=(tokens.font_family_mono, 11), fg_color=tokens.bg_surface, text_color=tokens.text_primary, corner_radius=tokens.radius_panel)
        txt.pack(fill=tk.BOTH, expand=True, padx=16, pady=4)

        dump_len = min(len(raw_bytes), 2048)
        lines = []
        for i in range(0, dump_len, 16):
            chunk = raw_bytes[i : i + 16]
            hex_part = " ".join(f"{b:02X}" for b in chunk)
            ascii_part = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
            lines.append(f"{i:06X}  {hex_part:<48}  |{ascii_part}|")
        if len(raw_bytes) > 2048:
            lines.append(f"\n... [{len(raw_bytes) - 2048:,} bytes truncated] ...")
        txt.insert("1.0", "\n".join(lines))
        txt.configure(state="disabled")

        ctk.CTkButton(self, text="Close", width=120, height=34, font=(tokens.font_family_main, 12, "bold"), fg_color=tokens.bg_hover, text_color=tokens.text_primary, command=self.destroy).pack(pady=12)


class BatchResultsDialog(ctk.CTkToplevel):
    """Readable modal showing batch verification results across all 6 CN scenarios."""

    def __init__(self, master, results: list[dict], tokens: ThemeTokens):
        super().__init__(master)
        self.title("CN Gate 6-Scenario Verification Audit")
        self.geometry("1040x520")
        self.configure(fg_color=tokens.bg_window)

        hdr = ctk.CTkFrame(self, corner_radius=tokens.radius_panel, fg_color=tokens.bg_surface)
        hdr.pack(fill=tk.X, padx=16, pady=(16, 10))
        ctk.CTkLabel(hdr, text="All 6 CN Context & Attack Scenarios — Live Gate Audit", font=(tokens.font_family_main, 14, "bold"), text_color=tokens.text_primary).pack(side=tk.LEFT, padx=14, pady=12)

        tbl = ctk.CTkScrollableFrame(self, fg_color=tokens.bg_surface, corner_radius=tokens.radius_panel)
        tbl.pack(fill=tk.BOTH, expand=True, padx=16, pady=4)

        cols = [("Scenario", 320), ("Gate Pass", 95), ("Tier", 95), ("Folder", 160), ("R_fused", 85), ("Blocked %", 110)]
        hrow = ctk.CTkFrame(tbl, fg_color=tokens.bg_surface_subtle, corner_radius=tokens.radius_control)
        hrow.pack(fill=tk.X, pady=(0, 6))
        for cname, cw in cols:
            ctk.CTkLabel(hrow, text=cname, font=(tokens.font_family_main, 11, "bold"), text_color=tokens.text_secondary, width=cw, anchor="w").pack(side=tk.LEFT, padx=8, pady=6)

        for r in results:
            row = ctk.CTkFrame(tbl, fg_color=tokens.bg_window, corner_radius=tokens.radius_control)
            row.pack(fill=tk.X, pady=3)
            fg, bg = tier_colors(r["tier"], tokens)
            ctk.CTkLabel(row, text=r["scenario"], font=(tokens.font_family_main, 11), text_color=tokens.text_primary, width=320, anchor="w").pack(side=tk.LEFT, padx=8, pady=6)
            ctk.CTkLabel(row, text="PASS" if r["gate_passed"] else "FAIL", font=(tokens.font_family_main, 11, "bold"), text_color=tokens.success if r["gate_passed"] else tokens.danger, width=95, anchor="w").pack(side=tk.LEFT, padx=8)
            ctk.CTkLabel(row, text=r["tier"], font=(tokens.font_family_main, 11, "bold"), fg_color=bg, text_color=fg, corner_radius=8, width=95).pack(side=tk.LEFT, padx=8)
            ctk.CTkLabel(row, text=r["folder"], font=(tokens.font_family_mono, 11), text_color=tokens.text_primary, width=160, anchor="w").pack(side=tk.LEFT, padx=8)
            ctk.CTkLabel(row, text=f"{r['r_fused']:.4f}", font=(tokens.font_family_mono, 11), text_color=tokens.text_primary, width=85, anchor="w").pack(side=tk.LEFT, padx=8)
            ctk.CTkLabel(row, text=f"{r['failed_pct']:.2f}%", font=(tokens.font_family_mono, 11), text_color=tokens.text_primary, width=110, anchor="w").pack(side=tk.LEFT, padx=8)

        ctk.CTkButton(self, text="Close Audit", font=(tokens.font_family_main, 12, "bold"), height=36, fg_color=tokens.accent_primary, text_color="#FFFFFF", command=self.destroy).pack(pady=12)
