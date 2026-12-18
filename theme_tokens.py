"""Theme Design System Tokens for Clinical Research Workstation (v2 Projector-Ready).

Clinical slate/navy aesthetic with accessible contrast ratios, generous padding,
and dedicated emerald/amber/orange/crimson tier tokens for 4-tier CN admission control.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ThemeTokens:
    mode: str

    # Backgrounds & Surfaces
    bg_window: str
    bg_surface: str
    bg_surface_subtle: str
    bg_hover: str
    bg_active: str
    border: str
    border_subtle: str

    # Typography Colors
    text_primary: str
    text_secondary: str
    text_tertiary: str
    text_inverse: str

    # Accents
    accent_primary: str
    accent_primary_hover: str
    accent_secondary: str
    accent_secondary_hover: str

    # Semantic & 4-Tier Risk Status Colors
    success: str        # Emerald (LOW -> dip_inbox)
    success_bg: str
    amber: str          # Amber (MEDIUM -> enhanced_forensics)
    amber_bg: str
    warning: str        # Orange (HIGH -> manual_review)
    warning_bg: str
    danger: str         # Crimson (CRITICAL -> quarantine)
    danger_bg: str
    info: str
    info_bg: str

    # Font Families
    font_family_main: str
    font_family_mono: str

    # Geometry & Radii
    radius_control: int = 8
    radius_panel: int = 12
    radius_badge: int = 10


LIGHT_THEME = ThemeTokens(
    mode="light",
    bg_window="#F1F5F9",
    bg_surface="#FFFFFF",
    bg_surface_subtle="#F8FAFC",
    bg_hover="#E2E8F0",
    bg_active="#CBD5E1",
    border="#CBD5E1",
    border_subtle="#E2E8F0",
    text_primary="#0F172A",
    text_secondary="#334155",
    text_tertiary="#64748B",
    text_inverse="#FFFFFF",
    accent_primary="#1E3A8A",
    accent_primary_hover="#1E40AF",
    accent_secondary="#0F766E",
    accent_secondary_hover="#115E59",
    success="#059669",
    success_bg="#ECFDF5",
    amber="#D97706",
    amber_bg="#FFFBEB",
    warning="#EA580C",
    warning_bg="#FFF7ED",
    danger="#DC2626",
    danger_bg="#FEF2F2",
    info="#2563EB",
    info_bg="#EFF6FF",
    font_family_main="Segoe UI",
    font_family_mono="Cascadia Mono",
)

DARK_THEME = ThemeTokens(
    mode="dark",
    bg_window="#0F172A",
    bg_surface="#1E293B",
    bg_surface_subtle="#162032",
    bg_hover="#334155",
    bg_active="#475569",
    border="#334155",
    border_subtle="#283548",
    text_primary="#F8FAFC",
    text_secondary="#CBD5E1",
    text_tertiary="#94A3B8",
    text_inverse="#0F172A",
    accent_primary="#3B82F6",
    accent_primary_hover="#60A5FA",
    accent_secondary="#14B8A6",
    accent_secondary_hover="#2DD4BF",
    success="#34D399",
    success_bg="#064E3B",
    amber="#FBBF24",
    amber_bg="#451A03",
    warning="#FB923C",
    warning_bg="#431407",
    danger="#F87171",
    danger_bg="#450A0A",
    info="#60A5FA",
    info_bg="#172554",
    font_family_main="Segoe UI",
    font_family_mono="Cascadia Mono",
)
