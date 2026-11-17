"""Theme Design System Tokens for Clinical Research Workstation.

Modern Windows 11-era design tokens:
- Light & Dark palettes
- 8px control corners, 12px panel corners
- Spacing scale: 4, 8, 12, 16, 24 px
- Typography scale: Segoe UI Variable / Segoe UI
- Contrast ratio >= 4.5:1
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ThemeTokens:
    # Mode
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
    accent_primary: str      # Muted Navy
    accent_primary_hover: str
    accent_secondary: str    # Restrained Teal
    accent_secondary_hover: str

    # Semantic Status
    success: str
    success_bg: str
    warning: str
    warning_bg: str
    danger: str
    danger_bg: str
    info: str
    info_bg: str

    # Font Families
    font_family_main: str
    font_family_mono: str

    # Geometry & Radii
    radius_control: int = 8
    radius_panel: int = 12
    radius_badge: int = 6


LIGHT_THEME = ThemeTokens(
    mode="light",
    bg_window="#F3F3F3",
    bg_surface="#FFFFFF",
    bg_surface_subtle="#F8F9FA",
    bg_hover="#EAEBED",
    bg_active="#DFE1E5",
    border="#E3E5E8",
    border_subtle="#EEEEF0",
    text_primary="#1F2328",
    text_secondary="#5B636B",
    text_tertiary="#8C959F",
    text_inverse="#FFFFFF",
    accent_primary="#1F4E79",        # Muted Navy
    accent_primary_hover="#183E61",
    accent_secondary="#2A7F7A",      # Restrained Teal
    accent_secondary_hover="#216460",
    success="#2E7D4F",
    success_bg="#EBF7EE",
    warning="#B7791F",
    warning_bg="#FEF8EC",
    danger="#B3382C",
    danger_bg="#FDECEB",
    info="#2563EB",
    info_bg="#EFF6FF",
    font_family_main="Segoe UI Variable, Segoe UI, sans-serif",
    font_family_mono="Cascadia Mono, Consolas, monospace",
)

DARK_THEME = ThemeTokens(
    mode="dark",
    bg_window="#1E1F22",
    bg_surface="#2A2B2F",
    bg_surface_subtle="#242528",
    bg_hover="#35373D",
    bg_active="#3E4047",
    border="#3E4046",
    border_subtle="#323338",
    text_primary="#F0F2F5",
    text_secondary="#A0A5AD",
    text_tertiary="#71767E",
    text_inverse="#1F2328",
    accent_primary="#4B89BF",        # Accessible soft Navy
    accent_primary_hover="#5B9BD5",
    accent_secondary="#45B3AC",      # Soft Teal
    accent_secondary_hover="#56C5BE",
    success="#38A169",
    success_bg="#1C3829",
    warning="#DD6B20",
    warning_bg="#3D2916",
    danger="#E53E3E",
    danger_bg="#3C1F20",
    info="#3B82F6",
    info_bg="#1E293B",
    font_family_main="Segoe UI Variable, Segoe UI, sans-serif",
    font_family_mono="Cascadia Mono, Consolas, monospace",
)
