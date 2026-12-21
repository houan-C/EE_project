"""Compact, captionless, transparent Manim animations for slide embedding:
Without FEC vs With FEC.

Render transparent RGBA MOV intermediates (960x360 @ 30fps), then convert
to transparent WebM (VP9 + alpha) and transparent GIF:
    manim -t --fps 30 -r 960,360 --media_dir /tmp/manim_media presentation_demo/fec_animation.py WithoutFEC WithFEC
"""

from __future__ import annotations

import numpy as np
from manim import (
    BOLD,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Circle,
    Create,
    CubicBezier,
    DashedLine,
    DashedVMobject,
    FadeIn,
    FadeOut,
    GrowFromCenter,
    Line,
    MoveAlongPath,
    RoundedRectangle,
    Scene,
    Text,
    Triangle,
    VGroup,
    VMobject,
    config,
    rate_functions,
)

# High-contrast palette that reads cleanly on BOTH light and dark slide backgrounds
NODE_FILL = "#1E293B"
NODE_STROKE = "#64748B"
CHANNEL_COLOR = "#64748B"
TEXT_PRIMARY = "#F8FAFC"

DATA_FILL = "#2563EB"
DATA_STROKE = "#60A5FA"
FEC_FILL = "#16A34A"
FEC_STROKE = "#4ADE80"
LOSS_COLOR = "#EF4444"
SUCCESS_COLOR = "#10B981"

# Compact wide strip layout (aspect ratio 8:3 -> 960x360)
FONT_FAMILY = "Noto Sans"
config.pixel_width = 960
config.pixel_height = 360
config.frame_width = 13.6
config.frame_height = 5.1
config.frame_rate = 30
config.transparent = True

CHANNEL_Y = -0.10
TX_X = -5.65
RX_X = 5.65
NODE_W = 1.55
NODE_H = 1.65
TX_PORT_X = TX_X + NODE_W / 2  # -4.875
RX_PORT_X = RX_X - NODE_W / 2  # +4.875

PKT_W = 0.54
PKT_H = 0.64
PKT_PITCH = 0.66
GROUP_EXTRA_GAP = 0.24


def make_text(text: str, **kwargs) -> Text:
    kwargs.setdefault("font", FONT_FAMILY)
    return Text(text, **kwargs)


def make_check_icon(color: str, size: float = 0.28) -> VMobject:
    pts = [
        np.array([-0.48, -0.02, 0.0]) * size,
        np.array([-0.14, -0.36, 0.0]) * size,
        np.array([0.50, 0.36, 0.0]) * size,
    ]
    check = VMobject(stroke_color=color, stroke_width=4.5)
    check.set_points_as_corners(pts)
    return check


def make_cross_icon(color: str, size: float = 0.24) -> VGroup:
    r = 0.42 * size
    a = Line([-r, -r, 0], [r, r, 0], stroke_color=color, stroke_width=4.2)
    b = Line([-r, r, 0], [r, -r, 0], stroke_color=color, stroke_width=4.2)
    return VGroup(a, b)


def make_node(label: str, x: float) -> VGroup:
    box = RoundedRectangle(
        width=NODE_W,
        height=NODE_H,
        corner_radius=0.20,
        fill_color=NODE_FILL,
        fill_opacity=1.0,
        stroke_color=NODE_STROKE,
        stroke_width=3.0,
    )
    main = make_text(label, font_size=40, weight=BOLD, color=TEXT_PRIMARY)
    main.move_to(box.get_center())
    node = VGroup(box, main)
    node.move_to([x, CHANNEL_Y, 0])
    node.set_z_index(10)
    return node


def make_status_badge(rx: VGroup, success: bool) -> VGroup:
    """Compact circular ✓ / ✕ badge placed cleanly on RX's top-right corner."""
    color = SUCCESS_COLOR if success else LOSS_COLOR
    bg = Circle(
        radius=0.30,
        fill_color=color,
        fill_opacity=1.0,
        stroke_color=TEXT_PRIMARY,
        stroke_width=2.5,
    )
    icon = make_check_icon(TEXT_PRIMARY, size=0.34) if success else make_cross_icon(TEXT_PRIMARY, size=0.30)
    icon.move_to(bg.get_center())
    badge = VGroup(bg, icon)
    badge.move_to([RX_X + NODE_W / 2 - 0.05, CHANNEL_Y + NODE_H / 2 - 0.05, 0])
    badge.set_z_index(15)
    return badge


def make_rx_pulse(rx: VGroup, color: str) -> RoundedRectangle:
    glow = RoundedRectangle(
        width=NODE_W + 0.14,
        height=NODE_H + 0.14,
        corner_radius=0.24,
        fill_opacity=0.0,
        stroke_color=color,
        stroke_width=4.0,
    ).move_to(rx.get_center())
    glow.set_z_index(11)
    return glow


def make_channel() -> VGroup:
    line = DashedLine(
        start=[TX_PORT_X + 0.12, CHANNEL_Y, 0],
        end=[RX_PORT_X - 0.26, CHANNEL_Y, 0],
        dash_length=0.16,
        dashed_ratio=0.55,
        stroke_color=CHANNEL_COLOR,
        stroke_width=2.6,
        stroke_opacity=0.75,
    )
    tip = Triangle(
        fill_color=CHANNEL_COLOR,
        fill_opacity=0.85,
        stroke_width=0,
    ).scale(0.12).rotate(-np.pi / 2)
    tip.move_to([RX_PORT_X - 0.16, CHANNEL_Y, 0])
    ch = VGroup(line, tip)
    ch.set_z_index(1)
    return ch


def make_packet(kind: str = "data") -> VGroup:
    if kind == "data":
        fill, stroke, label = DATA_FILL, DATA_STROKE, "D"
    else:
        fill, stroke, label = FEC_FILL, FEC_STROKE, "F"

    rect = RoundedRectangle(
        width=PKT_W,
        height=PKT_H,
        corner_radius=0.10,
        fill_color=fill,
        fill_opacity=1.0,
        stroke_color=stroke,
        stroke_width=2.2,
    )
    lbl = make_text(label, font_size=22, weight=BOLD, color=TEXT_PRIMARY)
    lbl.move_to(rect.get_center())
    pkt = VGroup(rect, lbl)
    pkt.set_z_index(5)
    return pkt


def make_empty_slot() -> VGroup:
    base_rect = RoundedRectangle(
        width=PKT_W,
        height=PKT_H,
        corner_radius=0.10,
        stroke_color=LOSS_COLOR,
        stroke_width=2.5,
    )
    dashed = DashedVMobject(base_rect, num_dashes=14, dashed_ratio=0.55)
    cross = make_cross_icon(LOSS_COLOR, size=0.26)
    slot = VGroup(dashed, cross)
    slot.set_z_index(4)
    return slot


def attach_port_clip_updater(mob: VMobject) -> None:
    """Fade packets smoothly as they emerge from TX and enter RX."""

    def _clip_opacity(m: VMobject) -> None:
        x = m.get_center()[0]
        left_alpha = np.clip((x - (TX_PORT_X - 0.12)) / 0.42, 0.0, 1.0)
        right_alpha = np.clip(((RX_PORT_X + 0.12) - x) / 0.42, 0.0, 1.0)
        m.set_opacity(float(min(left_alpha, right_alpha)))

    mob.add_updater(_clip_opacity)
    _clip_opacity(mob)


class WithoutFEC(Scene):
    """TX sends 10 blue packets; 1 falls on the way to RX -> RX shows red ✕."""

    def construct(self) -> None:
        tx = make_node("TX", TX_X)
        rx = make_node("RX", RX_X)
        channel = make_channel()
        self.add(channel, tx, rx)
        self.wait(0.25)

        num_packets = 10
        drop_idx = 6
        offsets = [(i - (num_packets - 1) / 2.0) * PKT_PITCH for i in range(num_packets)]

        start_center_x = TX_PORT_X - 0.50 - offsets[-1]
        mid_center_x = -0.15
        end_center_x = RX_PORT_X + 0.50 - offsets[0]

        packets = [make_packet("data") for _ in range(num_packets)]
        for pkt, off in zip(packets, offsets):
            pkt.move_to([start_center_x + off, CHANNEL_Y, 0])
            attach_port_clip_updater(pkt)
            self.add(pkt)

        train = VGroup(*packets)

        # Glide out of TX to mid-channel
        tx_box = tx[0]
        self.play(
            tx_box.animate.set_stroke(DATA_STROKE, width=3.6),
            train.animate.shift(RIGHT * (mid_center_x - start_center_x)),
            run_time=2.0,
            rate_func=rate_functions.ease_in_out_sine,
        )
        self.play(tx_box.animate.set_stroke(NODE_STROKE, width=3.0), run_time=0.2)

        # Drop one blue packet
        fallen = packets[drop_idx]
        fallen.clear_updaters()
        drop_pos = fallen.get_center().copy()

        empty_slot = make_empty_slot().move_to(drop_pos)
        loss_ring = Circle(radius=0.40, stroke_color=LOSS_COLOR, stroke_width=3.2).move_to(drop_pos)
        loss_ring.set_z_index(12)

        train.remove(fallen)
        train.add(empty_slot)

        self.play(
            FadeIn(empty_slot, run_time=0.18),
            GrowFromCenter(loss_ring, run_time=0.25),
            fallen[0].animate.set_stroke(LOSS_COLOR, width=3.2),
            run_time=0.28,
        )

        # Fall downward and dissolve cleanly inside frame
        self.play(
            fallen.animate.shift(DOWN * 2.15 + LEFT * 0.20).rotate(-0.55).set_opacity(0.0),
            FadeOut(loss_ring, scale=1.45),
            run_time=0.85,
            rate_func=rate_functions.rush_into,
        )
        self.remove(fallen)

        # Glide incomplete train into RX
        attach_port_clip_updater(empty_slot)
        self.play(
            train.animate.shift(RIGHT * (end_center_x - mid_center_x)),
            run_time=2.0,
            rate_func=rate_functions.ease_in_sine,
        )

        # RX red failure badge + outline pulse
        rx_box = rx[0]
        rx_glow = make_rx_pulse(rx, LOSS_COLOR)
        badge = make_status_badge(rx, success=False)

        self.play(
            rx_box.animate.set_stroke(LOSS_COLOR, width=3.8),
            FadeIn(rx_glow, run_time=0.18),
            GrowFromCenter(badge, run_time=0.35),
        )
        self.play(rx_glow.animate.scale(1.14).set_opacity(0.0), run_time=0.45)
        self.remove(rx_glow)
        self.wait(1.0)


class WithFEC(Scene):
    """TX sends 7 blue + 3 green packets; 1 blue falls, 1 green flies over into its spot -> RX shows green ✓."""

    def construct(self) -> None:
        tx = make_node("TX", TX_X)
        rx = make_node("RX", RX_X)
        channel = make_channel()
        self.add(channel, tx, rx)
        self.wait(0.25)

        num_fec = 3
        num_data = 7
        total_span = (num_fec + num_data - 1) * PKT_PITCH + GROUP_EXTRA_GAP
        left_start = -total_span / 2.0

        fec_offsets = [left_start + i * PKT_PITCH for i in range(num_fec)]
        data_offsets = [
            left_start + (num_fec + i) * PKT_PITCH + GROUP_EXTRA_GAP
            for i in range(num_data)
        ]
        all_offsets = fec_offsets + data_offsets

        start_center_x = TX_PORT_X - 0.50 - all_offsets[-1]
        mid_center_x = -0.15
        end_center_x = RX_PORT_X + 0.50 - all_offsets[0]

        fec_packets = [make_packet("fec") for _ in range(num_fec)]
        data_packets = [make_packet("data") for _ in range(num_data)]

        for pkt, off in zip(fec_packets, fec_offsets):
            pkt.move_to([start_center_x + off, CHANNEL_Y, 0])
            attach_port_clip_updater(pkt)
            self.add(pkt)

        for pkt, off in zip(data_packets, data_offsets):
            pkt.move_to([start_center_x + off, CHANNEL_Y, 0])
            attach_port_clip_updater(pkt)
            self.add(pkt)

        train = VGroup(*fec_packets, *data_packets)

        # Glide out of TX to mid-channel
        tx_box = tx[0]
        self.play(
            tx_box.animate.set_stroke(DATA_STROKE, width=3.6),
            train.animate.shift(RIGHT * (mid_center_x - start_center_x)),
            run_time=2.0,
            rate_func=rate_functions.ease_in_out_sine,
        )
        self.play(tx_box.animate.set_stroke(NODE_STROKE, width=3.0), run_time=0.2)

        # Drop middle blue packet (index 3 of 7)
        drop_data_idx = 3
        fallen = data_packets[drop_data_idx]
        fallen.clear_updaters()
        drop_pos = fallen.get_center().copy()

        empty_slot = make_empty_slot().move_to(drop_pos)
        loss_ring = Circle(radius=0.40, stroke_color=LOSS_COLOR, stroke_width=3.2).move_to(drop_pos)
        loss_ring.set_z_index(12)

        train.remove(fallen)
        train.add(empty_slot)

        self.play(
            FadeIn(empty_slot, run_time=0.18),
            GrowFromCenter(loss_ring, run_time=0.25),
            fallen[0].animate.set_stroke(LOSS_COLOR, width=3.2),
            run_time=0.28,
        )

        self.play(
            fallen.animate.shift(DOWN * 2.15 + LEFT * 0.20).rotate(-0.55).set_opacity(0.0),
            FadeOut(loss_ring, scale=1.45),
            run_time=0.85,
            rate_func=rate_functions.rush_into,
        )
        self.remove(fallen)

        # Green FEC packet arcs over and takes the fallen blue packet's spot
        hero_fec = fec_packets[-1]
        hero_fec.set_z_index(8)
        hero_start = hero_fec.get_center().copy()
        hero_end = drop_pos.copy()

        arc_ctrl_h = 2.05
        ctrl1 = hero_start + UP * arc_ctrl_h + RIGHT * 0.50
        ctrl2 = hero_end + UP * arc_ctrl_h + LEFT * 0.50
        flight_path = CubicBezier(hero_start, ctrl1, ctrl2, hero_end)
        dashed_trail = DashedVMobject(
            CubicBezier(
                hero_start,
                ctrl1,
                ctrl2,
                hero_end,
                stroke_color=FEC_FILL,
                stroke_width=2.6,
                stroke_opacity=0.80,
            ),
            num_dashes=20,
            dashed_ratio=0.55,
        ).set_z_index(3)

        hero_fec[0].set_stroke(FEC_STROKE, width=3.4)
        self.play(hero_fec.animate.scale(1.13), run_time=0.22)
        self.play(hero_fec.animate.scale(1 / 1.13), run_time=0.16)

        self.play(
            MoveAlongPath(hero_fec, flight_path, rate_func=rate_functions.ease_in_out_cubic),
            Create(dashed_trail, rate_func=rate_functions.ease_in_out_cubic),
            run_time=1.20,
        )

        # Snap-in ring & remove empty slot
        snap_ring = Circle(radius=0.42, stroke_color=SUCCESS_COLOR, stroke_width=3.2)
        snap_ring.move_to(hero_end).set_z_index(12)
        train.remove(empty_slot)

        self.play(
            FadeOut(empty_slot, run_time=0.14),
            FadeOut(dashed_trail, run_time=0.32),
            GrowFromCenter(snap_ring, run_time=0.22),
            run_time=0.32,
        )
        self.play(
            FadeOut(snap_ring, scale=1.45),
            hero_fec[0].animate.set_stroke(FEC_STROKE, width=2.2),
            run_time=0.30,
        )
        self.wait(0.20)

        # Glide repaired stream into RX
        self.play(
            train.animate.shift(RIGHT * (end_center_x - mid_center_x)),
            run_time=2.0,
            rate_func=rate_functions.ease_in_sine,
        )

        # RX green success badge + outline pulse
        rx_box = rx[0]
        rx_glow = make_rx_pulse(rx, SUCCESS_COLOR)
        badge = make_status_badge(rx, success=True)

        self.play(
            rx_box.animate.set_stroke(SUCCESS_COLOR, width=3.8),
            FadeIn(rx_glow, run_time=0.18),
            GrowFromCenter(badge, run_time=0.35),
        )
        self.play(rx_glow.animate.scale(1.14).set_opacity(0.0), run_time=0.45)
        self.remove(rx_glow)
        self.wait(1.0)
