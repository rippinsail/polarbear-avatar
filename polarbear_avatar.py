#!/usr/bin/env python3
"""
Polarbear-Avatar Video-Anonymisierer (100 % lokal & offline!)
Überträgt Kopfbewegung (3D-Pose mit 2.5D-Parallax + Neigung) und feine
Gesichtsmimik (Sprechen/Lip-Sync, asymmetrisches Lächeln & Stirnrunzeln,
Blinzeln, Lach-Augen/Squint, Blickrichtung, Augenbrauen, Kussmund, Wangen)
aus einem Video auf einen stilisierten 2D-Vektor-Polarbear.

Verwendung:
  python polarbear_avatar.py input.mp4 output_polarbear.mp4
  python polarbear_avatar.py --preview polarbear_preview.png
"""

import argparse
import math
import os
import subprocess
import sys
import tempfile
from PIL import Image, ImageDraw


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(t):
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def quad_bezier(p0, p1, p2, steps=16):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        x = u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0]
        y = u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1]
        pts.append((x, y))
    return pts


def cubic_bezier(p0, p1, p2, p3, steps=20):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        x = (u**3) * p0[0] + 3 * (u**2) * t * p1[0] + 3 * u * (t**2) * p2[0] + (t**3) * p3[0]
        y = (u**3) * p0[1] + 3 * (u**2) * t * p1[1] + 3 * u * (t**2) * p2[1] + (t**3) * p3[1]
        pts.append((x, y))
    return pts


def draw_thick_curve(d, pts, fill, width):
    """Zeichnet eine glatte Kurve mit abgerundeten Enden."""
    w = max(2, int(round(width)))
    if len(pts) >= 2:
        d.line(pts, fill=fill, width=w, joint="curve")
    r = w * 0.48
    if pts:
        for px, py in (pts[0], pts[-1]):
            d.ellipse([px - r, py - r, px + r, py + r], fill=fill)


def draw_rounded_rect(d, box, radius, fill=None, outline=None, width=1):
    x0, y0, x1, y1 = box
    r = min(radius, (x1 - x0) / 2, (y1 - y0) / 2)
    if fill is not None:
        d.rectangle([x0 + r, y0, x1 - r, y1], fill=fill)
        d.rectangle([x0, y0 + r, x1, y1 - r], fill=fill)
        d.pieslice([x0, y0, x0 + 2 * r, y0 + 2 * r], 180, 270, fill=fill)
        d.pieslice([x1 - 2 * r, y0, x1, y0 + 2 * r], 270, 360, fill=fill)
        d.pieslice([x0, y1 - 2 * r, x0 + 2 * r, y1], 90, 180, fill=fill)
        d.pieslice([x1 - 2 * r, y1 - 2 * r, x1, y1], 0, 90, fill=fill)
    if outline is not None:
        d.arc([x0, y0, x0 + 2 * r, y0 + 2 * r], 180, 270, fill=outline, width=width)
        d.arc([x1 - 2 * r, y0, x1, y0 + 2 * r], 270, 360, fill=outline, width=width)
        d.arc([x0, y1 - 2 * r, x0 + 2 * r, y1], 90, 180, fill=outline, width=width)
        d.arc([x1 - 2 * r, y1 - 2 * r, x1, y1], 0, 90, fill=outline, width=width)
        d.line([(x0 + r, y0), (x1 - r, y0)], fill=outline, width=width)
        d.line([(x0 + r, y1), (x1 - r, y1)], fill=outline, width=width)
        d.line([(x0, y0 + r), (x0, y1 - r)], fill=outline, width=width)
        d.line([(x1, y0 + r), (x1, y1 - r)], fill=outline, width=width)


def render_polar_bear(size, expr):
    """
    Rendert einen hochaufgelösten, weich kantengeglätteten 2D-Polarbear-Kopf
    als RGBA-PIL-Image.

    Alle *_l / *_r Keys sind bereits in BILD-Koordinaten (l = links im Bild,
    r = rechts im Bild), sodass die Mimik 1:1 dem Video folgt.
    """
    out_sz = int(max(32, round(size)))
    # Bis zu 2x Supersampling, gedeckelt auf 960 px Arbeits-Canvas (scharf + sehr schnell bei 4K!)
    W = min(max(128, out_sz * 2), 960)
    H = W
    cx, cy = W * 0.5, H * 0.52
    R = W * 0.36

    yaw = clamp(expr.get("yaw", 0.0), -1.0, 1.0)
    pitch = clamp(expr.get("pitch", 0.0), -1.0, 1.0)

    # Mund & Mimik (mit Abwärtskompatibilität für einfache Preview-Dicts)
    mouth_open = clamp(expr.get("mouth_open", expr.get("jaw_open", 0.0)), 0.0, 1.0)
    smile_avg_default = expr.get("smile", 0.20)
    smile_l = clamp(expr.get("smile_l", smile_avg_default), 0.0, 1.0)
    smile_r = clamp(expr.get("smile_r", smile_avg_default), 0.0, 1.0)
    smile = 0.5 * (smile_l + smile_r)
    frown_default = expr.get("frown", 0.0)
    frown_l = clamp(expr.get("frown_l", frown_default), 0.0, 1.0)
    frown_r = clamp(expr.get("frown_r", frown_default), 0.0, 1.0)
    frown = 0.5 * (frown_l + frown_r)
    pucker = clamp(expr.get("pucker", 0.0), 0.0, 1.0)
    mouth_shift = clamp(expr.get("mouth_shift", 0.0), -1.0, 1.0)
    teeth_show = clamp(expr.get("teeth_show", 0.0), 0.0, 1.0)

    # Augen (Bild-links / Bild-rechts)
    blink_l = clamp(expr.get("blink_l", 0.0), 0.0, 1.0)
    blink_r = clamp(expr.get("blink_r", 0.0), 0.0, 1.0)
    squint_l = clamp(expr.get("squint_l", 0.0), 0.0, 1.0)
    squint_r = clamp(expr.get("squint_r", 0.0), 0.0, 1.0)
    wide_l = clamp(expr.get("wide_l", 0.0), 0.0, 1.0)
    wide_r = clamp(expr.get("wide_r", 0.0), 0.0, 1.0)
    look_x = clamp(expr.get("look_x", 0.0), -1.0, 1.0)
    look_y = clamp(expr.get("look_y", 0.0), -1.0, 1.0)

    # Augenbrauen (innen + links/rechts außen + Runzeln)
    brow_up_default = expr.get("brow_up", 0.0)
    brow_down_default = expr.get("brow_down", 0.0)
    brow_inner_up = clamp(expr.get("brow_inner_up", brow_up_default), 0.0, 1.0)
    brow_outer_l = clamp(expr.get("brow_outer_l", brow_up_default), 0.0, 1.0)
    brow_outer_r = clamp(expr.get("brow_outer_r", brow_up_default), 0.0, 1.0)
    brow_down_l = clamp(expr.get("brow_down_l", brow_down_default), 0.0, 1.0)
    brow_down_r = clamp(expr.get("brow_down_r", brow_down_default), 0.0, 1.0)

    # Wangen & Nase
    cheek_puff = clamp(expr.get("cheek_puff", 0.0), 0.0, 1.0)
    nose_sneer = clamp(expr.get("nose_sneer", 0.0), 0.0, 1.0)
    goggles = expr.get("goggles", "none")

    # 2.5D-Parallax-Versatz für Gesichtszüge, Schnauze & Ohren
    fx = yaw * R * 0.28
    fy = pitch * R * 0.19
    ear_shift_x = -yaw * R * 0.15
    ear_shift_y = -pitch * R * 0.09
    ear_perk = (brow_inner_up * 0.5 + 0.25 * (brow_outer_l + brow_outer_r) + 0.3 * max(wide_l, wide_r)
                - 0.4 * max(brow_down_l, brow_down_r) - 0.3 * frown)

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")

    # Farben (warmer, freundlicher Bilderbuch-Polarbear)
    FUR_OUTLINE = (158, 173, 189, 255)
    FUR_SHADOW = (222, 231, 240, 255)
    FUR_MAIN = (247, 250, 253, 255)
    FUR_HIGHLIGHT = (255, 255, 255, 255)
    EAR_INNER = (222, 184, 192, 255)
    MUZZLE_COL = (255, 255, 255, 255)
    MUZZLE_EDGE = (206, 217, 230, 255)
    NOSE_COL = (34, 42, 54, 255)
    EYE_SCLERA = (255, 255, 255, 250)
    EYE_RIM = (150, 165, 182, 220)
    EYE_COL = (26, 33, 44, 255)
    MOUTH_DARK = (96, 38, 52, 255)
    TEETH_COL = (252, 253, 255, 255)
    TONGUE_COL = (236, 114, 134, 255)
    BROW_COL = (126, 142, 160, 255)

    lw = max(2, int(round(R * 0.032)))

    # 1. OHREN (hinter dem Kopf, 2.5D-versetzt + reagieren sanft auf Mimik!)
    for side in (-1, 1):
        # Näheres Ohr minimal größer, ferneres kleiner (3D-Tiefenwirkung)
        ear_scale = 1.0 + 0.10 * (-side * yaw)
        ex = cx + side * R * 0.72 + ear_shift_x
        ey = cy - R * 0.67 + ear_shift_y - ear_perk * R * 0.055
        er = R * 0.28 * ear_scale
        d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=FUR_MAIN, outline=FUR_OUTLINE, width=lw)
        ir = er * 0.56
        d.ellipse([ex - ir + side * er * 0.05, ey - ir + er * 0.08,
                   ex + ir + side * er * 0.05, ey + ir + er * 0.08], fill=EAR_INNER)

    # 2. KOPF-GRUNDFORM (leicht rundlich-fluffig; weitet sich minimal bei aufgepusteten Wangen)
    puff_w = cheek_puff * R * 0.08
    jaw_stretch = mouth_open * R * 0.055
    d.ellipse([cx - R * 1.03 - puff_w, cy - R * 0.94,
               cx + R * 1.03 + puff_w, cy + R * 1.00 + jaw_stretch],
              fill=FUR_SHADOW, outline=FUR_OUTLINE, width=lw)
    d.ellipse([cx - R * 0.99 - puff_w, cy - R * 0.94,
               cx + R * 0.99 + puff_w, cy + R * 0.92 + jaw_stretch * 0.9],
              fill=FUR_MAIN)
    # Weicher Glanz oben an der Stirn
    d.ellipse([cx - R * 0.58 + fx * 0.3, cy - R * 0.84 + fy * 0.3,
               cx + R * 0.58 + fx * 0.3, cy - R * 0.28 + fy * 0.3], fill=FUR_HIGHLIGHT)

    # 3. ROSIGE WINTER-WANGEN (reagieren individuell links/rechts auf Lächeln, Squint & Puff!)
    for side, sm_s, sq_s in ((-1, smile_l, squint_l), (1, smile_r, squint_r)):
        foreshort = 1.0 - 0.22 * max(0.0, side * yaw)
        ch_alpha = int(lerp(52, 155, clamp(sm_s * 0.85 + sq_s * 0.35 + cheek_puff * 0.3, 0.0, 1.0)))
        chx = cx + fx + side * R * 0.58 * foreshort
        chy = cy + fy + R * 0.21 - sm_s * R * 0.06 - sq_s * R * 0.03
        chrx = R * (0.20 + cheek_puff * 0.05 + sm_s * 0.025) * foreshort
        chry = R * (0.13 + cheek_puff * 0.03 + sm_s * 0.02)
        d.ellipse([chx - chrx, chy - chry, chx + chrx, chy + chry],
                  fill=(246, 150, 166, ch_alpha))

    # 4. SCHNAUZEN-POLSTER (ragt in 2.5D leicht nach vorn!)
    mx = cx + fx * 1.28 + mouth_shift * R * 0.05
    my = cy + fy * 1.18 + R * 0.24 - nose_sneer * R * 0.025
    mrx = R * (0.44 + smile * 0.03 - pucker * 0.05) * (1.0 - abs(yaw) * 0.08)
    mry = R * (0.34 + mouth_open * 0.08 - nose_sneer * 0.02)
    d.ellipse([mx - mrx, my - mry, mx + mrx, my + mry],
              fill=MUZZLE_COL, outline=MUZZLE_EDGE, width=max(2, lw - 1))

    # 5. MUND (vollständig kontinuierlich, asymmetrisch, lippensynchron!)
    mouth_cx = mx + mouth_shift * R * 0.08
    mouth_y = my + R * 0.11
    lw_m = max(2, int(round(R * 0.031)))

    # Mundbreite links/rechts individuell (Lächeln weitet, Pucker verengt)
    w_base = R * 0.23
    w_l = w_base * lerp(1.0, 1.48, smile_l) * lerp(1.0, 0.44, pucker) * (1.0 - 0.18 * max(0.0, -yaw))
    w_r = w_base * lerp(1.0, 1.48, smile_r) * lerp(1.0, 0.44, pucker) * (1.0 - 0.18 * max(0.0, yaw))

    # Mundwinkel-Höhe links/rechts individuell (Lächeln hoch, Frown runter!)
    lift_l = (smile_l * 0.13 - frown_l * 0.095 - pucker * 0.02) * R
    lift_r = (smile_r * 0.13 - frown_r * 0.095 - pucker * 0.02) * R

    lx, ly = mouth_cx - w_l, mouth_y - lift_l
    rx, ry = mouth_cx + w_r, mouth_y - lift_r

    if mouth_open > 0.06:
        # Kontinuierlich geöffneter Mund (Reden / Lachen / Grinsen / O-Mund)
        open_amt = clamp((mouth_open - 0.06) / 0.94, 0.0, 1.0)
        mouth_h = R * lerp(0.055, 0.34, open_amt) * lerp(1.0, 0.85, pucker)

        # Oberlippe folgt sanft dem Lächeln/Pucker statt gerader Balken
        upper_mid_y = mouth_y - R * (0.03 + 0.03 * smile - 0.025 * pucker)
        upper_pts = quad_bezier((lx, ly), (mouth_cx, upper_mid_y - mouth_h * 0.12), (rx, ry), steps=18)

        # Unterlippe öffnet sich weich nach unten (etwas runder bei Pucker, breiter bei Lachen)
        lower_mid_y = mouth_y + mouth_h * (1.12 + 0.15 * pucker)
        c_spread = lerp(0.55, 0.30, pucker)
        lower_pts = cubic_bezier(
            (rx, ry),
            (mouth_cx + w_r * c_spread, lower_mid_y),
            (mouth_cx - w_l * c_spread, lower_mid_y),
            (lx, ly),
            steps=22,
        )

        actual_top_y = upper_pts[len(upper_pts) // 2][1]
        actual_bot_y = lower_pts[len(lower_pts) // 2][1]
        actual_h = max(1.0, actual_bot_y - actual_top_y)

        # Mund-Inneres (inkl. Zähne & Zunge) exakt in die Mund-Kontur clippen!
        poly = upper_pts + lower_pts[1:]
        xs_m = [p[0] for p in poly]
        ys_m = [p[1] for p in poly]
        pad_m = int(math.ceil(lw_m * 2))
        mx0 = max(0, int(math.floor(min(xs_m))) - pad_m)
        my0 = max(0, int(math.floor(min(ys_m))) - pad_m)
        mx1 = min(W, int(math.ceil(max(xs_m))) + pad_m)
        my1 = min(H, int(math.ceil(max(ys_m))) + pad_m)

        if mx1 > mx0 and my1 > my0:
            mw_box, mh_box = mx1 - mx0, my1 - my0
            poly_loc = [(px - mx0, py - my0) for px, py in poly]
            mask = Image.new("L", (mw_box, mh_box), 0)
            ImageDraw.Draw(mask).polygon(poly_loc, fill=255)

            mouth_layer = Image.new("RGBA", (mw_box, mh_box), (0, 0, 0, 0))
            dm = ImageDraw.Draw(mouth_layer, "RGBA")
            dm.rectangle([0, 0, mw_box, mh_box], fill=MOUTH_DARK)

            # Obere Zähnchen-Leiste bei breitem Lächeln / Zähnezeigen
            if (teeth_show > 0.20 or smile > 0.42) and pucker < 0.45 and open_amt > 0.10:
                t_depth = min(actual_h * 0.34, R * 0.08 * clamp(max(teeth_show, smile), 0.3, 1.0))
                t_y0 = actual_top_y - my0 - R * 0.04
                t_y1 = actual_top_y - my0 + t_depth
                dm.rounded_rectangle(
                    [mouth_cx - w_l * 0.85 - mx0, t_y0, mouth_cx + w_r * 0.85 - mx0, t_y1],
                    radius=max(2, int(t_depth * 0.45)),
                    fill=TEETH_COL,
                )

            # Süße rosa Zunge sauber unten im Mundraum
            if open_amt > 0.18:
                tongue_strength = clamp((open_amt - 0.18) / 0.65, 0.0, 1.0)
                tw = min(w_l, w_r) * lerp(0.58, 0.72, tongue_strength)
                th = actual_h * lerp(0.45, 0.62, tongue_strength)
                ty_c = actual_bot_y - my0 + th * 0.15
                dm.ellipse(
                    [mouth_cx - tw - mx0, ty_c - th, mouth_cx + tw - mx0, ty_c + th * 0.7],
                    fill=TONGUE_COL,
                )

            img.paste(mouth_layer, (mx0, my0), mask)

        # Kontur sauber nachziehen
        draw_thick_curve(d, upper_pts, NOSE_COL, lw_m * 0.95)
        draw_thick_curve(d, lower_pts, NOSE_COL, lw_m * 0.95)
        philtrum_end_y = actual_top_y
    elif pucker > 0.42:
        # Süßer kleiner geschlossener Kuss-/Schnute-Mund ("o"/"3")
        prx = R * lerp(0.11, 0.07, pucker)
        pry = R * lerp(0.055, 0.075, pucker)
        d.ellipse([mouth_cx - prx, mouth_y - pry, mouth_cx + prx, mouth_y + pry],
                  fill=MOUTH_DARK, outline=NOSE_COL, width=lw_m)
        philtrum_end_y = mouth_y - pry
    else:
        # Geschlossener Bären-Mund: kontinuierlicher Morph zwischen Bären-W, Lächeln, Grinsen & Frown!
        w_dip_strength = clamp(1.0 - max(smile * 1.4, frown * 1.4), 0.0, 1.0)
        mid_y = mouth_y - w_dip_strength * R * 0.045 + (smile * 0.04 - frown * 0.06) * R
        ctrl_dip = R * (0.075 * w_dip_strength + 0.06 * smile - 0.05 * frown)

        left_curve = quad_bezier(
            (lx, ly),
            (lerp(lx, mouth_cx, 0.55), mouth_y + ctrl_dip),
            (mouth_cx, mid_y),
            steps=14,
        )
        right_curve = quad_bezier(
            (mouth_cx, mid_y),
            (lerp(mouth_cx, rx, 0.45), mouth_y + ctrl_dip),
            (rx, ry),
            steps=14,
        )
        draw_thick_curve(d, left_curve + right_curve[1:], NOSE_COL, lw_m)
        philtrum_end_y = mid_y

    # Kurzer Nasen-Mund-Strich (Philtrum — endet exakt an der Oberlippe!)
    nose_y = my - R * 0.14 - nose_sneer * R * 0.035
    if philtrum_end_y > nose_y + R * 0.06:
        d.line([(mx, nose_y + R * 0.07), (mouth_cx, philtrum_end_y)],
               fill=NOSE_COL, width=max(2, int(round(R * 0.025))))

    # 6. GLÄNZENDE POLARBEAR-NASE (zuckt leicht bei Nose-Sneer!)
    nrx = R * (0.18 + nose_sneer * 0.015) * (1.0 - abs(yaw) * 0.08)
    nry = R * (0.125 - nose_sneer * 0.015)
    d.ellipse([mx - nrx, nose_y - nry, mx + nrx, nose_y + nry], fill=NOSE_COL)
    # Kleiner Glanzpunkt auf der Nase
    d.ellipse([mx - nrx * 0.45, nose_y - nry * 0.55, mx + nrx * 0.12, nose_y - nry * 0.08],
              fill=(132, 146, 164, 210))

    # 7. AUGEN (1:1 Blinzeln, Duchenne-Squint, Wide-Eyes & deutlich lesbare Blickrichtung!)
    eye_y = cy + fy - R * 0.14
    eye_sep = R * 0.40 * (1.0 - abs(yaw) * 0.10)
    eye_r_base = R * 0.145

    eye_params = (
        (-1, blink_l, squint_l, wide_l, smile_l),
        (1, blink_r, squint_r, wide_r, smile_r),
    )
    for side, blink, squint, wide, sm_s in eye_params:
        # 2.5D-Verkürzung des ferneren Auges
        foreshort = 1.0 - 0.24 * max(0.0, side * yaw)
        ex = cx + fx + side * eye_sep * (1.0 - 0.06 * side * yaw)
        ey = eye_y - squint * R * 0.015
        er_x = eye_r_base * foreshort * (1.0 + wide * 0.12)
        er_y = eye_r_base * (1.0 + wide * 0.18)

        if blink > 0.56:
            # Geschlossenes Auge (weicher Bogen: fröhlich nach oben bei Lächeln/Squint, sonst entspannt)
            bw = er_x * 1.15
            happy_eye = (sm_s > 0.30) or (squint > 0.45)
            if happy_eye:
                arc_pts = quad_bezier(
                    (ex - bw, ey + er_y * 0.18),
                    (ex, ey - er_y * 0.65),
                    (ex + bw, ey + er_y * 0.18),
                    steps=16,
                )
            else:
                arc_pts = quad_bezier(
                    (ex - bw, ey - er_y * 0.10),
                    (ex, ey + er_y * 0.48),
                    (ex + bw, ey - er_y * 0.10),
                    steps=16,
                )
            draw_thick_curve(d, arc_pts, EYE_COL, max(3, R * 0.042))
        else:
            # Offenes Auge mit feiner weißer Sklera + großer beweglicher Knopf-Iris!
            # Oberlid senkt sich mit blink, Unterlid hebt sich mit squint!
            top_drop = blink * 0.72
            bot_lift = squint * 0.36
            open_top = er_y * (1.0 - top_drop)
            open_bot = er_y * (1.0 - bot_lift)
            open_mid_y = ey + (top_drop - bot_lift) * er_y * 0.35
            half_h = max(er_y * 0.24, 0.5 * (open_top + open_bot))

            # Weiße Sklera-Oval mit zartem Rand
            d.ellipse(
                [ex - er_x * 1.08, open_mid_y - half_h * 1.04,
                 ex + er_x * 1.08, open_mid_y + half_h * 1.04],
                fill=EYE_SCLERA, outline=EYE_RIM, width=max(1, int(round(R * 0.016))),
            )

            # Bewegliche dunkle Iris/Pupille (deutlich erkennbare Blickrichtung!)
            iris_rx = er_x * 0.74
            iris_ry = min(half_h * 0.94, er_y * 0.78)
            max_dx = max(0.0, er_x * 1.02 - iris_rx)
            max_dy = max(0.0, half_h * 0.98 - iris_ry)
            px = ex + look_x * max_dx * 1.15
            py = open_mid_y + look_y * max_dy * 1.15
            # Iris sauber innerhalb der Sklera halten
            px = clamp(px, ex - max_dx, ex + max_dx)
            py = clamp(py, open_mid_y - max_dy, open_mid_y + max_dy)

            d.ellipse([px - iris_rx, py - iris_ry, px + iris_rx, py + iris_ry], fill=EYE_COL)

            # Doppelter Lichtreflex (macht das Auge lebendig!)
            hl1 = min(iris_rx, iris_ry) * 0.42
            d.ellipse([px - iris_rx * 0.38 - hl1 * 0.5, py - iris_ry * 0.36 - hl1 * 0.5,
                       px - iris_rx * 0.38 + hl1 * 0.5, py - iris_ry * 0.36 + hl1 * 0.5],
                      fill=(255, 255, 255, 250))
            hl2 = hl1 * 0.48
            d.ellipse([px + iris_rx * 0.30 - hl2 * 0.5, py + iris_ry * 0.28 - hl2 * 0.5,
                       px + iris_rx * 0.30 + hl2 * 0.5, py + iris_ry * 0.28 + hl2 * 0.5],
                      fill=(255, 255, 255, 210))

            # Bei merklichem Squint/Lachen: weiches Wangen-Unterlid (Fellfarbe) von unten einschneiden
            if squint > 0.22:
                lid_y = open_mid_y + half_h * lerp(1.05, 0.58, clamp((squint - 0.22) / 0.78, 0.0, 1.0))
                lid_arc = quad_bezier(
                    (ex - er_x * 1.15, open_mid_y + half_h * 0.85),
                    (ex, lid_y - er_y * 0.25),
                    (ex + er_x * 1.15, open_mid_y + half_h * 0.85),
                    steps=12,
                )
                lid_poly = lid_arc + [
                    (ex + er_x * 1.2, open_mid_y + half_h * 1.35),
                    (ex - er_x * 1.2, open_mid_y + half_h * 1.35),
                ]
                d.polygon(lid_poly, fill=FUR_MAIN)
                draw_thick_curve(d, lid_arc, EYE_RIM, max(2, R * 0.018))

            # Oberlid-Akzent bei halbem Blinzeln
            if blink > 0.20:
                top_arc = quad_bezier(
                    (ex - er_x * 1.06, open_mid_y - half_h * 0.2),
                    (ex, open_mid_y - half_h * 1.15),
                    (ex + er_x * 1.06, open_mid_y - half_h * 0.2),
                    steps=12,
                )
                draw_thick_curve(d, top_arc, EYE_COL, max(2, R * 0.028))

    # 8. AUGENBRAUEN (unabhängig links/rechts, inneres Heben, äußeres Heben & Stirnrunzeln!)
    brow_y_base = eye_y - R * 0.26
    brow_specs = (
        (-1, brow_outer_l, brow_down_l),
        (1, brow_outer_r, brow_down_r),
    )
    for side, b_out, b_dn in brow_specs:
        foreshort = 1.0 - 0.22 * max(0.0, side * yaw)
        bx = cx + fx + side * eye_sep * (1.0 - 0.06 * side * yaw)
        bw = R * 0.19 * foreshort

        # Innen-Ende (zur Nasenwurzel) vs. Außen-Ende
        inner_x = bx - side * bw
        outer_x = bx + side * bw
        mid_x = bx

        inner_y = brow_y_base - brow_inner_up * R * 0.15 + b_dn * R * 0.11
        outer_y = brow_y_base - b_out * R * 0.14 + b_dn * R * 0.04 + R * 0.02
        mid_y = 0.5 * (inner_y + outer_y) - R * 0.055 - max(brow_inner_up, b_out) * R * 0.03

        brow_pts = quad_bezier((inner_x, inner_y), (mid_x, mid_y), (outer_x, outer_y), steps=14)
        draw_thick_curve(d, brow_pts, BROW_COL, max(3, R * 0.048))

    # 9. OPTIONALE SKIBRILLE (oben auf der Stirn oder auf den Augen!)
    if goggles in ("forehead", "eyes"):
        gy = (cy + fy - R * 0.72) if goggles == "forehead" else (eye_y + R * 0.02)
        gw = R * (0.68 if goggles == "forehead" else 0.80)
        gh = R * (0.20 if goggles == "forehead" else 0.28)
        d.line([(cx - R * 0.96, gy), (cx + R * 0.96, gy)],
               fill=(38, 92, 168, 255), width=max(4, int(R * 0.09)))
        draw_rounded_rect(d, [cx + fx * 0.8 - gw, gy - gh, cx + fx * 0.8 + gw, gy + gh],
                          radius=int(gh * 0.72), fill=(30, 41, 59, 255),
                          outline=(226, 232, 240, 255), width=max(2, lw))
        pad = R * 0.055
        draw_rounded_rect(d, [cx + fx * 0.8 - gw + pad, gy - gh + pad,
                              cx + fx * 0.8 + gw - pad, gy + gh - pad],
                          radius=int((gh - pad) * 0.65), fill=(56, 189, 248, 235))
        gx0 = cx + fx * 0.8 - gw * 0.55
        d.polygon([
            (gx0, gy - gh + pad * 1.2), (gx0 + gw * 0.32, gy - gh + pad * 1.2),
            (gx0 + gw * 0.12, gy + gh - pad * 1.2), (gx0 - gw * 0.20, gy + gh - pad * 1.2),
        ], fill=(255, 255, 255, 110))

    if W != out_sz:
        return img.resize((out_sz, out_sz), Image.LANCZOS)
    return img


def make_preview_sheet(out_path, goggles="none"):
    samples = [
        ("Neutral & Blick rechts", {"smile": 0.15, "look_x": 0.75, "goggles": goggles}),
        ("Redet & schaut hoch", {"smile": 0.30, "mouth_open": 0.52, "brow_inner_up": 0.45,
                                 "brow_outer_r": 0.70, "yaw": -0.30, "look_y": -0.45, "goggles": goggles}),
        ("Lacht herzlich! (Duchenne)", {"smile": 0.95, "mouth_open": 0.72, "teeth_show": 0.85,
                                        "squint_l": 0.85, "squint_r": 0.85, "blink_l": 0.75,
                                        "blink_r": 0.75, "goggles": goggles}),
        ("Staunt / Ooo-Mund", {"smile": 0.05, "mouth_open": 0.55, "pucker": 0.82,
                               "brow_inner_up": 0.95, "brow_outer_l": 0.9, "brow_outer_r": 0.9,
                               "wide_l": 0.8, "wide_r": 0.8, "goggles": goggles}),
        ("Freches Zwinkern & Smirk", {"smile_l": 0.10, "smile_r": 0.88, "blink_r": 0.85,
                                      "brow_outer_l": 0.75, "yaw": 0.35, "goggles": goggles}),
        ("Skeptisch / Nachdenklich", {"smile": 0.0, "frown": 0.78, "brow_down_l": 0.85,
                                      "brow_outer_r": 0.65, "look_x": -0.7, "mouth_shift": -0.45,
                                      "goggles": goggles}),
    ]
    sheet = Image.new("RGB", (1050, 740), (226, 238, 248))
    draw = ImageDraw.Draw(sheet)
    for idx, (title, expr) in enumerate(samples):
        col, row = idx % 3, idx // 3
        x0, y0 = 25 + col * 340, 20 + row * 355
        draw_rounded_rect(draw, [x0, y0, x0 + 320, y0 + 335], radius=16,
                          fill=(248, 250, 252), outline=(180, 198, 218), width=2)
        bear = render_polar_bear(280, expr)
        if idx == 4:
            bear = bear.rotate(10, resample=Image.BICUBIC, expand=False)
        sheet.paste(bear, (x0 + 20, y0 + 15), bear)
        draw.text((x0 + 24, y0 + 305), title, fill=(15, 39, 68))
    sheet.save(out_path, quality=92)
    print(f"Vorschau gespeichert: {out_path}")


def _extract_face_record(lm, bs, mat, width, height, scale):
    """Extrahiert 3D-Pose, Position und alle Mimik-Kanäle in Bildkoordinaten."""
    import numpy as np

    xs = [p.x * width for p in lm]
    ys = [p.y * height for p in lm]
    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    fw = max(xs) - min(xs)
    fh = max(ys) - min(ys)
    sz = max(fw, fh) * scale

    # Exakte 3D-Kopfrotation aus MediaPipe-Transformationsmatrix (Fallback: Landmarks)
    dx_eye = (lm[263].x - lm[33].x) * width
    dy_eye = (lm[263].y - lm[33].y) * height
    roll_deg = -math.degrees(math.atan2(dy_eye, dx_eye))

    if mat is not None:
        M = np.array(mat.data, dtype=np.float64).reshape(4, 4)
        R = M[:3, :3]
        yaw_deg = math.degrees(math.atan2(R[0, 2], R[2, 2]))
        pitch_deg = math.degrees(math.asin(clamp(-R[1, 2], -1.0, 1.0)))
        roll_mat = math.degrees(math.atan2(R[1, 0], R[1, 1]))
        # Roll sanft kombinieren (Matrix ist stabil bei starkem Yaw)
        roll_deg = 0.65 * roll_mat + 0.35 * roll_deg
        yaw = clamp(yaw_deg / 45.0, -1.0, 1.0)
        pitch = clamp(pitch_deg / 28.0, -1.0, 1.0)
    else:
        nose_x = lm[1].x * width
        nose_y = lm[1].y * height
        yaw = clamp((nose_x - cx) / max(1.0, fw * 0.32), -1.0, 1.0)
        pitch = clamp((nose_y - cy) / max(1.0, fh * 0.32), -1.0, 1.0)

    # Lippenabstand direkt aus inneren Lippen-Landmarks (13 = Oberlippe innen, 14 = Unterlippe innen)
    lip_gap = math.hypot((lm[14].x - lm[13].x) * width, (lm[14].y - lm[13].y) * height) / max(1.0, fh)
    lip_open = clamp((lip_gap - 0.014) / 0.105, 0.0, 1.0)

    jaw_raw = bs.get("jawOpen", 0.0)
    low_down = 0.5 * (bs.get("mouthLowerDownLeft", 0.0) + bs.get("mouthLowerDownRight", 0.0))
    up_up = 0.5 * (bs.get("mouthUpperUpLeft", 0.0) + bs.get("mouthUpperUpRight", 0.0))
    # Fused mouth_open: kombiniert Kieferöffnung, echten Lippenabstand & Lippen-Öffnen beim Reden/Grinsen
    mouth_open_raw = max(
        clamp(jaw_raw * 1.75, 0.0, 1.0),
        lip_open,
        clamp(low_down * 0.42 + up_up * 0.30, 0.0, 0.72),
    )
    mouth_open = clamp(mouth_open_raw ** 0.85, 0.0, 1.0) if mouth_open_raw > 0.02 else 0.0
    teeth_show = clamp(low_down * 0.8 + up_up * 0.6, 0.0, 1.0)

    # WICHTIG: MediaPipe "Right" = anatomisch rechts = BILD-LINKS (*_l);
    #          MediaPipe "Left"  = anatomisch links  = BILD-RECHTS (*_r)!
    smile_l = clamp(bs.get("mouthSmileRight", 0.0) * 1.25 + bs.get("mouthStretchRight", 0.0) * 0.25, 0.0, 1.0)
    smile_r = clamp(bs.get("mouthSmileLeft", 0.0) * 1.25 + bs.get("mouthStretchLeft", 0.0) * 0.25, 0.0, 1.0)
    frown_l = clamp(bs.get("mouthFrownRight", 0.0) * 1.8, 0.0, 1.0)
    frown_r = clamp(bs.get("mouthFrownLeft", 0.0) * 1.8, 0.0, 1.0)
    pucker = clamp(max(bs.get("mouthPucker", 0.0), bs.get("mouthFunnel", 0.0)) * 1.15, 0.0, 1.0)
    mouth_shift = clamp(bs.get("mouthLeft", 0.0) - bs.get("mouthRight", 0.0), -1.0, 1.0)

    # Augen (Bild-links = MP Right, Bild-rechts = MP Left)
    blink_l = clamp((bs.get("eyeBlinkRight", 0.0) - 0.06) / 0.56, 0.0, 1.0)
    blink_r = clamp((bs.get("eyeBlinkLeft", 0.0) - 0.06) / 0.56, 0.0, 1.0)
    squint_l = clamp(max(bs.get("eyeSquintRight", 0.0), bs.get("cheekSquintRight", 0.0)) * 1.1, 0.0, 1.0)
    squint_r = clamp(max(bs.get("eyeSquintLeft", 0.0), bs.get("cheekSquintLeft", 0.0)) * 1.1, 0.0, 1.0)
    wide_l = clamp(bs.get("eyeWideRight", 0.0) * 1.6, 0.0, 1.0)
    wide_r = clamp(bs.get("eyeWideLeft", 0.0) * 1.6, 0.0, 1.0)

    # Blickrichtung gemittelt über beide Augen (positiv = nach Bild-Rechts bzw. Unten)
    look_right_img = 0.5 * (bs.get("eyeLookOutLeft", 0.0) + bs.get("eyeLookInRight", 0.0))
    look_left_img = 0.5 * (bs.get("eyeLookInLeft", 0.0) + bs.get("eyeLookOutRight", 0.0))
    look_x = clamp((look_right_img - look_left_img) * 1.25, -1.0, 1.0)
    look_down = 0.5 * (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0))
    look_up = 0.5 * (bs.get("eyeLookUpLeft", 0.0) + bs.get("eyeLookUpRight", 0.0))
    look_y = clamp((look_down - look_up) * 1.35, -1.0, 1.0)

    # Augenbrauen (Bild-links = MP Right, Bild-rechts = MP Left)
    brow_inner_up = clamp(bs.get("browInnerUp", 0.0) * 1.15, 0.0, 1.0)
    brow_outer_l = clamp(bs.get("browOuterUpRight", 0.0) * 1.15, 0.0, 1.0)
    brow_outer_r = clamp(bs.get("browOuterUpLeft", 0.0) * 1.15, 0.0, 1.0)
    brow_down_l = clamp(bs.get("browDownRight", 0.0) * 1.35, 0.0, 1.0)
    brow_down_r = clamp(bs.get("browDownLeft", 0.0) * 1.35, 0.0, 1.0)

    cheek_puff = clamp(bs.get("cheekPuff", 0.0) * 1.4, 0.0, 1.0)
    nose_sneer = clamp(0.5 * (bs.get("noseSneerLeft", 0.0) + bs.get("noseSneerRight", 0.0)) * 1.5, 0.0, 1.0)

    return {
        "cx": cx, "cy": cy, "sz": sz, "fw": fw, "fh": fh, "roll": roll_deg,
        "yaw": yaw, "pitch": pitch,
        "mouth_open": mouth_open, "teeth_show": teeth_show,
        "smile_l": smile_l, "smile_r": smile_r,
        "frown_l": frown_l, "frown_r": frown_r,
        "pucker": pucker, "mouth_shift": mouth_shift,
        "blink_l": blink_l, "blink_r": blink_r,
        "squint_l": squint_l, "squint_r": squint_r,
        "wide_l": wide_l, "wide_r": wide_r,
        "look_x": look_x, "look_y": look_y,
        "brow_inner_up": brow_inner_up,
        "brow_outer_l": brow_outer_l, "brow_outer_r": brow_outer_r,
        "brow_down_l": brow_down_l, "brow_down_r": brow_down_r,
        "cheek_puff": cheek_puff, "nose_sneer": nose_sneer,
        "opacity": 1.0,
    }


def _extend_profile_boundaries(cap, tracks, width, height, fps, scale, max_gap_sec=0.65):
    """
    Erweitert Face-Segmente, die mitten im Bild beginnen oder enden (z. B. starkes
    Seitenprofil >60°, das MediaPipe noch nicht initialisiert), per OpenCV CSRT +
    Haar-Profil-Validierung rückwärts bzw. vorwärts bis zum Bildrand oder Video-Start/-Ende.
    Segmente, die sauber am Bildrand ein-/austreten, bleiben unangetastet -> dort
    verschwindet der Polarbear wie gewünscht!
    """
    import cv2
    import numpy as np

    n = len(tracks)
    if n == 0 or not hasattr(cv2, "TrackerCSRT_create"):
        return tracks

    max_gap_frames = max(1, int(round(max_gap_sec * fps)))
    valid_idxs = [i for i, r in enumerate(tracks) if r is not None]
    if not valid_idxs:
        return tracks

    # Grobe Segmente (unter Berücksichtigung kurzer Lücken) bestimmen
    segs = []
    s = valid_idxs[0]
    prev = valid_idxs[0]
    for idx in valid_idxs[1:]:
        if idx - prev - 1 > max_gap_frames:
            segs.append((s, prev))
            s = idx
        prev = idx
    segs.append((s, prev))

    def _is_interior(rec):
        mx = max(width * 0.16, rec["sz"] * 0.32)
        my = max(height * 0.16, rec["sz"] * 0.32)
        return (mx <= rec["cx"] <= width - mx) and (my <= rec["cy"] <= height - my)

    pf_path = os.path.join(cv2.data.haarcascades, "haarcascade_profileface.xml")
    pf_cascade = cv2.CascadeClassifier(pf_path) if os.path.exists(pf_path) else None

    tr_scale = min(1.0, 720.0 / max(width, height))
    tw, th = int(round(width * tr_scale)), int(round(height * tr_scale))
    max_ext_frames = int(round(fps * 8.0))
    max_no_profile = int(round(fps * 2.5))

    extended = [dict(r) if r is not None else None for r in tracks]

    def _read_window(start_f, end_f):
        frames_map = {}
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        for fi in range(start_f, end_f + 1):
            ok, fr = cap.read()
            if not ok:
                break
            frames_map[fi] = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
        return frames_map

    def _find_profile_near(frame_bgr, cx_s, cy_s, fw_s, fh_s):
        if pf_cascade is None or pf_cascade.empty():
            return None
        rad = max(fw_s, fh_s) * 1.15
        rx0 = max(0, int(cx_s - rad))
        ry0 = max(0, int(cy_s - rad))
        rx1 = min(tw, int(cx_s + rad))
        ry1 = min(th, int(cy_s + rad))
        if rx1 - rx0 < 40 or ry1 - ry0 < 40:
            return None
        roi_gray = cv2.cvtColor(frame_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
        min_side = max(24, int(min(fw_s, fh_s) * 0.55))
        cands = []
        for x, y, w, h in pf_cascade.detectMultiScale(roi_gray, 1.1, 3, minSize=(min_side, min_side)):
            cands.append((rx0 + x + w * 0.5, ry0 + y + h * 0.5, w, h))
        roi_w = rx1 - rx0
        for x, y, w, h in pf_cascade.detectMultiScale(cv2.flip(roi_gray, 1), 1.1, 3, minSize=(min_side, min_side)):
            cands.append((rx0 + (roi_w - x - w) + w * 0.5, ry0 + y + h * 0.5, w, h))
        if not cands:
            return None
        best = min(cands, key=lambda c: math.hypot(c[0] - cx_s, c[1] - cy_s))
        if math.hypot(best[0] - cx_s, best[1] - cy_s) <= max(fw_s, fh_s) * 0.60:
            return best
        return None

    def _make_profile_record(base, cx_full, cy_full, fw_full, fh_full, step):
        decay = max(0.0, 1.0 - step / 8.0)
        rec = dict(base)
        rec["cx"] = cx_full
        rec["cy"] = cy_full
        rec["fw"] = fw_full
        rec["fh"] = fh_full
        rec["sz"] = max(max(fw_full, fh_full) * scale, base["sz"] * 0.92)
        # Seitenprofil-Haltung beibehalten, Mimik sanft in neutrale Profil-Pose überführen
        yaw_sign = -1.0 if base["yaw"] < 0 else 1.0
        target_yaw = yaw_sign * max(abs(base["yaw"]), 0.85)
        rec["yaw"] = lerp(target_yaw, base["yaw"], decay)
        rec["pitch"] = lerp(base["pitch"] * 0.5, base["pitch"], decay)
        rec["roll"] = lerp(base["roll"] * 0.5, base["roll"], decay)
        for k in ("mouth_open", "teeth_show", "frown_l", "frown_r", "pucker", "mouth_shift",
                  "blink_l", "blink_r", "squint_l", "squint_r", "wide_l", "wide_r",
                  "look_x", "look_y", "brow_inner_up", "brow_outer_l", "brow_outer_r",
                  "brow_down_l", "brow_down_r", "cheek_puff", "nose_sneer"):
            rec[k] = base[k] * decay
        rec["smile_l"] = lerp(0.12, base["smile_l"], decay)
        rec["smile_r"] = lerp(0.12, base["smile_r"], decay)
        rec["opacity"] = 1.0
        return rec

    def _run_csrt(anchor_idx, target_idxs):
        if not target_idxs:
            return 0
        base = extended[anchor_idx]
        min_f = min(anchor_idx, min(target_idxs))
        max_f = max(anchor_idx, max(target_idxs))
        frames_map = _read_window(min_f, max_f)
        if anchor_idx not in frames_map:
            return 0

        fw_s = base.get("fw", base["sz"] / scale) * tr_scale
        fh_s = base.get("fh", base["sz"] / scale) * tr_scale
        cx_s = base["cx"] * tr_scale
        cy_s = base["cy"] * tr_scale
        bx0 = clamp(int(round(cx_s - fw_s * 0.5)), 0, tw - 10)
        by0 = clamp(int(round(cy_s - fh_s * 0.5)), 0, th - 10)
        bw0 = max(16, min(tw - bx0, int(round(fw_s))))
        bh0 = max(16, min(th - by0, int(round(fh_s))))

        tracker = cv2.TrackerCSRT_create()
        tracker.init(frames_map[anchor_idx], (bx0, by0, bw0, bh0))

        prev_frame = frames_map[anchor_idx]
        no_prof_run = 0
        prof_hits = 0
        added = []
        off_x, off_y = 0.0, 0.0

        for step, fi in enumerate(target_idxs, start=1):
            if extended[fi] is not None or fi not in frames_map:
                break
            cur_frame = frames_map[fi]
            # Harter Szenenschnitt? -> Abbrechen!
            mad = float(np.mean(np.abs(cur_frame.astype(np.int16) - prev_frame.astype(np.int16))))
            prev_frame = cur_frame
            if mad > 42.0:
                break

            ok, box = tracker.update(cur_frame)
            if not ok:
                break
            bx, by, bw, bh = box
            if bw < bw0 * 0.35 or bw > bw0 * 2.4 or bh < bh0 * 0.35 or bh > bh0 * 2.4:
                break

            cxs = bx + bw * 0.5 + off_x
            cys = by + bh * 0.5 + off_y
            # Wenn der getrackte Kopf das Bild verlässt -> aufhören!
            if cxs < -bw * 0.3 or cxs > tw + bw * 0.3 or cys < -bh * 0.3 or cys > th + bh * 0.3:
                break

            hit = _find_profile_near(cur_frame, cxs, cys, bw, bh)
            if hit is not None:
                hx, hy, hw, hh = hit
                # Sanfte Drift-Korrektur Richtung Haar-Profil-Zentrum
                off_x = lerp(off_x, hx - (bx + bw * 0.5), 0.22)
                off_y = lerp(off_y, hy - (by + bh * 0.5), 0.22)
                cxs = bx + bw * 0.5 + off_x
                cys = by + bh * 0.5 + off_y
                no_prof_run = 0
                prof_hits += 1
            else:
                no_prof_run += 1
                if no_prof_run > max_no_profile:
                    break

            rec = _make_profile_record(base, cxs / tr_scale, cys / tr_scale, bw / tr_scale, bh / tr_scale, step)
            added.append((fi, rec))

        # Nur übernehmen, wenn entweder Profil-Treffer bestätigt wurden oder es sehr kurz ist
        if prof_hits >= 2 or len(added) <= int(fps * 0.5):
            for fi, rec in added:
                extended[fi] = rec
            return len(added)
        return 0

    total_added = 0
    for idx_seg, (s, e) in enumerate(segs):
        # Rückwärts-Erweiterung bei Segmentstart mitten im Bild (z. B. Seitenprofil ab Frame 0!)
        if s > 0 and _is_interior(extended[s]):
            prev_end = segs[idx_seg - 1][1] if idx_seg > 0 else -1
            stop = max(prev_end + 1, s - max_ext_frames)
            total_added += _run_csrt(s, list(range(s - 1, stop - 1, -1)))

        # Vorwärts-Erweiterung bei Segmentende mitten im Bild
        if e < n - 1 and _is_interior(extended[e]):
            next_start = segs[idx_seg + 1][0] if idx_seg + 1 < len(segs) else n
            stop = min(next_start - 1, e + max_ext_frames)
            total_added += _run_csrt(e, list(range(e + 1, stop + 1)))

    if total_added > 0:
        print(f"  Profil-Tracking (CSRT+Haar): {total_added} zusätzliche Seitenprofil-Frames abgedeckt")
    return extended


def _build_smoothed_timeline(tracks, width, height, fps, max_gap_sec=0.65, fade_sec=0.18, smooth=0.45):
    """
    Erzeugt eine saubere, geglättete Timeline:
    - Kurze Tracking-Lücken (<= max_gap_sec) werden lückenlos interpoliert (0 geleakte Frames!).
    - Bei längeren Pausen oder am Video-Anfang/-Ende verschwindet der Polarbear sauber!
    - Am Rand ein-/austretende Gesichter werden per Geschwindigkeit kurz weitergeführt
      und weich ein-/ausgeblendet, sodass kein halbes Gesicht am Rand aufblitzt.
    """
    n = len(tracks)
    if n == 0:
        return []

    max_gap_frames = max(1, int(round(max_gap_sec * fps)))
    fade_frames = max(2, int(round(fade_sec * fps)))
    edge_pad_frames = max(fade_frames + 2, int(round(0.28 * fps)))

    # 1. Zusammenhängende Präsenz-Segmente finden und kurze Lücken schließen
    filled = [dict(r) if r is not None else None for r in tracks]
    valid_idxs = [i for i, r in enumerate(filled) if r is not None]
    if not valid_idxs:
        return [None] * n

    for idx_pos in range(len(valid_idxs) - 1):
        a = valid_idxs[idx_pos]
        b = valid_idxs[idx_pos + 1]
        gap = b - a - 1
        if 0 < gap <= max_gap_frames:
            # Nur überbrücken, wenn Position plausibel zusammenhängt
            dist = math.hypot(filled[b]["cx"] - filled[a]["cx"], filled[b]["cy"] - filled[a]["cy"])
            if dist < max(width, height) * 0.65:
                for k in range(a + 1, b):
                    t = (k - a) / (b - a)
                    filled[k] = {key: lerp(filled[a][key], filled[b][key], t) for key in filled[a]}

    # 2. Jetzt finale zusammenhängende Segmente bestimmen
    segments = []
    i = 0
    while i < n:
        if filled[i] is not None:
            s = i
            while i < n and filled[i] is not None:
                i += 1
            segments.append((s, i - 1))
        else:
            i += 1

    # 3. Innerhalb jedes Segments separat glätten (adaptive EMA: schnell bei Bewegung & Mimik!)
    fast_keys = {"mouth_open", "teeth_show", "blink_l", "blink_r"}
    expr_keys = {
        "smile_l", "smile_r", "frown_l", "frown_r", "pucker", "mouth_shift",
        "squint_l", "squint_r", "wide_l", "wide_r", "look_x", "look_y",
        "brow_inner_up", "brow_outer_l", "brow_outer_r", "brow_down_l", "brow_down_r",
        "cheek_puff", "nose_sneer",
    }

    timeline = [None] * n
    for s, e in segments:
        cur = dict(filled[s])
        timeline[s] = dict(cur)
        for k in range(s + 1, e + 1):
            r = filled[k]
            # Adaptives Glätten für Position: bei schnellem Schwenk sofort nachziehen!
            move_px = math.hypot(r["cx"] - cur["cx"], r["cy"] - cur["cy"])
            move_norm = clamp(move_px / max(1.0, r["sz"] * 0.14), 0.0, 1.0)
            pos_alpha = lerp(smooth, 0.90, move_norm)
            for key, val in r.items():
                if key == "opacity":
                    cur[key] = 1.0
                elif key in fast_keys:
                    cur[key] = lerp(cur[key], val, 0.84)
                elif key in expr_keys:
                    cur[key] = lerp(cur[key], val, 0.68)
                else:
                    cur[key] = lerp(cur[key], val, pos_alpha)
            timeline[k] = dict(cur)

    # 4. Sanftes Ein-/Ausblenden + kurze Rand-Extrapolation für nahtloses Verschwinden!
    def _segment_velocity(seg_s, seg_e, at_start):
        span = min(4, seg_e - seg_s)
        if span <= 0:
            return 0.0, 0.0
        if at_start:
            r0, r1 = timeline[seg_s], timeline[seg_s + span]
            vx = (r0["cx"] - r1["cx"]) / span  # rückwärts in der Zeit
            vy = (r0["cy"] - r1["cy"]) / span
        else:
            r0, r1 = timeline[seg_e - span], timeline[seg_e]
            vx = (r1["cx"] - r0["cx"]) / span  # vorwärts in der Zeit
            vy = (r1["cy"] - r0["cy"]) / span
        max_v = max(width, height) * 0.18
        vx = clamp(vx, -max_v, max_v)
        vy = clamp(vy, -max_v, max_v)
        return vx, vy

    def _is_near_edge(rec):
        margin_x = max(width * 0.18, rec["sz"] * 0.45)
        margin_y = max(height * 0.18, rec["sz"] * 0.45)
        return (rec["cx"] < margin_x or rec["cx"] > width - margin_x or
                rec["cy"] < margin_y or rec["cy"] > height - margin_y)

    def _is_offscreen(rec):
        pad = rec["sz"] * 0.72
        return (rec["cx"] < -pad or rec["cx"] > width + pad or
                rec["cy"] < -pad or rec["cy"] > height + pad)

    for s, e in segments:
        # -- EINTRITT (vor Segmentstart s) --
        if s > 0:
            base = timeline[s]
            vx, vy = _segment_velocity(s, e, at_start=True)
            near_edge = _is_near_edge(base)
            pad_len = edge_pad_frames if near_edge else fade_frames
            # Nicht in vorheriges Segment überschreiben
            for step in range(1, pad_len + 1):
                idx = s - step
                if idx < 0 or timeline[idx] is not None:
                    break
                ghost = dict(base)
                if near_edge:
                    ghost["cx"] = base["cx"] + vx * step
                    ghost["cy"] = base["cy"] + vy * step
                    if _is_offscreen(ghost):
                        break
                    # Solange am Rand noch im Bild: voll deckend, ganz außen weich einblenden
                    fade_t = 1.0 - (step / (pad_len + 1))
                    ghost["opacity"] = smoothstep(min(1.0, fade_t * 1.6))
                else:
                    fade_t = 1.0 - (step / (fade_frames + 1))
                    ghost["opacity"] = smoothstep(fade_t)
                timeline[idx] = ghost

        # -- AUSTRITT (nach Segmentende e) --
        if e < n - 1:
            base = timeline[e]
            vx, vy = _segment_velocity(s, e, at_start=False)
            near_edge = _is_near_edge(base)
            pad_len = edge_pad_frames if near_edge else fade_frames
            for step in range(1, pad_len + 1):
                idx = e + step
                if idx >= n or timeline[idx] is not None:
                    break
                ghost = dict(base)
                if near_edge:
                    ghost["cx"] = base["cx"] + vx * step
                    ghost["cy"] = base["cy"] + vy * step
                    if _is_offscreen(ghost):
                        break
                    fade_t = 1.0 - (step / (pad_len + 1))
                    ghost["opacity"] = smoothstep(min(1.0, fade_t * 1.6))
                else:
                    fade_t = 1.0 - (step / (fade_frames + 1))
                    ghost["opacity"] = smoothstep(fade_t)
                timeline[idx] = ghost

    return timeline


def process_video(input_path, output_path, model_path, scale=1.32, goggles="none",
                  smooth=0.45, max_gap=0.65, fade=0.18):
    import cv2
    import numpy as np
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    if not os.path.exists(model_path):
        sys.exit(f"FEHLER: MediaPipe-Modell nicht gefunden: {model_path}")

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        sys.exit(f"FEHLER: Video konnte nicht geöffnet werden: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {width}x{height} @ {fps:.2f} fps ({total} Frames)")

    # Für MediaPipe-Tracking große 4K-Frames intern auf max. 1280px skalieren (identische Präzision, 4x schneller!)
    max_dim = max(width, height)
    det_scale = min(1.0, 1280.0 / max_dim)
    det_w = int(round(width * det_scale))
    det_h = int(round(height * det_scale))

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=2,
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.35,
        min_tracking_confidence=0.35,
        running_mode=vision.RunningMode.VIDEO,
    )

    # PASS 1: Alle Frames tracken
    tracks = []
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if det_scale < 1.0:
                det_frame = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
            else:
                det_frame = frame
            rgb = cv2.cvtColor(det_frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(idx * 1000.0 / fps)
            res = landmarker.detect_for_video(mp_img, ts_ms)

            rec = None
            if res.face_landmarks:
                lm = res.face_landmarks[0]
                bs = {}
                if res.face_blendshapes:
                    for b in res.face_blendshapes[0]:
                        bs[b.category_name] = b.score
                mat = res.facial_transformation_matrixes[0] if res.facial_transformation_matrixes else None
                rec = _extract_face_record(lm, bs, mat, width, height, scale)
            tracks.append(rec)
            idx += 1
            if idx % 60 == 0:
                print(f"  Pass 1 Tracking: {idx}/{total} Frames...")

    if not any(r is not None for r in tracks):
        sys.exit("KEIN Gesicht im Video erkannt!")

    tracks = _extend_profile_boundaries(cap, tracks, width, height, fps, scale, max_gap_sec=max_gap)

    timeline = _build_smoothed_timeline(
        tracks, width, height, fps, max_gap_sec=max_gap, fade_sec=fade, smooth=smooth
    )
    visible_frames = sum(1 for r in timeline if r is not None and r.get("opacity", 1.0) > 0.005)
    print(f"  Tracking fertig: Polarbear aktiv in {visible_frames}/{len(timeline)} Frames "
          f"({len(timeline) - visible_frames} Frames ohne Gesicht -> Polarbear ausgeblendet)")

    # PASS 2: Polarbear-Avatar rendern & über Original-Video legen
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    tmp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_video, fourcc, fps, (width, height))

    for i, rec in enumerate(timeline):
        ok, frame = cap.read()
        if not ok:
            break

        if rec is not None and rec.get("opacity", 1.0) > 0.005:
            opacity = clamp(rec.get("opacity", 1.0), 0.0, 1.0)
            rec_expr = dict(rec)
            rec_expr["goggles"] = goggles
            bear = render_polar_bear(rec["sz"] * 1.45, rec_expr)
            bear = bear.rotate(rec["roll"], resample=Image.BICUBIC, expand=True)

            bx = int(round(rec["cx"] - bear.width / 2))
            by = int(round(rec["cy"] - bear.height / 2))
            bear_np = np.asarray(bear)  # RGBA

            x0, y0 = max(0, bx), max(0, by)
            x1, y1 = min(width, bx + bear.width), min(height, by + bear.height)
            if x1 > x0 and y1 > y0:
                crop = bear_np[y0 - by : y1 - by, x0 - bx : x1 - bx]
                alpha = (crop[:, :, 3:4].astype(np.float32)) * (opacity / 255.0)
                bgr_bear = crop[:, :, [2, 1, 0]].astype(np.float32)
                roi = frame[y0:y1, x0:x1].astype(np.float32)
                frame[y0:y1, x0:x1] = (bgr_bear * alpha + roi * (1.0 - alpha)).astype(np.uint8)

        writer.write(frame)
        if (i + 1) % 60 == 0:
            print(f"  Pass 2 Rendering: {i + 1}/{len(timeline)} Frames...")

    cap.release()
    writer.release()

    # Original-Tonspur + H.264 Kompatibilität für iPhone/WhatsApp via ffmpeg!
    cmd = [
        "ffmpeg", "-y",
        "-i", tmp_video,
        "-i", input_path,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-movflags", "+faststart",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    os.remove(tmp_video)
    print(f"FERTIG! Gespeichert unter: {output_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Polarbear-Avatar Video-Anonymisierer (100 % lokal)")
    ap.add_argument("input", nargs="?", help="Pfad zum Eingabe-Video (.mp4/.mov)")
    ap.add_argument("output", nargs="?", help="Pfad zum Ausgabe-Video (.mp4)")
    ap.add_argument("--preview", help="Erzeugt ein Vorschau-Bild mit 6 Polarbear-Mimiken")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "face_landmarker.task"),
                    help="Pfad zu face_landmarker.task")
    ap.add_argument("--scale", type=float, default=1.32, help="Größenfaktor des Polarbears (Standard: 1.32)")
    ap.add_argument("--goggles", choices=["none", "forehead", "eyes"], default="none",
                    help="Skibrille am Polarbear: none (Standard) | forehead (Stirn) | eyes (auf Augen)")
    ap.add_argument("--max-gap", type=float, default=0.65,
                    help="Maximale Tracking-Lücke in Sekunden, die überbrückt wird (Standard: 0.65)")
    ap.add_argument("--fade", type=float, default=0.18,
                    help="Ein-/Ausblenddauer in Sekunden, wenn Gesicht erscheint/verschwindet (Standard: 0.18)")
    args = ap.parse_args()

    if args.preview:
        make_preview_sheet(args.preview, goggles=args.goggles)
    elif args.input and args.output:
        process_video(args.input, args.output, args.model, scale=args.scale, goggles=args.goggles,
                      max_gap=args.max_gap, fade=args.fade)
    else:
        ap.print_help()
